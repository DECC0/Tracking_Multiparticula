"""
P3.0: lectura de las entradas precalculadas (localizacion/p3_precalcular.py) y armado de
lotes en el dispositivo: V denso (B, Nz, sH, sW) exacto (los voxeles en 0 son 0 en A45 por la
hardtanh), geometria y candidatos (B, J) y las detecciones de A45 del lote.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.simulacion import COLUMNAS_GEOMETRIA

DATOS_P3 = Path(__file__).resolve().parent / "datos" / "p3"


class ConjuntoP3:
    def __init__(self, nombre, s, rejilla, carpeta=DATOS_P3):
        b = np.load(carpeta / f"{nombre}_base.npz")
        self.n = len(b["imagenes"])
        self.geo = {c: b[c] for c in COLUMNAS_GEOMETRIA}
        d = np.load(carpeta / f"{nombre}_s{s}.npz")
        self.vox_idx, self.vox_val = d["vox_idx"], d["vox_val"]
        self.of_vox = np.searchsorted(self.vox_idx[:, 0], np.arange(self.n + 1))
        self.det = pd.DataFrame({c[4:]: d[c] for c in d.files if c.startswith("det_")})
        self.cand = pd.DataFrame({c[5:]: d[c] for c in d.files if c.startswith("cand_")})
        self.of_det = np.searchsorted(self.det.video_id.to_numpy(), np.arange(self.n + 1))
        self.of_cand = np.searchsorted(self.cand.video_id.to_numpy(), np.arange(self.n + 1))
        assert (np.diff(self.vox_idx[:, 0]) >= 0).all() and (np.diff(self.det.video_id) >= 0).all()
        self.gt = pd.read_csv(carpeta / f"{nombre}_gt.csv.gz")
        self.rej = rejilla
        self.nombre, self.s = nombre, s

    def lote(self, ids, dev, candidatos=None):
        """V (B, Nz, sH, sW), geo (B,), cand (B, J), detecciones del lote (b local)."""
        ids = np.asarray(ids)
        B = len(ids)
        V = torch.zeros(B, self.rej.Nz, self.rej.Hs, self.rej.Ws, device=dev)
        idx, val = [], []
        for i, v in enumerate(ids):
            a, c = self.of_vox[v], self.of_vox[v + 1]
            ix = self.vox_idx[a:c].copy()
            ix[:, 0] = i
            idx.append(ix)
            val.append(self.vox_val[a:c])
        ix = torch.from_numpy(np.concatenate(idx)).to(dev).long()
        V[ix[:, 0], ix[:, 1], ix[:, 2], ix[:, 3]] = torch.from_numpy(np.concatenate(val).astype(np.float32)).to(dev)
        geo = {"beta": self.geo["espejo_angulo_eje_deg"], "phi": self.geo["espejo_orientacion_deg"],
               "p0x": self.geo["espejo_punto_x_px"], "p0y": self.geo["espejo_punto_y_px"]}
        geo = {k: torch.as_tensor(v[ids], dtype=torch.float32, device=dev) for k, v in geo.items()}
        cand = candidatos if candidatos is not None else self.cand
        of = np.searchsorted(cand.video_id.to_numpy(), np.concatenate([ids, [ids[-1] + 1]]))
        partes = [cand.iloc[np.searchsorted(cand.video_id.to_numpy(), v):np.searchsorted(cand.video_id.to_numpy(), v + 1)]
                  for v in ids]
        J = max(1, max(len(p) for p in partes))
        C = {k: np.zeros((B, J), np.float32) for k in ("x_px", "y_px", "calidad")}
        C["origen"] = np.zeros((B, J), np.int64)
        C["valido"] = np.zeros((B, J), bool)
        for i, p in enumerate(partes):
            n = len(p)
            C["x_px"][i, :n], C["y_px"][i, :n] = p.x_px, p.y_px
            C["calidad"][i, :n], C["origen"][i, :n], C["valido"][i, :n] = p.snr, p.origen_id, True
        cand_t = {k: torch.from_numpy(v).to(dev) for k, v in C.items()}
        dets = [self.det.iloc[self.of_det[v]:self.of_det[v + 1]].assign(b=i) for i, v in enumerate(ids)]
        det = pd.concat(dets, ignore_index=True)
        del of
        return V, geo, cand_t, det


def parches(C, R=2):
    """Parche (Nz, 2R+1, 2R+1) de V alrededor de cada deteccion de A45 (la ventana lateral del
    centro de masa del postproc): la redistribucion de P3 es por columna y la lectura de z solo
    mira esa ventana, asi que el parche basta para la perdida. Devuelve (Nd, Nz, 2R+1, 2R+1)."""
    Nz = C.rej.Nz
    det = C.det
    u0, v0 = det.u0.to_numpy(), det.v0.to_numpy()
    P = np.zeros((len(det), Nz, 2 * R + 1, 2 * R + 1), np.float32)
    for v in range(C.n):
        a, c = C.of_det[v], C.of_det[v + 1]
        if a == c:
            continue
        ix = C.vox_idx[C.of_vox[v]:C.of_vox[v + 1]]
        val = C.vox_val[C.of_vox[v]:C.of_vox[v + 1]].astype(np.float32)
        for i in range(a, c):
            du, dv = ix[:, 2] - u0[i], ix[:, 3] - v0[i]
            m = (np.abs(du) <= R) & (np.abs(dv) <= R)
            P[i, ix[m, 1], du[m] + R, dv[m] + R] = val[m]
    return P


def candidatos_globales(C, dev):
    """Candidatos de todas las imagenes del conjunto, rellenados a (n, J), en el dispositivo."""
    cand = C.cand
    n = C.n
    J = max(1, int(np.diff(C.of_cand).max()))
    out = {k: np.zeros((n, J), np.float32) for k in ("x_px", "y_px", "calidad")}
    out["origen"] = np.zeros((n, J), np.int64)
    out["valido"] = np.zeros((n, J), bool)
    pos = np.arange(len(cand)) - C.of_cand[cand.video_id.to_numpy()]
    vi = cand.video_id.to_numpy()
    out["x_px"][vi, pos], out["y_px"][vi, pos] = cand.x_px, cand.y_px
    out["calidad"][vi, pos], out["origen"][vi, pos], out["valido"][vi, pos] = cand.snr, cand.origen_id, True
    return {k: torch.from_numpy(v).to(dev) for k, v in out.items()}
