"""
Entrenamiento de P3.0 (models/p3.py) sobre una A45 CONGELADA, con las entradas precalculadas
de localizacion/p3_precalcular.py (train: semilla 1, indices >= 2 000 000; val: semilla 2,
indices 1000-2999). El checkpoint de A45 no se toca: solo se guardan los ~150 parametros de P3.

Perdida (lectura de z diferenciable, como postproc.detectar, de las detecciones de A45):
    L = mean_TP Huber((z' - z_GT) / 50 nm, 1) + lam * mean_todas ((z' - z_A45) / 100 nm)^2
El TP y su z_GT salen del cilindro 150/300 nm de evaluate.py (solo en entrenamiento y
validacion). Seleccion del checkpoint: menor L de validacion.

    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY localizacion/train_p3.py --semilla 0 [--lam 0.1] [--epocas 15]
-> localizacion/corridas/p3_a45_s<s>_lam<lam>_<fecha>/ (p3.pt, ultimo_p3.pt, log.csv, config_p3.json)
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from config import cargar_config  # noqa: E402
from models.p3 import P3Epipolar, coordenadas_espejo, lectura_z  # noqa: E402
from p3_datos import ConjuntoP3, parches, candidatos_globales  # noqa: E402
from utils import rejilla_de  # noqa: E402

CORRIDAS = AQUI / "corridas"
A45 = {s: CORRIDAS / f"hypatia_celula45fijo_b45_cerca_s{s}_20261118-075106" for s in (0, 1)}
PX = 98.48484848484848


def sha256(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


class Parches:
    """Detecciones de A45 de un conjunto con su parche de V, su z GT (TP) y lo necesario para
    las columnas de P3 (posicion, imagen, geometria y candidatos de su imagen)."""

    def __init__(self, C, dev, R=2):
        self.R, self.dev = R, dev
        self.P = torch.from_numpy(parches(C, R)).to(dev)
        d = C.det
        self.b = torch.as_tensor(d.video_id.to_numpy(), device=dev).long()
        self.k0 = torch.as_tensor(d.k0.to_numpy(), device=dev).long()
        self.u0 = torch.as_tensor(d.u0.to_numpy(), device=dev).long()
        self.v0 = torch.as_tensor(d.v0.to_numpy(), device=dev).long()
        self.zgt = torch.as_tensor(d.z_gt.to_numpy(), device=dev, dtype=torch.float32)
        g = C.geo
        self.geo = {k: torch.as_tensor(g[c], device=dev, dtype=torch.float32) for k, c in
                    (("beta", "espejo_angulo_eje_deg"), ("phi", "espejo_orientacion_deg"),
                     ("p0x", "espejo_punto_x_px"), ("p0y", "espejo_punto_y_px"))}
        self.cand = candidatos_globales(C, dev)
        G = self.geo
        self.cand["s"], self.cand["t"] = coordenadas_espejo(self.cand["x_px"], self.cand["y_px"], G["phi"][:, None],
                                                            G["p0x"][:, None], G["p0y"][:, None], PX)
        self.n = len(d)
        self.s_up = C.rej.s

    def columnas(self, idx):
        R, n = self.R, 2 * self.R + 1
        d = torch.arange(-R, R + 1, device=self.dev)
        u = (self.u0[idx][:, None, None] + d[None, :, None]).expand(-1, n, n).reshape(-1)
        v = (self.v0[idx][:, None, None] + d[None, None, :]).expand(-1, n, n).reshape(-1)
        b = self.b[idx][:, None].expand(-1, n * n).reshape(-1)
        x, y = (v.float() + 0.5) / self.s_up - 0.5, (u.float() + 0.5) / self.s_up - 0.5
        G = self.geo
        s, t = coordenadas_espejo(x, y, G["phi"][b], G["p0x"][b], G["p0y"][b], PX)
        Vc = self.P[idx].permute(0, 2, 3, 1).reshape(-1, self.P.shape[1])
        return Vc, s, t, b


def lectura_parche(Pp, k0, rej, R=2, rz=3, cz=2):
    """lectura_z de models/p3.py sobre parches (N, Nz, 2R+1, 2R+1) centrados en la deteccion."""
    N, Nz = Pp.shape[:2]
    ar = torch.arange(N, device=Pp.device)
    dk = torch.arange(-rz, rz + 1, device=Pp.device)
    kk = k0[:, None] + dk[None]
    col = Pp[ar[:, None], kk.clamp(0, Nz - 1), R, R]
    col = torch.where((kk >= 0) & (kk < Nz), col, torch.full_like(col, -1))
    k1 = kk.gather(1, col.argmax(1, keepdim=True))[:, 0]
    dc = torch.arange(-cz, cz + 1, device=Pp.device)
    kw = k1[:, None] + dc[None]
    w = Pp[ar[:, None], kw.clamp(0, Nz - 1)].sum((2, 3)) * ((kw >= 0) & (kw < Nz))
    kc = k1 + (w * dc).sum(1) / w.sum(1).clamp_min(1e-12)
    return rej.z_min + (kc - rej.m) * rej.dz


def pasada(m, D, idx_todos, rej, lam, lote, opt=None):
    tot = dict(L=0.0, tp=0.0, reg=0.0, n=0, n_tp=0, se_p3=0.0, se_a45=0.0)
    m.train(opt is not None)
    n = 2 * D.R + 1
    for i0 in range(0, len(idx_todos), lote):
        idx = idx_todos[i0:i0 + lote]
        Vc, s, t, b = D.columnas(idx)
        zgt = D.zgt[idx]
        tp = torch.isfinite(zgt)
        with torch.no_grad():
            zA = lectura_parche(D.P[idx], D.k0[idx], rej, D.R)
        with torch.set_grad_enabled(opt is not None):
            Vp, _, _ = m.columnas(Vc, s, t, b, D.cand, D.geo["beta"])
            Pp = Vp.reshape(len(idx), n, n, -1).permute(0, 3, 1, 2)
            z = lectura_parche(Pp, D.k0[idx], rej, D.R)
            l_tp = F.huber_loss(z[tp] / 50.0, zgt[tp] / 50.0, delta=1.0, reduction="sum")
            l_reg = (((z - zA) / 100.0) ** 2).sum()
            L = l_tp / max(int(tp.sum()), 1) + lam * l_reg / len(z)
        if opt is not None:
            opt.zero_grad()
            L.backward()
            opt.step()
            with torch.no_grad():
                m.g.clamp_(0.0, 1.0)
        tot["L"] += float(L) * len(z)
        tot["tp"] += float(l_tp)
        tot["reg"] += float(l_reg)
        tot["n"] += len(z)
        tot["n_tp"] += int(tp.sum())
        tot["se_p3"] += float(((z.detach() - zgt)[tp] ** 2).sum())
        tot["se_a45"] += float(((zA - zgt)[tp] ** 2).sum())
    return dict(L=tot["L"] / tot["n"], perdida_tp=tot["tp"] / tot["n_tp"], reg=tot["reg"] / tot["n"],
                rmse_tp_p3=np.sqrt(tot["se_p3"] / tot["n_tp"]), rmse_tp_a45=np.sqrt(tot["se_a45"] / tot["n_tp"]),
                n_tp=tot["n_tp"])


def comprobar_parches(m, C, D, dev, rej, n_img=40):
    """La lectura en parches = la lectura en el volumen completo (models.p3.lectura_z), con P3 activo."""
    ids = np.arange(n_img)
    V, geo, cand, det = C.lote(ids, dev)
    b, k0, u0, v0 = (torch.as_tensor(det[c].to_numpy(), device=dev).long() for c in ("b", "k0", "u0", "v0"))
    with torch.no_grad():
        z_vol = lectura_z(m(V, geo, cand, rej.s), b, k0, u0, v0, rej)
        idx = torch.arange(len(det), device=dev)
        Vc, s, t, bb = D.columnas(idx)
        Vp, _, _ = m.columnas(Vc, s, t, bb, D.cand, D.geo["beta"])
        n = 2 * D.R + 1
        z_par = lectura_parche(Vp.reshape(len(idx), n, n, -1).permute(0, 3, 1, 2), D.k0[idx], rej, D.R)
    return float((z_vol - z_par).abs().max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--semilla", type=int, required=True, help="semilla de A45 (0 o 1)")
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--epocas", type=int, default=40)
    p.add_argument("--lote", type=int, default=1024, help="detecciones por paso")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--init", type=int, default=0, help="semilla de inicializacion y orden")
    p.add_argument("--n-train", type=int, default=None)
    a = p.parse_args()
    torch.manual_seed(a.init)
    rng = np.random.default_rng(a.init)
    dev = torch.device("cuda")
    cfg = cargar_config(A45[a.semilla] / "config.yaml")
    rej = rejilla_de(cfg)
    tr, va = ConjuntoP3("train", a.semilla, rej), ConjuntoP3("val", a.semilla, rej)
    m = P3Epipolar(rej.z_planos, PX, escala=rej.escala).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    carpeta = CORRIDAS / f"p3_a45_s{a.semilla}_lam{a.lam:g}_i{a.init}_{datetime.now():%Y%m%d-%H%M%S}"
    carpeta.mkdir(parents=True)
    conf = dict(vars(a), a45=str((A45[a.semilla] / "mejor.pt").relative_to(AQUI.parent)),
                a45_sha256=sha256(A45[a.semilla] / "mejor.pt"), n_train=tr.n if a.n_train is None else a.n_train,
                n_val=va.n, modulo=dict(K=m.K, sigma_s=m.sig_s.tolist(), sigma_t=m.sig_t.tolist(), q_ref=m.q_ref.tolist(),
                                        eps0=m.eps0, delta_nm=m.delta, px_nm=m.px))
    (carpeta / "config_p3.json").write_text(json.dumps(conf, indent=1))
    t0 = time.time()
    Dtr, Dva = Parches(tr, dev), Parches(va, dev)
    print(f"parches: train {Dtr.n} detecciones, val {Dva.n} ({time.time() - t0:.0f} s)", flush=True)
    m.pi_fijo = 1.0                                              # comprobacion con la fusion activa
    dif = comprobar_parches(m, va, Dva, dev, rej)
    m.pi_fijo = None
    print(f"lectura en parches = lectura en el volumen completo (pi = 1): max |dz| {dif:.2e} nm", flush=True)
    assert dif < 1e-2
    conf["comprobacion_parches_max_dz_nm"] = dif
    (carpeta / "config_p3.json").write_text(json.dumps(conf, indent=1))
    n_tr = Dtr.n if a.n_train is None else int(np.searchsorted(tr.det.video_id.to_numpy(), a.n_train))
    ids_tr = torch.arange(n_tr, device=dev)
    ids_va = torch.arange(Dva.n, device=dev)
    log, mejor = [], np.inf
    v0 = pasada(m, Dva, ids_va, rej, a.lam, a.lote)
    log.append(dict(epoca=-1, **{f"val_{k}": v for k, v in v0.items()}, g=float(m.g)))
    print(f"inicio (identidad): val {v0}", flush=True)
    for ep in range(a.epocas):
        t0 = time.time()
        perm = ids_tr[torch.as_tensor(rng.permutation(len(ids_tr)), device=dev)]
        trm = pasada(m, Dtr, perm, rej, a.lam, a.lote, opt)
        vam = pasada(m, Dva, ids_va, rej, a.lam, a.lote)
        fila = dict(epoca=ep, **{f"train_{k}": v for k, v in trm.items()}, **{f"val_{k}": v for k, v in vam.items()},
                    g=float(m.g), alfa=m.alfa.tolist(), gama=m.gama.tolist(), t_s=round(time.time() - t0, 1))
        es_mejor = vam["L"] < mejor
        fila["mejor"] = es_mejor
        log.append(fila)
        estado = dict(modelo=m.state_dict(), epoca=ep, config=conf)
        torch.save(estado, carpeta / "ultimo_p3.pt")
        if es_mejor:
            mejor = vam["L"]
            torch.save(estado, carpeta / "p3.pt")
        pd.DataFrame(log).to_csv(carpeta / "log.csv", index=False)
        print(f"epoca {ep}: train L {trm['L']:.4f}; val L {vam['L']:.4f}, RMSE TP P3 {vam['rmse_tp_p3']:.2f} "
              f"(A45 {vam['rmse_tp_a45']:.2f}) nm; g {float(m.g):.3f} ({fila['t_s']} s){'  <- mejor' if es_mejor else ''}",
              flush=True)
    print(f"listo: {carpeta}")


if __name__ == "__main__":
    main()
