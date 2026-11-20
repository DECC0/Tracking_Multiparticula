"""
P3.0, ablacion sin entrenar: aporte del aprendizaje frente a la fusion epipolar fija, en la
validacion (semilla 2, 2000 imagenes; los mismos V de A45, candidatos de la union P2 + clasico,
geometria y postproc para todas las variantes). Variantes:
    A45                       detecciones de A45 (V sin tocar)
    P3-fijo                   pi = 1 constante, pesos de evidencia por defecto (a_o = 1), sin aprendizaje
    P3-fijo + a_o entrenada   pi = 1 constante, alfa / gama del checkpoint (aisla la compuerta)
    P3.0                      checkpoint entrenado (compuerta g sigmoid(MLP) y a_o aprendidos)
Bootstrap pareado por imagen (mismos pesos para todas las variantes). No modifica nada previo.

    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY figuras/p3_ablacion.py RUN_S0 RUN_S1
-> figuras/p3/p3_ablacion.csv, p3_ablacion_diferencias.csv, p3_ablacion_pi.csv
   (detecciones en localizacion/datos/p3/eval/ablacion/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))
import fusion_espejo as fm  # noqa: E402
import p2_fusion_hibrida as pfh  # noqa: E402
from config import cargar_config  # noqa: E402
from metricas import evaluar  # noqa: E402
from models.p3 import P3Epipolar  # noqa: E402
from p3_datos import ConjuntoP3  # noqa: E402
from postproc import detectar  # noqa: E402
from utils import rejilla_de  # noqa: E402

A45 = {s: RAIZ / f"localizacion/corridas/hypatia_celula45fijo_b45_cerca_s{s}_20261118-075106" for s in (0, 1)}
SALIDA = AQUI / "p3"
CRUDOS = RAIZ / "localizacion" / "datos" / "p3" / "eval" / "ablacion"
PX = 98.48484848484848
N_BOOT, SEMILLA_BOOT = 2000, 20261128
LOTE = 8
VARIANTES = ("A45", "P3-fijo", "P3-fijo + a_o entrenada", "P3.0")


class Boot:
    """Bootstrap por imagen (fila 0 = estimacion puntual), como p2_fusion_hibrida.Boot."""
    def __init__(self, img):
        self.img = np.asarray(img)
        n = len(self.img)
        rng = np.random.default_rng(SEMILLA_BOOT)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)])

    def s(self, vid, x=None, m=None):
        vid = np.asarray(vid)
        x = np.ones(len(vid)) if x is None else np.nan_to_num(np.asarray(x, float))
        ok = np.ones(len(vid), bool) if m is None else np.asarray(m, bool)
        return self.W @ np.bincount(np.searchsorted(self.img, vid[ok]), weights=x[ok], minlength=len(self.img))


def correr(m, C, rej, cfg, dev, registro=None):
    dets = []
    with torch.no_grad():
        for i0 in range(0, C.n, LOTE):
            ids = np.arange(i0, min(i0 + LOTE, C.n))
            V, geo, cand, _ = C.lote(ids, dev)
            d = detectar(m(V, geo, cand, rej.s), rej, cfg.postproc)
            d["video_id"] = ids[d.pop("b").to_numpy()]
            dets.append(d)
    return pd.concat(dets, ignore_index=True).assign(frame=0)


def con_registro_pi(m):
    """Envuelve m.columnas para guardar pi y el maximo de evidencia en la ventana W de cada columna."""
    reg = {"pi": [], "M": [], "masa": []}
    orig = m.columnas

    def columnas(Vc, s, t, b, cand, beta):
        Vp, pi, E2 = orig(Vc, s, t, b, cand, beta)
        k = torch.arange(Vc.shape[1], device=Vc.device)
        W = (k[None] - Vc.argmax(1)[:, None]).abs() <= m.K
        reg["pi"].append(pi.cpu().numpy())
        reg["M"].append(torch.where(W, E2.sum(1), torch.zeros_like(Vc)).amax(1).cpu().numpy())
        reg["masa"].append(Vc.sum(1).cpu().numpy())
        return Vp, pi, E2
    m.columnas = columnas
    return reg


def comparar(a, b):
    """Detecciones de a frente a b (misma imagen): identicas bit a bit, emparejadas (hungaro
    lateral <= 50 nm) y |dz|, |dxy| de las emparejadas."""
    cols = ["video_id", "x_px", "y_px", "z_nm", "conf"]
    iguales = len(a) == len(b) and np.array_equal(a[cols].to_numpy(), b[cols].to_numpy())
    i = fm.asociar(a, b, PX, r_xy=50.0)
    ok = i >= 0
    dz = np.abs(a.z_nm.to_numpy()[ok] - b.z_nm.to_numpy()[i[ok]])
    dxy = np.hypot(a.x_px.to_numpy()[ok] - b.x_px.to_numpy()[i[ok]], a.y_px.to_numpy()[ok] - b.y_px.to_numpy()[i[ok]]) * PX
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else np.nan  # noqa: E731
    return dict(identicas_bit_a_bit=iguales, n_a=len(a), n_b=len(b), emparejadas=int(ok.sum()),
                solo_a=int((~ok).sum()), solo_b=int(len(b) - ok.sum()),
                frac_dz_0=float((dz == 0).mean()), frac_dz_gt_1nm=float((dz > 1).mean()), frac_dz_gt_5nm=float((dz > 5).mean()),
                frac_dz_gt_10nm=float((dz > 10).mean()), dz_media_nm=float(dz.mean()), dz_mediana_nm=q(dz, 50),
                dz_p95_nm=q(dz, 95), dz_p99_nm=q(dz, 99), dz_max_nm=float(dz.max()), dxy_media_nm=float(dxy.mean()),
                dxy_max_nm=float(dxy.max()))


def main(corridas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    CRUDOS.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    filas, difs, pis = [], [], []
    for s, run in enumerate(corridas):
        ck = torch.load(Path(run) / "p3.pt", map_location=dev, weights_only=False)
        assert ck["config"]["semilla"] == s
        cfg = cargar_config(A45[s] / "config.yaml")
        rej = rejilla_de(cfg)
        C = ConjuntoP3("val", s, rej)
        D = {"A45": C.det.assign(frame=0)[["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]]}
        m = P3Epipolar(rej.z_planos, PX, escala=rej.escala).to(dev).eval()
        m.pi_fijo = 1.0
        D["P3-fijo"] = correr(m, C, rej, cfg, dev)
        m = P3Epipolar(rej.z_planos, PX, escala=rej.escala).to(dev).eval()
        m.load_state_dict(ck["modelo"])
        m.pi_fijo = 1.0
        D["P3-fijo + a_o entrenada"] = correr(m, C, rej, cfg, dev)
        m.pi_fijo = None
        reg = con_registro_pi(m)
        D["P3.0"] = correr(m, C, rej, cfg, dev)
        for k, d in D.items():
            d.to_csv(CRUDOS / f"val_s{s}_{k.replace(' ', '_').replace('+', 'mas')}.csv.gz", index=False)
        pi, M, masa = (np.concatenate(reg[k]) for k in ("pi", "M", "masa"))
        for nombre, sel in (("todas las columnas con masa", np.ones(len(pi), bool)),
                            ("columnas con evidencia en W (M > eps0)", M > m.eps0),
                            ("columnas sin evidencia en W", M <= m.eps0)):
            p = pi[sel]
            pis.append(dict(semilla=s, columnas=nombre, n=int(sel.sum()), pi_media=float(p.mean()),
                            pi_media_pesada_masa=float((p * masa[sel]).sum() / masa[sel].sum()),
                            pi_min=float(p.min()), pi_p1=float(np.percentile(p, 1)), pi_p5=float(np.percentile(p, 5)),
                            pi_mediana=float(np.median(p)), pi_max=float(p.max()),
                            frac_pi_mayor_0999=float((p > 0.999).mean()), frac_pi_mayor_099=float((p > 0.99).mean())))
        # metricas con bootstrap pareado por imagen
        B = Boot(np.arange(C.n))
        g = C.gt.assign(en_fov=lambda d: d.evaluable).reset_index(drop=True)
        M_, E = {}, {}
        for k, d in D.items():
            ge, pe = evaluar(d, g, PX, 150.0, 300.0)
            gv = ge[ge.en_fov]
            vid, det = gv.video_id.to_numpy(), gv.detectado.to_numpy()
            n, tp = B.s(vid), B.s(vid, det)
            fp = B.s(pe.video_id.to_numpy(), (~pe.tp & ~pe.fuera_fov).to_numpy())
            dz = gv.dz_nm.to_numpy()
            i = fm.asociar_dos_pasos(d.reset_index(drop=True), g, PX)
            ok = (i >= 0) & g.evaluable.to_numpy()[np.maximum(i, 0)]
            E[k] = pd.DataFrame({"video_id": g.video_id.to_numpy()[i[ok]], "pid": g.particle_id.to_numpy()[i[ok]],
                                 "e": d.z_nm.to_numpy()[ok] - g.z_nm.to_numpy()[i[ok]]}).drop_duplicates(["video_id", "pid"])
            M_[k] = dict(tp=tp, fp=fp, recall=tp / n, precision=tp / (tp + fp), jaccard=tp / (n + fp),
                         rmse_z_tp=np.sqrt(B.s(vid, dz ** 2, det) / tp),
                         rmse_lat_tp=np.sqrt(B.s(vid, (gv.dx_nm ** 2 + gv.dy_nm ** 2).to_numpy(), det) / tp),
                         gruesos_300=B.s(E[k].video_id.to_numpy(), np.abs(E[k].e.to_numpy()) > 300))
        comun = None
        for e in E.values():
            comun = e[["video_id", "pid"]] if comun is None else comun.merge(e[["video_id", "pid"]])
        for k, e in E.items():
            ee = comun.merge(e, on=["video_id", "pid"])
            M_[k]["gruesos_300_mismos"] = B.s(ee.video_id.to_numpy(), np.abs(ee.e.to_numpy()) > 300)
            M_[k]["rmse_z_asociadas_mismos"] = np.sqrt(B.s(ee.video_id.to_numpy(), ee.e.to_numpy() ** 2) / len(ee))
        for k in D:
            for met, v in M_[k].items():
                pfh._fila(filas, semilla=s, sistema=k, metrica=met, v=v)
        for a, b in (("P3.0", "P3-fijo"), ("P3.0", "P3-fijo + a_o entrenada"), ("P3-fijo + a_o entrenada", "P3-fijo"),
                     ("P3-fijo", "A45"), ("P3.0", "A45")):
            for met in M_[a]:
                pfh._fila(filas, semilla=s, sistema=f"{a} - {b}", metrica=met, v=M_[a][met] - M_[b][met])
            difs.append(dict(semilla=s, a=a, b=b, **comparar(D[a], D[b])))
        print(f"s{s} listo", flush=True)
    t, d, p = pd.DataFrame(filas), pd.DataFrame(difs), pd.DataFrame(pis)
    t.to_csv(SALIDA / "p3_ablacion.csv", index=False)
    d.to_csv(SALIDA / "p3_ablacion_diferencias.csv", index=False)
    p.to_csv(SALIDA / "p3_ablacion_pi.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 50)
    t["v"] = [f"{v:.4f} [{a:.4f}, {b:.4f}]" if abs(v) < 2 else f"{v:.2f} [{a:.2f}, {b:.2f}]" for v, a, b in zip(t.valor, t.ic_lo, t.ic_hi)]
    print(t.pivot_table(index=["metrica", "sistema"], columns="semilla", values="v", aggfunc="first").to_string())
    print(d.T.to_string())
    print(p.T.to_string())


if __name__ == "__main__":
    main(sys.argv[1:3])
