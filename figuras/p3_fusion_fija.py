"""
P3.0, puerta sin aprendizaje (diseno §7, P3-E0; prueba F5): fusion epipolar fija (pi constante)
sobre el volumen de A45 y el postproc completo, en las imagenes 0-999 del test de semilla 4
(calibracion; las 1000-1999 no se tocan). Evidencia real (candidatos de la union P2 + clasico) e
ideal (reflejos GT visibles + ruido gaussiano de 11.7 nm por eje, sin identidad). Referencias en
las mismas imagenes: A45 y A45 + union + D. Comprueba tambien que con P3 apagado (pi = 0) las
detecciones son las de evaluate.py bit a bit.

    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY figuras/p3_fusion_fija.py
-> figuras/p3/p3_fusion_fija.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "localizacion"))
from config import cargar_config  # noqa: E402
from metricas import evaluar, resumen  # noqa: E402
from models.p3 import P3Epipolar  # noqa: E402
from p3_datos import ConjuntoP3  # noqa: E402
from postproc import detectar  # noqa: E402
from utils import rejilla_de  # noqa: E402

A45 = {s: RAIZ / f"localizacion/corridas/hypatia_celula45fijo_b45_cerca_s{s}_20261118-075106" for s in (0, 1)}
UNION = RAIZ / "localizacion/datos/p2_union_detectores"
VISIB = RAIZ / "localizacion/datos/p2_comparacion/visibilidad_p2_test.csv.gz"
SALIDA = RAIZ / "figuras" / "p3"
IMG = np.arange(0, 1000)
SIGMA_IDEAL_NM = 11.7
PIS = (0.0, 0.5, 0.9, 1.0)
LOTE = 8


def metricas(det, gt, px):
    g = gt[gt.video_id.isin(IMG)].assign(en_fov=lambda d: d.evaluable)
    p = det[det.video_id.isin(IMG)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]]
    r = resumen(*evaluar(p, g, px, 150.0, 300.0))
    return {k: r[k] for k in ("tp", "fp", "fn", "recall", "precision", "jaccard", "rmse_z_nm", "rmse_lat_nm")}


def candidatos_ideales(gt, px, rng):
    v = pd.read_csv(VISIB)
    g = gt.merge(v[["video_id", "frame", "particle_id", "reflejo_visible"]], on=["video_id", "frame", "particle_id"])
    g = g[g.reflejo_en_fov & g.reflejo_visible.astype(bool)]
    ruido = rng.normal(0.0, SIGMA_IDEAL_NM / px, size=(len(g), 2))
    return pd.DataFrame({"video_id": g.video_id.to_numpy(), "x_px": g.x_reflejo_px.to_numpy() + ruido[:, 0],
                         "y_px": g.y_reflejo_px.to_numpy() + ruido[:, 1], "snr": 1.0, "origen_id": 0}
                        ).sort_values("video_id", kind="stable", ignore_index=True)


@torch.no_grad()
def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    filas = []
    for s in (0, 1):
        t0 = time.time()
        cfg = cargar_config(A45[s] / "config.yaml")
        rej = rejilla_de(cfg)
        C = ConjuntoP3("test4", s, rej)
        px = 98.48484848484848
        pred_eval = pd.read_csv(A45[s] / "evaluacion_local_test_celula45fijo_b45_cerca" / "predicciones.csv",
                                float_precision="round_trip")             # lectura exacta del CSV
        union = pd.read_csv(UNION / f"det_A45+union+D_s{s}.csv.gz")
        filas.append(dict(semilla=s, sistema="A45", evidencia="-", pi=0.0, **metricas(pred_eval.assign(frame=0), C.gt, px)))
        filas.append(dict(semilla=s, sistema="A45+union+D", evidencia="union", pi=np.nan,
                          **metricas(union.assign(z_nm=union.z_fin), C.gt, px)))
        ideal = candidatos_ideales(C.gt, px, np.random.default_rng(20261126 + s))
        m = P3Epipolar(rej.z_planos, px, escala=rej.escala).to(dev)
        for evid, cand in (("real", None), ("ideal", ideal)):
            for pi in PIS:
                if evid == "ideal" and pi == 0.0:
                    continue
                m.pi_fijo = pi
                dets = []
                for i0 in range(0, len(IMG), LOTE):
                    ids = IMG[i0:i0 + LOTE]
                    V, geo, cand_t, _ = C.lote(ids, dev, cand)
                    d = detectar(m(V, geo, cand_t, rej.s), rej, cfg.postproc)
                    d["video_id"] = ids[d.pop("b").to_numpy()]
                    dets.append(d)
                det = pd.concat(dets, ignore_index=True).assign(frame=0)
                if pi == 0.0:                                           # P3 apagado = evaluate.py bit a bit
                    ref = pred_eval[pred_eval.video_id.isin(IMG)].reset_index(drop=True)
                    cols = ["video_id", "x_px", "y_px", "z_nm", "conf"]
                    iguales = len(ref) == len(det) and np.array_equal(ref[cols].to_numpy(), det[cols].to_numpy())
                    print(f"s{s}: pi = 0 reproduce predicciones.csv de A45 bit a bit: {iguales}", flush=True)
                    assert iguales
                filas.append(dict(semilla=s, sistema="P3 fija", evidencia=evid, pi=pi, **metricas(det, C.gt, px)))
                print(filas[-1], flush=True)
        print(f"s{s}: {time.time() - t0:.0f} s", flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "p3_fusion_fija.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
