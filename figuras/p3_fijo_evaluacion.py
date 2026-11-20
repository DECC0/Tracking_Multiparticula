"""
Evaluacion de P3 fijo (pi = 1, localizacion/infer_p3.py --modo fijo, sin checkpoint de P3) en los
tests independientes de semillas 5 y 6, imagenes 1000-1999, frente a A45, A45 + union + D y P3.0
entrenado (las mismas detecciones y criterios de figuras/p3_evaluacion.py; bootstrap pareado por
imagen con la misma semilla). Incluye P3 fijo en CPU (semilla 0) frente a GPU. No toca resultados
anteriores.

    bash localizacion/datos/p3/eval/fijo/correr.sh       # inferencia (GPU s0/s1, CPU s0)
    $PY figuras/p3_fijo_evaluacion.py
-> figuras/p3/p3_fijo_evaluacion.csv, p3_fijo_predicciones.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import p3_evaluacion as pe  # noqa: E402  (rutas, EVAL, bootstrap y criterios de la evaluacion de P3.0)
import fusion_espejo as fm  # noqa: E402
import p2_fusion_hibrida as pfh  # noqa: E402
from p3_ablacion import comparar  # noqa: E402
from metricas import evaluar  # noqa: E402

FIJO = pe.P3D / "eval" / "fijo"
PRINCIPALES = ["A45", "A45+union+D", "P3.0", "P3 fijo"]


def sistemas(t, s):
    S = {"A45": pd.read_csv(pe.eval_a45(t, s) / "predicciones.csv", float_precision="round_trip").assign(frame=0)}
    u = pd.read_csv(pe.EVD / f"union_{t}_s{s}.csv.gz")
    S["A45+union+D"] = u.assign(z_nm=u.z_D_iv)
    S["P3.0"] = pd.read_csv(pe.EVD / f"p3_{t}_s{s}.csv.gz")
    S["P3 fijo"] = pd.read_csv(FIJO / f"p3fijo_{t}_s{s}_gpu.csv", float_precision="round_trip")
    cpu = FIJO / f"p3fijo_{t}_s{s}_cpu_1000_1999.csv"
    if cpu.exists():
        S["P3 fijo (CPU)"] = pd.read_csv(cpu, float_precision="round_trip").assign(
            video_id=lambda d: d.video_id + 1000)
    return S


def main():
    B = pfh.Boot(pe.N_BOOT, pe.SEMILLA_BOOT)
    filas, comp = [], []
    for t in ("test5", "test6"):
        gt = pd.read_csv(pe.TESTS[t] / "ground_truth.csv")
        gt["evaluable"] = gt.en_fov & gt.en_rango_z
        g = gt[gt.video_id.isin(pe.EVAL)].assign(en_fov=lambda d: d.evaluable)
        gg = g.reset_index(drop=True)
        for s in (0, 1):
            S = sistemas(t, s)
            M, E = {}, {}
            for k, d in S.items():
                p = d[d.video_id.isin(pe.EVAL)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]].reset_index(drop=True)
                S[k] = p
                ge, pe_ = evaluar(p, g, pe.PX, 150.0, 300.0)
                gv = ge[ge.en_fov]
                vid, det = gv.video_id.to_numpy(), gv.detectado.to_numpy()
                n, tp = B.s(vid), B.s(vid, det)
                fp = B.s(pe_.video_id.to_numpy(), (~pe_.tp & ~pe_.fuera_fov).to_numpy())
                dz, lat = gv.dz_nm.to_numpy(), (gv.dx_nm ** 2 + gv.dy_nm ** 2).to_numpy()
                i = fm.asociar_dos_pasos(p, gg, pe.PX)
                ok = (i >= 0) & gg.evaluable.to_numpy()[np.maximum(i, 0)]
                E[k] = pd.DataFrame({"video_id": gg.video_id.to_numpy()[i[ok]], "pid": gg.particle_id.to_numpy()[i[ok]],
                                     "e": p.z_nm.to_numpy()[ok] - gg.z_nm.to_numpy()[i[ok]]}).drop_duplicates(["video_id", "pid"])
                M[k] = dict(tp=tp, fp=fp, recall=tp / n, precision=tp / (tp + fp), jaccard=tp / (n + fp),
                            rmse_z_tp=np.sqrt(B.s(vid, dz ** 2, det) / tp), rmse_lat_tp=np.sqrt(B.s(vid, lat, det) / tp),
                            gruesos_300=B.s(E[k].video_id.to_numpy(), np.abs(E[k].e.to_numpy()) > 300))
            comun = None                                     # mismos emisores asociados por los 4 sistemas principales
            for k in PRINCIPALES:
                comun = E[k][["video_id", "pid"]] if comun is None else comun.merge(E[k][["video_id", "pid"]])
            vidc = comun.video_id.to_numpy()
            for k in S:
                ee = comun.merge(E[k], on=["video_id", "pid"], how="left").e.to_numpy()
                if np.isnan(ee).any():                       # (CPU: solo si asocia los mismos emisores)
                    continue
                M[k]["gruesos_300_mismos"] = B.s(vidc, np.abs(ee) > 300)
                M[k]["rmse_z_asociadas_mismos"] = B.rmse(vidc, ee, np.ones(len(ee), bool))
            for k, m in M.items():
                for met, v in m.items():
                    pfh._fila(filas, bloque="global", test=t, semilla=s, sistema=k, metrica=met, v=v)
            filas.append(dict(bloque="mismos", test=t, semilla=s, sistema="n", metrica="n_emisores_mismos", valor=len(comun),
                              ic_lo=np.nan, ic_hi=np.nan))
            pares = [("P3 fijo", "A45"), ("P3 fijo", "A45+union+D"), ("P3 fijo", "P3.0")]
            if "P3 fijo (CPU)" in S:
                pares.append(("P3 fijo (CPU)", "P3 fijo"))
            for a, b in pares:
                for met in M[a]:
                    if met in M[b]:
                        pfh._fila(filas, bloque="dif", test=t, semilla=s, sistema=f"{a} - {b}", metrica=met, v=M[a][met] - M[b][met])
                comp.append(dict(test=t, semilla=s, a=a, b=b, **comparar(S[a], S[b])))
            print(f"{t} s{s} listo", flush=True)
    tab = pd.DataFrame(filas)
    tab.to_csv(pe.SALIDA / "p3_fijo_evaluacion.csv", index=False)
    cp = pd.DataFrame(comp)
    cp.to_csv(pe.SALIDA / "p3_fijo_predicciones.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    tab["v"] = [f"{v:.4f} [{a:.4f}, {b:.4f}]" if abs(v) < 2 else f"{v:.2f} [{a:.2f}, {b:.2f}]"
                for v, a, b in zip(tab.valor, tab.ic_lo, tab.ic_hi)]
    print(tab.pivot_table(index=["bloque", "metrica", "sistema"], columns=["test", "semilla"], values="v", aggfunc="first").to_string())
    print(cp.T.to_string())


if __name__ == "__main__":
    main()
