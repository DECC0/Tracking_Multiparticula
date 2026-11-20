"""
Evaluacion de P3.0 frente a A45 y A45 + union + D, imagenes 1000-1999 de cada test (las 0-999
son de calibracion de la union + D; P3 no calibra nada en ningun test):
    test4      test de semilla 4 (ya usado en etapas anteriores)
    test5/6    tests nuevos e independientes (semillas 5 y 6, generar_espejo.py)
    test4sin   control sin luz de reflejo (P3 debe quedar igual a A45)
A45 + union + D en test5/6 se rearma con el mismo protocolo que en test4 (figuras/
p2_union_detectores.py: detector clasico, r_dup, sigmas y D calibrados en 0-999 de cada test).

    PY=~/miniforge3/envs/tesis/bin/python
    LD_PRELOAD=... $PY figuras/p3_evaluacion.py referencias        # evaluate.py de A45 en test5/6 y union + D
    LD_PRELOAD=... $PY figuras/p3_evaluacion.py p3 RUN_S0 RUN_S1  # detecciones de P3 (carpetas de train_p3.py)
    $PY figuras/p3_evaluacion.py analisis RUN_S0 RUN_S1
-> figuras/p3/ (tablas y figura) y localizacion/datos/p3/eval/ (crudos)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))

DATOS = RAIZ / "localizacion" / "datos"
P3D = DATOS / "p3"
EVD = P3D / "eval"
SALIDA = AQUI / "p3"
CORRIDAS = RAIZ / "localizacion" / "corridas"
A45 = {s: CORRIDAS / f"hypatia_celula45fijo_b45_cerca_s{s}_20261118-075106" for s in (0, 1)}
TESTS = {"test4": DATOS / "test_celula45fijo_b45_cerca", "test5": DATOS / "test_celula45fijo_b45_cerca_semilla5",
         "test6": DATOS / "test_celula45fijo_b45_cerca_semilla6", "test4sin": DATOS / "test_celula45fijo_sinrefl_b45_cerca"}
EVAL = np.arange(1000, 2000)
N_BOOT, SEMILLA_BOOT = 2000, 20261127
LD = Path.home() / "miniforge3" / "envs" / "tesis" / "lib" / "libstdc++.so.6"
PX = 98.48484848484848


def eval_a45(t, s):
    """Carpeta de la evaluacion local de A45 en el test t (las de test4 ya existen)."""
    if t == "test4":
        return A45[s] / "evaluacion_local_test_celula45fijo_b45_cerca"
    if t == "test4sin":
        return A45[s] / "evaluacion_local_test_celula45fijo_sinrefl_b45_cerca"
    return EVD / f"A45_s{s}_{t}"


def referencias():
    """evaluate.py (sin cambios) de A45 en test5/6, manchas r = 1, 2 y la union + D."""
    import pandas as pd
    EVD.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LD_PRELOAD=str(LD))
    for t in ("test5", "test6"):
        for s in (0, 1):
            sal = eval_a45(t, s)
            if not (sal / "resumen.yaml").exists():
                cmd = [sys.executable, str(RAIZ / "localizacion" / "evaluate.py"), str(A45[s] / "mejor.pt"), str(TESTS[t]),
                       "--salida", str(sal), "--r-xy", "150", "--r-z", "300", "--amp", "fp16", "--dispositivo", "cuda", "--figuras", "0"]
                r = subprocess.run(cmd, cwd=RAIZ, env=env, capture_output=True, text=True)
                sal.mkdir(parents=True, exist_ok=True)
                (sal / "evaluate.log").write_text(r.stdout + r.stderr)
                assert r.returncode == 0, r.stderr[-2000:]
                print(f"evaluate A45 s{s} {t}", flush=True)
        man = EVD / f"manchas_{t}" / "manchas_con.csv.gz"
        if not man.exists():
            import fusion_espejo as fm
            fm.TESTS = {"con": TESTS[t], "sin": TESTS[t]}
            fm.CRUDOS = man.parent
            from multiprocessing import get_context
            man.parent.mkdir(parents=True, exist_ok=True)
            imgs = np.load(TESTS[t] / "imagenes.npy", mmap_mode="r")
            fm._G.update(imgs=imgs, cfg=fm.config("con"))
            with get_context("fork").Pool(12) as pool:
                partes = pool.map(fm._trabajo_detectar, range(len(imgs)), chunksize=8)
            pd.concat(partes, ignore_index=True).to_csv(man, index=False)
        for s in (0, 1):
            dst = EVD / f"union_{t}_s{s}.csv.gz"
            if dst.exists():
                continue
            import p2_fusion_hibrida as pfh
            import p2_union_detectores as pud
            pfh.TEST, pfh.TEST_SIN = TESTS[t], TESTS[t]
            pfh.EVAL_RED = {("A45", ss): eval_a45(t, ss) for ss in (0, 1)}
            pfh.MANCHAS_DIR = man.parent
            pfh.REFL_P2 = {ss: P3D / f"{t}_s{ss}_reflejos_p2.csv.gz" for ss in (0, 1)}
            u = pud.correr_union(s)
            d = pud.tabla(u["pred"], u["gt"], u["man"], u["b"], origen=True)
            d.to_csv(dst, index=False)
            print(f"union + D s{s} {t}: r_dup {u['r_dup']:g}, {u['meta']}", flush=True)


def p3(corridas):
    """Detecciones de P3 entrenado en cada test (V precalculado de A45 + modulo + postproc)."""
    import torch
    from config import cargar_config
    from models.p3 import P3Epipolar
    from p3_datos import ConjuntoP3
    from postproc import detectar
    from utils import rejilla_de
    dev = torch.device("cuda")
    EVD.mkdir(parents=True, exist_ok=True)
    for s, run in enumerate(corridas):
        ck = torch.load(Path(run) / "p3.pt", map_location=dev, weights_only=False)
        cfg = cargar_config(A45[s] / "config.yaml")
        rej = rejilla_de(cfg)
        m = P3Epipolar(rej.z_planos, PX, escala=rej.escala).to(dev)
        m.load_state_dict(ck["modelo"])
        m.eval()
        for t in ("test4", "test5", "test6", "test4sin"):
            C = ConjuntoP3(t, s, rej)
            dets = []
            with torch.no_grad():
                for i0 in range(0, C.n, 8):
                    ids = np.arange(i0, min(i0 + 8, C.n))
                    V, geo, cand, _ = C.lote(ids, dev)
                    d = detectar(m(V, geo, cand, rej.s), rej, cfg.postproc)
                    d["video_id"] = ids[d.pop("b").to_numpy()]
                    dets.append(d)
            pd.concat(dets, ignore_index=True).assign(frame=0).to_csv(EVD / f"p3_{t}_s{s}.csv.gz", index=False)
            print(f"P3 s{s} {t}", flush=True)


def analisis(corridas):
    import fusion_espejo as fm
    import p2_fusion_hibrida as pfh
    from metricas import evaluar
    SALIDA.mkdir(parents=True, exist_ok=True)
    B = pfh.Boot(N_BOOT, SEMILLA_BOOT)
    filas = []
    for t in ("test4", "test5", "test6", "test4sin"):
        gt = pd.read_csv(TESTS[t] / "ground_truth.csv")
        gt["evaluable"] = gt.en_fov & gt.en_rango_z
        for s in (0, 1):
            sis = {"A45": pd.read_csv(eval_a45(t, s) / "predicciones.csv", float_precision="round_trip").assign(frame=0),
                   "P3.0": pd.read_csv(EVD / f"p3_{t}_s{s}.csv.gz")}
            if t != "test4sin":
                u = pd.read_csv(DATOS / "p2_union_detectores" / f"det_A45+union+D_s{s}.csv.gz") if t == "test4" \
                    else pd.read_csv(EVD / f"union_{t}_s{s}.csv.gz")
                sis["A45+union+D"] = u.assign(z_nm=u.z_D_iv)
            M, E = {}, {}
            g = gt[gt.video_id.isin(EVAL)].assign(en_fov=lambda d: d.evaluable)
            for k, d in sis.items():
                p = d[d.video_id.isin(EVAL)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]].reset_index(drop=True)
                ge, pe = evaluar(p, g, PX, 150.0, 300.0)
                gv = ge[ge.en_fov]
                vid, det = gv.video_id.to_numpy(), gv.detectado.to_numpy()
                n, tp = B.s(vid), B.s(vid, det)
                fp = B.s(pe.video_id.to_numpy(), (~pe.tp & ~pe.fuera_fov).to_numpy())
                dz, lat = gv.dz_nm.to_numpy(), (gv.dx_nm ** 2 + gv.dy_nm ** 2).to_numpy()
                M[k] = dict(tp=tp, fp=fp, recall=tp / n, precision=tp / (tp + fp), jaccard=tp / (n + fp),
                            rmse_z_tp=np.sqrt(B.s(vid, dz ** 2, det) / tp), rmse_lat_tp=np.sqrt(B.s(vid, lat, det) / tp))
                # asociacion de dos pasos (fusion_espejo): error de z de cada emisor evaluable asociado
                gg = g.reset_index(drop=True)
                i = fm.asociar_dos_pasos(p, gg, PX)
                ok = (i >= 0) & gg.evaluable.to_numpy()[np.maximum(i, 0)]
                E[k] = pd.DataFrame({"video_id": gg.video_id.to_numpy()[i[ok]], "pid": gg.particle_id.to_numpy()[i[ok]],
                                     "e": p.z_nm.to_numpy()[ok] - gg.z_nm.to_numpy()[i[ok]]}).drop_duplicates(["video_id", "pid"])
                for met, v in M[k].items():
                    pfh._fila(filas, bloque="global", test=t, semilla=s, sistema=k, metrica=met, v=v)
            # mismos emisores asociados por todos los sistemas
            comun = None
            for k, e in E.items():
                comun = e[["video_id", "pid"]] if comun is None else comun.merge(e[["video_id", "pid"]])
            ee = {k: comun.merge(e, on=["video_id", "pid"]).e.to_numpy() for k, e in E.items()}
            vid = comun.video_id.to_numpy()
            todo = np.ones(len(vid), bool)
            for k in E:
                pfh._fila(filas, bloque="mismos", test=t, semilla=s, sistema=k, metrica="rmse_z_asociadas", v=B.rmse(vid, ee[k], todo))
                pfh._fila(filas, bloque="mismos", test=t, semilla=s, sistema=k, metrica="gruesos_300",
                          v=B.s(vid, np.abs(ee[k]) > 300))
            filas.append(dict(bloque="mismos", test=t, semilla=s, sistema="n", metrica="n", valor=len(vid), ic_lo=np.nan, ic_hi=np.nan))
            refs = [r for r in ("A45", "A45+union+D") if r in M]
            for r in refs:
                for met in ("recall", "precision", "jaccard", "rmse_z_tp", "rmse_lat_tp", "tp", "fp"):
                    pfh._fila(filas, bloque="dif", test=t, semilla=s, sistema=f"P3.0 - {r}", metrica=met, v=M["P3.0"][met] - M[r][met])
                pfh._fila(filas, bloque="dif", test=t, semilla=s, sistema=f"P3.0 - {r}", metrica="rmse_z_asociadas_mismos",
                          v=B.rmse(vid, ee["P3.0"], todo) - B.rmse(vid, ee[r], todo))
                pfh._fila(filas, bloque="dif", test=t, semilla=s, sistema=f"P3.0 - {r}", metrica="gruesos_300_mismos",
                          v=B.s(vid, np.abs(ee["P3.0"]) > 300) - B.s(vid, np.abs(ee[r]) > 300))
    tab = pd.DataFrame(filas)
    tab.to_csv(SALIDA / "p3_evaluacion.csv", index=False)
    (SALIDA / "p3_evaluacion_meta.json").write_text(json.dumps(dict(
        corridas=[str(c) for c in corridas], imagenes="1000-1999 de cada test", n_boot=N_BOOT, semilla_bootstrap=SEMILLA_BOOT),
        indent=1))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    x = tab[tab.bloque.isin(["global", "dif", "mismos"])].copy()
    x["v"] = [f"{v:.4f} [{a:.4f}, {b:.4f}]" if abs(v) < 2 else f"{v:.2f} [{a:.2f}, {b:.2f}]" for v, a, b in zip(x.valor, x.ic_lo, x.ic_hi)]
    print(x.pivot_table(index=["bloque", "metrica", "sistema"], columns=["test", "semilla"], values="v", aggfunc="first").to_string())


def validacion(corridas):
    """Seleccion de lambda / checkpoint: P3 frente a A45 en la validacion (semilla 2, 2000
    imagenes no vistas por A45 ni P2), con el postproc completo. No usa ningun test."""
    import torch
    from config import cargar_config
    from metricas import evaluar, resumen
    from models.p3 import P3Epipolar
    from p3_datos import ConjuntoP3
    from postproc import detectar
    from utils import rejilla_de
    dev = torch.device("cuda")
    filas = []
    for run in corridas:
        conf = json.loads((Path(run) / "config_p3.json").read_text())
        s = conf["semilla"]
        cfg = cargar_config(A45[s] / "config.yaml")
        rej = rejilla_de(cfg)
        C = ConjuntoP3("val", s, rej)
        m = P3Epipolar(rej.z_planos, PX, escala=rej.escala).to(dev)
        m.load_state_dict(torch.load(Path(run) / "p3.pt", map_location=dev, weights_only=False)["modelo"])
        m.eval()
        dets = []
        with torch.no_grad():
            for i0 in range(0, C.n, 8):
                ids = np.arange(i0, min(i0 + 8, C.n))
                V, geo, cand, _ = C.lote(ids, dev)
                d = detectar(m(V, geo, cand, rej.s), rej, cfg.postproc)
                d["video_id"] = ids[d.pop("b").to_numpy()]
                dets.append(d)
        g = C.gt.assign(en_fov=lambda d: d.evaluable)
        for nombre, d in (("A45", C.det.assign(frame=0)), ("P3.0", pd.concat(dets, ignore_index=True).assign(frame=0))):
            r = resumen(*evaluar(d[["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]], g, PX, 150.0, 300.0))
            filas.append(dict(corrida=Path(run).name, semilla=s, lam=conf["lam"], sistema=nombre,
                              **{k: r[k] for k in ("tp", "fp", "recall", "precision", "jaccard", "rmse_z_nm", "rmse_lat_nm")}))
            print(filas[-1], flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(filas)
    previo = SALIDA / "p3_validacion.csv"
    if previo.exists():
        t = pd.concat([pd.read_csv(previo), t]).drop_duplicates(["corrida", "sistema"], keep="last")
    t.to_csv(previo, index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    parte = sys.argv[1]
    if parte == "referencias":
        referencias()
    elif parte == "p3":
        p3(sys.argv[2:4])
    elif parte == "val":
        validacion(sys.argv[2:])
    else:
        analisis(sys.argv[2:4])
