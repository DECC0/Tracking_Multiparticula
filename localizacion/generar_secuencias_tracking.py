"""
Secuencias temporales autenticas para el tracking 3D (resultados/resultados_tracking_p3.md):
videos del simulador con la config de A45 (configs/celula_b45fijo.yaml de la corrida
hypatia_celula45fijo_b45_cerca_s0, variante cerca), no imagenes independientes encadenadas.

    50 cuadros a 10 Hz (dt_s del simulador), emisores con difusion browniana 3D dentro de
    la celula (superficie reflectante), espejo a 45 grados y sus reflejos, n = 4 + idx % 9
    emisores. Cada muestra base idx (celula, geometria, fotones, fondo, posiciones iniciales:
    data.simulacion.generar_muestra con la semilla del conjunto) se simula con los dos D de DS.
    Respecto de la config de entrenamiento solo cambian n_frames, D_rango_um2_s y
    n_emisores_rango. El GT trae la identidad (particle_id) y solo sirve para evaluar.

    seleccion   semilla 7, 10 muestras base x 2 D = 20 secuencias (parametros del enlace)
    evaluacion  semilla 8, 25 muestras base x 2 D = 50 secuencias
    (semillas distintas de train 1, val 2 y los tests 3-6)

Salida en <salida>/<conjunto>/: secuencias.npy (N, T, H, W) uint16 ADU, ground_truth.csv,
muestras.csv (geometria y D por secuencia), config_simulador.json. Con evaluacion, ademas
<salida>/demo/: la primera secuencia de evaluacion con el maximo de emisores a D = 0.2
(elegida por la metadata) como secuencia_demo.tif (TIFF ImageJ multipagina, finterval = dt)
+ config.json (su geometria, camara y dt, que lee infer_tracking_p3.py) +
ground_truth_demo.csv + origen.yaml. Determinista: la misma salida en cualquier corrida.

    PY=~/miniforge3/envs/tesis/bin/python
    $PY localizacion/generar_secuencias_tracking.py [--salida localizacion/datos/tracking_p3] [--procesos 12]
    # demostracion de punta a punta sobre el TIFF (geometria, camara y dt de su config.json):
    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY localizacion/infer_tracking_p3.py \\
        localizacion/datos/tracking_p3/demo/secuencia_demo.tif --modelos p3 a45 --D-um2-s 0.2 \\
        --sigma-loc-nm 15.4495 15.7132 71.9885 --max-gap 10 --largo-min 8 --salida <carpeta>
"""
import argparse
import glob
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
from config import cargar_config  # noqa: E402

PATRON_CORRIDA = "hypatia_celula45fijo_b45_cerca_s0_*"      # A45 s0: su config.yaml define los datos
DATOS = AQUI / "datos" / "tracking_p3"
CONJUNTOS = {"seleccion": dict(semilla=7, n_base=10), "evaluacion": dict(semilla=8, n_base=25)}
T = 50
DS = (0.02, 0.2)                  # um^2/s: paso rms por eje de 63 y 200 nm a 10 Hz
N_MIN, N_CICLO = 4, 9             # n = 4 ... 12 emisores por celula


def corrida():
    c = sorted(glob.glob(str(AQUI / "corridas" / PATRON_CORRIDA)))
    if len(c) != 1:
        raise FileNotFoundError(f"se espera 1 corrida {PATRON_CORRIDA} en localizacion/corridas (hay {len(c)})")
    return Path(c[0])


_G = {}


def _video(args):
    from data.simulacion import generar_muestra, evaluable
    k, idx = args
    cfg_datos, cfg_sim, banco, n_base = _G["cfg_datos"], _G["cfg_sim"], _G["banco"], _G["n_base"]
    n = N_MIN + idx % N_CICLO
    cv = replace(cfg_sim, n_frames=T, D_rango_um2_s=(DS[k], DS[k]), n_emisores_rango=(n, n))
    video, gt, meta = generar_muestra(cfg_datos, cv, banco, idx)
    vid = k * n_base + idx
    gt["video_id"] = vid
    ev = evaluable(gt)
    meta.update(video_id=vid, muestra=idx, D_um2_s=DS[k], n_set=n,
                frac_no_evaluable=float(1 - ev.mean()), n_particulas_evaluables=int(gt[ev].particle_id.nunique()))
    return vid, video, gt, meta


def generar(salida=DATOS, procesos=12, conjuntos=tuple(CONJUNTOS)):
    from multiprocessing import get_context
    from data.dataset import DatasetSimulado
    from data.simulacion import sim, config_muestra
    import tifffile
    salida = Path(salida)
    cfg = cargar_config(corrida() / "config.yaml").datos
    banco = None
    for nombre in conjuntos:
        c = CONJUNTOS[nombre]
        ds = DatasetSimulado(cfg, 1, c["semilla"], banco=banco)      # el banco no depende de la semilla
        banco = ds.banco
        cfg_sim = ds.cfg_sim
        _G.update(cfg_datos=cfg, banco=banco, cfg_sim=cfg_sim, n_base=c["n_base"])
        out = salida / nombre
        out.mkdir(parents=True, exist_ok=True)
        n_v = len(DS) * c["n_base"]
        H, W = cfg_sim.H, cfg_sim.W
        imgs = np.lib.format.open_memmap(out / "secuencias.npy", mode="w+", dtype=np.uint16, shape=(n_v, T, H, W))
        tablas, metas = [], []
        t0 = time.time()
        trabajos = [(k, i) for k in range(len(DS)) for i in range(c["n_base"])]
        with get_context("fork").Pool(procesos) as pool:
            for vid, video, gt, meta in pool.imap_unordered(_video, trabajos):
                imgs[vid] = video
                tablas.append(gt)
                metas.append(meta)
        imgs.flush()
        gt = pd.concat(tablas, ignore_index=True).sort_values(["video_id", "frame", "particle_id"])
        gt.to_csv(out / "ground_truth.csv", index=False)
        m = pd.DataFrame(metas).sort_values("video_id")
        m.to_csv(out / "muestras.csv", index=False)
        sim.guardar_config(replace(cfg_sim, n_frames=T), out / "config_simulador.json", banco)
        print(f"{nombre}: {n_v} secuencias ({T} cuadros, dt {cfg_sim.dt_s} s, semilla {c['semilla']}) -> {out} "
              f"[{time.time() - t0:.0f} s; {gt.groupby('video_id').particle_id.nunique().sum()} trayectorias]", flush=True)
        if nombre == "evaluacion":                     # demo: primera secuencia con el maximo de emisores a D = 0.2
            md = m[m.D_um2_s == DS[1]]
            fila = md[md.n_set == md.n_set.max()].iloc[0]
            v, idx = int(fila.video_id), int(fila.muestra)
            dem = salida / "demo"
            dem.mkdir(parents=True, exist_ok=True)
            n = N_MIN + idx % N_CICLO
            cv = replace(cfg_sim, n_frames=T, D_rango_um2_s=(DS[1], DS[1]), n_emisores_rango=(n, n))
            cm = config_muestra(cfg, cv, idx, int(fila.reintentos))
            assert np.isclose(cm.orientacion_espejo_deg, fila.espejo_orientacion_deg)
            tifffile.imwrite(dem / "secuencia_demo.tif", np.asarray(imgs[v]), imagej=True,
                             metadata={"axes": "TYX", "finterval": cfg_sim.dt_s})
            sim.guardar_config(cm, dem / "config.json", banco)
            gt[gt.video_id == v].to_csv(dem / "ground_truth_demo.csv", index=False)
            (dem / "origen.yaml").write_text(yaml.safe_dump(dict(conjunto="evaluacion", video_id=v, muestra=idx,
                                                                 D_um2_s=DS[1], n_emisores=n)))
            print(f"demo: secuencia {v} de evaluacion -> {dem}/secuencia_demo.tif")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--salida", default=str(DATOS))
    p.add_argument("--procesos", type=int, default=12)
    p.add_argument("--conjuntos", nargs="+", default=list(CONJUNTOS), choices=list(CONJUNTOS))
    a = p.parse_args()
    generar(a.salida, a.procesos, a.conjuntos)


if __name__ == "__main__":
    main()
