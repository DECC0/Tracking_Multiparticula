"""
P3.0: precalculo de las entradas del modulo epipolar (las redes base estan congeladas, asi
que su salida se calcula una sola vez). Diseno: resultados/diseno_p3_physics_informed.md.

Por conjunto (independiente de la red):
    imagenes (N, 96, 96) uint16, geometria por imagen, GT, manchas clasicas (r = 2, k >= 3)
Por conjunto y semilla s de A45 / P2:
    V de A45 disperso (voxeles > 0: b, k, u, v, valor fp16 = exacto), detecciones de A45
    (postproc del checkpoint) con su voxel y su z GT si son TP de un emisor evaluable,
    candidatos de reflejo de la union P2 + clasico con los parametros fijos de
    figuras/p2_union_detectores.py (cabeza P2 conf >= 0.4, clasico r 2 / snr >= 4.5,
    exclusion de 2 px de las detecciones de A45, desduplicacion con r_dup de la semilla)

Conjuntos:
    train   semilla 1, indices 2 000 000 - 2 009 999 (A45 y P2 vieron 0 - 1 999 999)
    val     semilla 2, indices 1000 - 2999 (A45 uso 0 - 999 para elegir su checkpoint)
    test4, test4sin, test5, test6   carpetas de generar_espejo.py (test de semilla 4, su gemelo
            sin luz de reflejo y dos tests nuevos, semillas 5 y 6)

    PY=~/miniforge3/envs/tesis/bin/python
    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY localizacion/p3_precalcular.py train val test4 ...
-> localizacion/datos/p3/<conjunto>_base.npz, <conjunto>_gt.csv.gz, <conjunto>_s<s>.npz
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(1, str(RAIZ / "figuras"))
from config import cargar_config  # noqa: E402
from data.dataset import DatasetSimulado  # noqa: E402
from data.simulacion import sim, config_simulador, COLUMNAS_GEOMETRIA  # noqa: E402
from infer import predecir, leer_entradas, camara_de, batch_por_defecto  # noqa: E402
from postproc import detectar, detectar_reflejos  # noqa: E402
from utils import cargar_modelo, elegir_dispositivo  # noqa: E402

DATOS = RAIZ / "localizacion" / "datos"
SALIDA = DATOS / "p3"
CORRIDAS = RAIZ / "localizacion" / "corridas"
A45 = {s: CORRIDAS / f"hypatia_celula45fijo_b45_cerca_s{s}_20261118-075106" for s in (0, 1)}
P2 = {s: CORRIDAS / f"hypatia_celula45fijo_p2_b45_cerca_s{s}_20261119-110826" for s in (0, 1)}
CONJUNTOS = {"train": dict(seed=1, desfase=2_000_000, n=10_000), "val": dict(seed=2, desfase=1000, n=2000),
             "test4": dict(carpeta=DATOS / "test_celula45fijo_b45_cerca"),
             "test4sin": dict(carpeta=DATOS / "test_celula45fijo_sinrefl_b45_cerca"),
             "test5": dict(carpeta=DATOS / "test_celula45fijo_b45_cerca_semilla5"),
             "test6": dict(carpeta=DATOS / "test_celula45fijo_b45_cerca_semilla6")}
UMBRAL_P2, R_DET, K_DET, EXCLUSION_PX = 0.4, 2, 4.5, 2.0
R_DUP = {0: 175.0, 1: 200.0}                 # calibrados en 0-999 del test de semilla 4 (pud_calibracion.csv)
BATCH = batch_por_defecto(96, 96)        # el de evaluate.py: mismo resultado numerico (fp16) bit a bit

_G = {}


def _simular(i):
    img, gt, meta = _G["ds"].muestra(i)
    return img[0], gt.assign(video_id=i), {c: meta[c] for c in COLUMNAS_GEOMETRIA}


def _manchas(i):
    import tracking_reflejos_mod as refl
    e = sim.adu_a_electrones(_G["imgs"][i], _G["cs"])
    d = pd.DataFrame(refl.detectar_manchas(e, k=3.0, r=R_DET))
    return d.assign(video_id=i)


def base(nombre, procesos=12):
    """Imagenes, geometria, GT y manchas clasicas del conjunto."""
    from multiprocessing import get_context
    import importlib.util
    SALIDA.mkdir(parents=True, exist_ok=True)
    c = CONJUNTOS[nombre]
    t0 = time.time()
    cfg = cargar_config(A45[0] / "config.yaml")
    if "carpeta" in c:
        e = leer_entradas([str(c["carpeta"])])[0]
        imgs = np.asarray(e["imagenes"])
        geo = e["geometria"].copy()
        gt = pd.read_csv(c["carpeta"] / "ground_truth.csv")
        cs = sim.cargar_config(c["carpeta"] / "config_simulador.json")
    else:
        ds = DatasetSimulado(cfg.datos, c["n"], c["seed"])
        ds.desfase = c["desfase"]
        _G["ds"] = ds
        with get_context("fork").Pool(procesos) as pool:
            res = pool.map(_simular, range(c["n"]), chunksize=16)
        imgs = np.stack([r[0] for r in res])
        gt = pd.concat([r[1] for r in res], ignore_index=True)
        geo = pd.DataFrame([r[2] for r in res])
        cs = config_simulador(cfg.datos, c["seed"])
    spec = importlib.util.spec_from_file_location("tracking_reflejos_mod", RAIZ / "tracking" / "reflejos.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["tracking_reflejos_mod"] = mod
    _G.update(imgs=imgs, cs=cs)
    with get_context("fork").Pool(procesos) as pool:
        man = pd.concat(pool.map(_manchas, range(len(imgs)), chunksize=16), ignore_index=True)
    gt["evaluable"] = gt.en_fov & gt.en_rango_z
    np.savez(SALIDA / f"{nombre}_base.npz", imagenes=imgs, **{c_: geo[c_].to_numpy(float) for c_ in COLUMNAS_GEOMETRIA})
    gt.to_csv(SALIDA / f"{nombre}_gt.csv.gz", index=False)
    man.to_csv(SALIDA / f"{nombre}_manchas.csv.gz", index=False)
    print(f"{nombre}: {len(imgs)} imagenes, {len(gt)} emisores, {len(man)} manchas ({time.time() - t0:.0f} s)", flush=True)


def camara(nombre):
    cfg = cargar_config(A45[0] / "config.yaml")
    c = CONJUNTOS[nombre]
    if "carpeta" in c:
        return sim.cargar_config(c["carpeta"] / "config_simulador.json")
    return config_simulador(cfg.datos, c["seed"])


def excluir(det, reales, radio_px=EXCLUSION_PX):
    quita = np.zeros(len(det), bool)
    gr = reales.groupby("video_id").indices
    for v, i in det.groupby("video_id").indices.items():
        j = gr.get(v)
        if j is None:
            continue
        d = np.hypot(det.x_px.to_numpy()[i, None] - reales.x_px.to_numpy()[None, j],
                     det.y_px.to_numpy()[i, None] - reales.y_px.to_numpy()[None, j])
        quita[i] = (d <= radio_px).any(1)
    return det[~quita].reset_index(drop=True)


def union(reales, refl_p2, manchas, px, r_dup):
    """Candidatos de la union (sin GT), como figuras/p2_union_detectores.py."""
    import p2_union_detectores as pud
    p2 = excluir(refl_p2[refl_p2.conf >= UMBRAL_P2].reset_index(drop=True), reales)
    cl = excluir(manchas[(manchas.r == R_DET) & (manchas.snr >= K_DET)].reset_index(drop=True)
                 if "r" in manchas else manchas[manchas.snr >= K_DET].reset_index(drop=True), reales)
    u = pud.unir(p2, cl, px, r_dup)
    return u.assign(origen_id=u.origen.map({"ambos": 0, "p2": 0, "clasico": 1}).astype(int))


def emparejar_gt(det, gt, px):
    """z GT de cada deteccion que es TP de un emisor evaluable (cilindro 150/300 de evaluate.py)."""
    import fusion_espejo as fm
    g = gt.reset_index(drop=True)
    i = fm.asociar(det, g, px, 150.0, 300.0)
    ok = (i >= 0) & g.evaluable.to_numpy()[np.maximum(i, 0)]
    return np.where(ok, g.z_nm.to_numpy()[np.maximum(i, 0)], np.nan)


@torch.no_grad()
def por_semilla(nombre, s):
    t0 = time.time()
    dev = elegir_dispositivo("cuda")
    b = np.load(SALIDA / f"{nombre}_base.npz")
    imgs = b["imagenes"]
    geo = pd.DataFrame({c: b[c] for c in COLUMNAS_GEOMETRIA})
    gt = pd.read_csv(SALIDA / f"{nombre}_gt.csv.gz")
    man = pd.read_csv(SALIDA / f"{nombre}_manchas.csv.gz")
    cs = camara(nombre)
    px = cs.pixel_nm
    ma, cfa, rej = cargar_modelo(A45[s] / "mejor.pt", dev)
    mp, cfp, rejp = cargar_modelo(P2[s] / "mejor_reales.pt", dev)
    vox, dets, refl = [], [], []
    for i0 in range(0, len(imgs), BATCH):
        g = geo.iloc[i0:i0 + BATCH].reset_index(drop=True)
        V = predecir(ma, imgs[i0:i0 + BATCH], cfa, cs, dev, "fp16", g)
        bb, kk, uu, vv = torch.nonzero(V > 0, as_tuple=True)
        vox.append(np.stack([(bb + i0).cpu().numpy(), kk.cpu().numpy(), uu.cpu().numpy(), vv.cpu().numpy()], 1).astype(np.int32))
        vox[-1] = (vox[-1], V[bb, kk, uu, vv].half().cpu().numpy())
        d = detectar(V, rej, cfa.postproc)
        d["b"] += i0
        dets.append(d)
        _, Q = predecir(mp, imgs[i0:i0 + BATCH], cfp, cs, dev, "fp16", g, reflejos=True)
        r = detectar_reflejos(Q, rejp, cfp.postproc)
        r["b"] += i0
        refl.append(r)
    idx = np.concatenate([v[0] for v in vox])
    val = np.concatenate([v[1] for v in vox])
    det = pd.concat(dets, ignore_index=True).rename(columns={"b": "video_id"})
    rf = pd.concat(refl, ignore_index=True).rename(columns={"b": "video_id"})
    det["frame"] = 0
    det["z_gt"] = emparejar_gt(det, gt, px)
    det["k0"] = np.rint((det.z_nm - rej.z_min) / rej.dz + rej.m).astype(int)
    det["u0"] = np.rint((det.y_px + 0.5) * rej.s - 0.5).astype(int)
    det["v0"] = np.rint((det.x_px + 0.5) * rej.s - 0.5).astype(int)
    u = union(det, rf, man, px, R_DUP[s])
    np.savez(SALIDA / f"{nombre}_s{s}.npz", vox_idx=idx, vox_val=val,
             **{f"det_{c}": det[c].to_numpy() for c in ("video_id", "x_px", "y_px", "z_nm", "conf", "z_gt", "k0", "u0", "v0")},
             **{f"cand_{c}": u[c].to_numpy() for c in ("video_id", "x_px", "y_px", "snr", "origen_id")})
    rf.to_csv(SALIDA / f"{nombre}_s{s}_reflejos_p2.csv.gz", index=False)
    print(f"{nombre} s{s}: {len(val)} voxeles ({len(val) / len(imgs):.0f} por imagen), {len(det)} detecciones "
          f"({np.isfinite(det.z_gt).sum()} TP), {len(u)} candidatos ({(u.origen_id == 0).sum()} P2, "
          f"{(u.origen_id == 1).sum()} clasico) ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    for nombre in sys.argv[1:]:
        if not (SALIDA / f"{nombre}_base.npz").exists():
            base(nombre)
        for s in (0, 1):
            if not (SALIDA / f"{nombre}_s{s}.npz").exists():
                por_semilla(nombre, s)
