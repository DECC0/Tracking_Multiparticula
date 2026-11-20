"""
Verificacion de localizacion/infer_p3.py (inferencia de punta a punta del modelo final, P3 fijo
pi = 1). Las imagenes existentes se usan solo como prueba de regresion; nada se elige con ellas.

    regresion   frente a predicciones ya guardadas (mismas imagenes y geometria):
                - val s0 / s1 (2000): modo fijo vs localizacion/datos/p3/eval/ablacion/val_s<s>_P3-fijo
                  y modo a45 vs val_s<s>_A45 (detecciones del precalculo = evaluate.py)
                - test4 (carpeta, por la linea de comandos): modo a45 vs predicciones.csv de
                  evaluate.py de A45 y modo entrenado vs p3_test4_s<s> (P3.0, figuras/p3_evaluacion.py)
    casos       imagenes sin reflejo (test4sin), geometria invalida, imagenes vacias, CPU frente a GPU

Criterios fijados de antemano:
    GPU, mismo lote: identico bit a bit (mismas operaciones en el mismo orden); si no, se acepta
        la misma lista de detecciones con |dz| <= 1e-3 nm y |dxy| <= 1e-5 px (redondeo float32 de
        z ~ 2.5e3 nm: 2.4e-4 nm por ulp)
    CPU (fp32) frente a GPU (fp16 en las redes): no es bit a bit; >= 98 % de detecciones
        emparejadas a <= 50 nm, mediana |dz| <= 2 nm y p99 |dz| <= 20 nm (frente a ~56 nm de RMSE z)

    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY figuras/p3_inferencia_verificar.py regresion casos
-> figuras/p3/p3_inferencia_regresion.csv, p3_inferencia_casos.csv
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "localizacion"))
sys.path.insert(0, str(AQUI))
import infer_p3 as ip  # noqa: E402
import fusion_espejo as fm  # noqa: E402
from data.simulacion import COLUMNAS_GEOMETRIA, sim  # noqa: E402
from infer import camara_de  # noqa: E402

SALIDA = AQUI / "p3"
P3D = RAIZ / "localizacion" / "datos" / "p3"
DATOS = RAIZ / "localizacion" / "datos"
TEST4 = DATOS / "test_celula45fijo_b45_cerca"
TEST4SIN = DATOS / "test_celula45fijo_sinrefl_b45_cerca"
TEST6 = DATOS / "test_celula45fijo_b45_cerca_semilla6"
PX = 98.48484848484848
TMP = P3D / "eval" / "inferencia"
COLS = ["video_id", "x_px", "y_px", "z_nm", "conf"]


def comparar(nuevo, ref, nombre, tol_z=1e-3, tol_xy=1e-5):
    a = nuevo[COLS].reset_index(drop=True)
    b = ref[COLS].reset_index(drop=True)
    bit = len(a) == len(b) and np.array_equal(a.to_numpy(), b.to_numpy())
    a2, b2 = a.assign(frame=0), b.assign(frame=0)
    i = fm.asociar(a2, b2, PX, r_xy=50.0)
    ok = i >= 0
    dz = np.abs(a.z_nm.to_numpy()[ok] - b.z_nm.to_numpy()[i[ok]])
    dxy = np.hypot(a.x_px.to_numpy()[ok] - b.x_px.to_numpy()[i[ok]], a.y_px.to_numpy()[ok] - b.y_px.to_numpy()[i[ok]])
    dc = np.abs(a.conf.to_numpy()[ok] - b.conf.to_numpy()[i[ok]])
    f = dict(prueba=nombre, n_nuevo=len(a), n_ref=len(b), identico_bit_a_bit=bit, emparejadas=int(ok.sum()),
             frac_emparejadas=float(ok.sum() / max(len(b), 1)),
             dz_max_nm=float(dz.max()) if len(dz) else 0.0, dz_mediana_nm=float(np.median(dz)) if len(dz) else 0.0,
             dz_p99_nm=float(np.percentile(dz, 99)) if len(dz) else 0.0,
             dxy_max_px=float(dxy.max()) if len(dxy) else 0.0, dconf_max=float(dc.max()) if len(dc) else 0.0)
    f["pasa"] = bool(bit or (len(a) == len(b) == ok.sum() and f["dz_max_nm"] <= tol_z and f["dxy_max_px"] <= tol_xy))
    print(f, flush=True)
    return f


def regresion():
    dev = torch.device("cuda")
    filas = []
    b = np.load(P3D / "val_base.npz")
    imgs = b["imagenes"]
    geo = pd.DataFrame({c: b[c] for c in COLUMNAS_GEOMETRIA})
    for s in (0, 1):
        for modo, ref in (("a45", "A45"), ("fijo", "P3-fijo")):
            S = ip.cargar_sistema(s, modo, dev)
            cs = camara_de(dict(config_sim=None, nombre="val"), S["cfg_a45"], lambda m: None)
            t0 = time.time()
            d = ip.inferir(S, imgs, geo, cs, procesos=12).rename(columns={"t": "video_id"})
            r = pd.read_csv(P3D / "eval" / "ablacion" / f"val_s{s}_{ref}.csv.gz", float_precision="round_trip")
            filas.append(dict(**comparar(d, r, f"val s{s} {modo} vs {ref} guardado"), t_s=round(time.time() - t0)))
    tmp = Path(tempfile.mkdtemp(dir=TMP))
    for s in (0, 1):
        for modo, ref in (("a45", ip.pre.A45[s] / "evaluacion_local_test_celula45fijo_b45_cerca" / "predicciones.csv"),
                          ("entrenado", P3D / "eval" / f"p3_test4_s{s}.csv.gz")):
            t0 = time.time()
            out = tmp / f"test4_{modo}_s{s}.csv"
            ip.main([str(TEST4), "--modo", modo, "--semilla", str(s), "--salida", str(out), "--dispositivo", "cuda",
                     "--procesos", "12"])
            d = pd.read_csv(out, float_precision="round_trip")
            r = pd.read_csv(ref, float_precision="round_trip")
            filas.append(dict(**comparar(d, r, f"test4 s{s} {modo} (CLI, carpeta) vs guardado"), t_s=round(time.time() - t0)))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "p3_inferencia_regresion.csv", index=False)
    print(t.to_string(index=False))


def casos():
    filas = []
    dev = torch.device("cuda")
    tmp = Path(tempfile.mkdtemp(dir=TMP))
    # 1) sin luz de reflejo (24 imagenes de test4sin): modo a45 = evaluate.py, y fijo frente a a45
    imgs = np.load(TEST4SIN / "imagenes.npy", mmap_mode="r")[:24, 0]
    geo = pd.read_csv(TEST4SIN / "muestras.csv")[COLUMNAS_GEOMETRIA].iloc[:24].reset_index(drop=True)
    cs = sim.cargar_config(TEST4SIN / "config_simulador.json")
    S = ip.cargar_sistema(0, "a45", dev)
    da = ip.inferir(S, imgs, geo, cs).rename(columns={"t": "video_id"})
    ev = pd.read_csv(ip.pre.A45[0] / "evaluacion_local_test_celula45fijo_sinrefl_b45_cerca" / "predicciones.csv",
                     float_precision="round_trip")
    filas.append(dict(caso="sin reflejo: a45 vs evaluate.py (24 imagenes)", **comparar(da, ev[ev.video_id < 24], "")))
    S = ip.cargar_sistema(0, "fijo", dev)
    df = ip.inferir(S, imgs, geo, cs).rename(columns={"t": "video_id"})
    c = comparar(df, da, "", tol_z=np.inf, tol_xy=np.inf)
    filas.append(dict(caso="sin reflejo: fijo vs a45 (informativo)", **c))
    # 2) geometria invalida y entradas invalidas: deben fallar con ValueError
    np.save(tmp / "dos.npy", imgs[:2])
    malos = {"beta NaN": ["--beta", "nan", "--phi", "0", "--p0", "10", "48"],
             "beta = 90": ["--beta", "90", "--phi", "0", "--p0", "10", "48"],
             "beta = -120": ["--beta", "-120", "--phi", "0", "--p0", "10", "48"],
             "p0 infinito": ["--beta", "45", "--phi", "0", "--p0", "inf", "48"],
             "sin geometria": [],
             "geometria incompleta": ["--beta", "45"]}
    pd.DataFrame([geo.iloc[0]] * 3).to_csv(tmp / "geo3.csv", index=False)
    malos["CSV con 3 filas para 2 imagenes"] = ["--geometria", str(tmp / "geo3.csv")]
    np.save(tmp / "nan.npy", np.full((1, 96, 96), np.nan))
    np.save(tmp / "vacio.npy", np.zeros((0, 96, 96), np.uint16))
    for nombre, extra in malos.items():
        filas.append(dict(caso=f"invalida: {nombre}", **_falla([str(tmp / "dos.npy"), *extra], tmp)))
    for nombre, arch in (("imagen con NaN", "nan.npy"), ("arreglo sin imagenes", "vacio.npy")):
        filas.append(dict(caso=f"invalida: {nombre}", **_falla([str(tmp / arch), "--beta", "45", "--phi", "0", "--p0", "10", "48"], tmp)))
    # 3) imagenes vacias (todo 0 ADU, offset constante, offset + ruido de lectura): sin error
    rng = np.random.default_rng(0)
    vac = np.stack([np.zeros((96, 96)), np.full((96, 96), 100.0), 100 + rng.normal(0, 3.26, (96, 96))]).astype(np.uint16)
    np.save(tmp / "vacias.npy", vac)
    for modo in ("fijo", "a45"):
        out = tmp / f"vacias_{modo}.csv"
        ip.main([str(tmp / "vacias.npy"), "--modo", modo, "--beta", "45", "--phi", "0", "--p0", "10", "48",
                 "--camara", str(TEST4 / "config_simulador.json"), "--salida", str(out)])
        d = pd.read_csv(out)
        filas.append(dict(caso=f"vacias ({modo}): 0 ADU / offset / offset + ruido", n_nuevo=len(d),
                          detalle=str(d.groupby("video_id").size().reindex(range(3), fill_value=0).tolist()), pasa=True))
    # 4) CPU (fp32) frente a GPU (fp16), 24 imagenes nuevas de test6 (1000-1023)
    imgs = np.load(TEST6 / "imagenes.npy", mmap_mode="r")[1000:1024, 0]
    geo = pd.read_csv(TEST6 / "muestras.csv")[COLUMNAS_GEOMETRIA].iloc[1000:1024].reset_index(drop=True)
    cs = sim.cargar_config(TEST6 / "config_simulador.json")
    res = {}
    for nd in ("cuda", "cpu"):
        t0 = time.time()
        S = ip.cargar_sistema(0, "fijo", torch.device(nd))
        res[nd] = ip.inferir(S, imgs, geo, cs).rename(columns={"t": "video_id"})
        res[nd + "_t"] = time.time() - t0
    c = comparar(res["cpu"], res["cuda"], "", tol_z=np.inf, tol_xy=np.inf)
    c["pasa"] = bool(c["frac_emparejadas"] >= 0.98 and c["n_nuevo"] >= 0.98 * c["n_ref"] and c["dz_mediana_nm"] <= 2
                     and c["dz_p99_nm"] <= 20)
    filas.append(dict(caso=f"CPU vs GPU, fijo (24 imagenes; {res['cpu_t']:.0f} s vs {res['cuda_t']:.0f} s)", **c))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "p3_inferencia_casos.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.to_string(index=False))


def _falla(argv, tmp):
    try:
        ip.main(argv + ["--salida", str(tmp / "no.csv"), "--modo", "fijo"])
    except ValueError as e:
        return dict(pasa=True, detalle=f"ValueError: {e}")
    except Exception as e:  # noqa: BLE001
        return dict(pasa=False, detalle=f"{type(e).__name__}: {e}")
    return dict(pasa=False, detalle="no fallo")


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for parte in sys.argv[1:]:
        {"regresion": regresion, "casos": casos}[parte]()
