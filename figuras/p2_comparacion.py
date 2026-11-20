"""
P2 (cabeza auxiliar de reflejos) frente a A45: analisis experimental de las dos corridas
completas, sin entrenar nada. Ver resultados/resultados_p2_vs_a45.md.

Corridas (solo lectura):
    A45 s0, s1   hypatia_celula45fijo_b45_cerca_s{0,1}_20261118-075106 (mejor.pt y su
                 evaluacion local en el test con reflejo de semilla 4)
    P2 s0, s1    hypatia_celula45fijo_p2_b45_cerca_s{0,1}_20261119-110826 (mejor_reales.pt =
                 checkpoint principal, mejor.pt = secundario)
Test: localizacion/datos/test_celula45fijo_b45_cerca (2000 imagenes, semilla 4, beta = 45).

Protocolo de localizacion = el de la evaluacion local de A45 (resultados_a45_espejo.md):
localizacion/evaluate.py sin cambios, RTX 3060 local, fp16, postproc del checkpoint (umbral
0.4, masa), cilindro 150 / 300 nm, las 2000 imagenes. IC 95 % por bootstrap de imagenes
(video_id), B = 2000, los mismos pesos para todas las redes (pareado).

Reflejos: la cabeza de P2 (infer.reflejos_de, postproc.detectar_reflejos con
reflejo_umbral = 0.4, fijado en la config antes de entrenar) frente al detector clasico de D
(tracking/reflejos.detectar_manchas, r = 2, k = 4.5, elegido en las imagenes 0-999 en
fusion_espejo_a45, sin las manchas a <= 2 px de una deteccion de la red). Ninguno usa GT
en inferencia. Mismo criterio de correspondencia para los dos: hungaro por imagen, solo
lateral, 150 nm, contra los reflejos GT en el FOV (fusion_espejo.asociar). Cifras en las
imagenes 1000-1999 (las 0-999 son las de calibracion del detector clasico); IC por
bootstrap de esas 1000 imagenes, pareado entre detectores.

Partes:
    manifiesto   sha256 de las entradas de solo lectura -> figuras/p2_comparacion/p2c_entradas_sha256.json
                 (solo si no existe; verificar lo compara)
    evaluar      evaluate.py local de P2 s0/s1 con mejor_reales.pt y mejor.pt
                 -> <corrida>/evaluacion_local_<ckpt>_test_celula45fijo_b45_cerca (~1 min cada una)
    reflejos     pasada de P2 con la cabeza (GPU, fp16), umbral 0.4 y 0.1
                 -> localizacion/datos/p2_comparacion/ (no versionado)
    visibilidad  regenera el GT del test con la config de P2 (reflejo_visible, snr_reflejo) y lo
                 guarda para compararlo con el del Paso 0 (~3 min con 12 procesos)
    analisis     curvas de entrenamiento, localizacion, reflejos, figuras -> figuras/p2_comparacion/
    verificar    comprobaciones; sale con error si alguna falla

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/p2_comparacion.py manifiesto
    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY figuras/p2_comparacion.py evaluar reflejos
    $PY figuras/p2_comparacion.py visibilidad analisis verificar
"""
import hashlib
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
import fusion_espejo as fe  # noqa: E402  (asociar, st, geometria; no escribe nada al importarse)

CORRIDAS = RAIZ / "localizacion" / "corridas"
DATOS = RAIZ / "localizacion" / "datos"
TEST = DATOS / "test_celula45fijo_b45_cerca"
TEST_SIN = DATOS / "test_celula45fijo_sinrefl_b45_cerca"
NOMBRE_TEST = TEST.name
A45 = {0: CORRIDAS / "hypatia_celula45fijo_b45_cerca_s0_20261118-075106",
       1: CORRIDAS / "hypatia_celula45fijo_b45_cerca_s1_20261118-075106"}
P2 = {0: CORRIDAS / "hypatia_celula45fijo_p2_b45_cerca_s0_20261119-110826",
      1: CORRIDAS / "hypatia_celula45fijo_p2_b45_cerca_s1_20261119-110826"}
CKPTS = ("mejor_reales", "mejor")
MANCHAS = DATOS / "fusion_espejo_a45" / "manchas_con.csv.gz"
VISIB_P0 = DATOS / "pinn_paso0" / "visibilidad_test.csv.gz"
VISIB_P2 = DATOS / "p2_comparacion" / "visibilidad_p2_test.csv.gz"   # parte visibilidad
DETECTOR_D = {s: AQUI / "fusion_espejo_a45" / f"A45_s{s}" / "fusion_espejo_detector.csv" for s in (0, 1)}
CRUDOS = DATOS / "p2_comparacion"
SALIDA = AQUI / "p2_comparacion"
MANIFIESTO = SALIDA / "p2c_entradas_sha256.json"
LD_PRELOAD = Path.home() / "miniforge3" / "envs" / "tesis" / "lib" / "libstdc++.so.6"

R_XY_NM, R_Z_NM, AMP = 150.0, 300.0, "fp16"
R_DET, K_DET, EXCLUSION_PX = 2, 4.5, 2.0          # detector clasico de D (fusion_espejo_a45)
UMBRAL_REFL, UMBRAL_REFL_BAJO = 0.4, 0.1
CALIB, EVAL = np.arange(0, 1000), np.arange(1000, 2000)
N_IMG = 2000
N_BOOT, SEMILLA_BOOT = 2000, 20261123
CLAVES = ["video_id", "frame", "particle_id"]

BORDES = {"snr": np.array([0, 1.5, 2, 3, 4.5, 7, 10, 15, np.inf]),
          "z_nm": np.arange(-2500.0, 2500.1, 625.0),
          "d_espejo_nm": np.array([0, 500, 1000, 1500, 2000, 3000, 4000, 6000.0]),
          "snr_reflejo": np.array([0, 1, 2, 3.46, 6, 12, 25, np.inf])}
ETIQUETA = {"snr": "SNR del pico del real", "z_nm": "z del real [nm]", "d_espejo_nm": "distancia al espejo [nm]",
            "snr_reflejo": "SNR del pico del reflejo"}
COLOR = {"A45_s0": "#2a78d6", "A45_s1": "#0b3f7a", "P2_s0": "#eb6834", "P2_s1": "#a8401a",
         "clasico_s0": "#1a9e5c", "clasico_s1": "#0f6b3c", "gris": "#8a8984"}


def dir_eval_local(s, ck):
    return P2[s] / f"evaluacion_local_{ck}_{NOMBRE_TEST}"


def dir_eval_hypatia(s, ck):
    return P2[s] / (f"evaluacion_{NOMBRE_TEST}" if ck == "mejor" else f"evaluacion_mejor_reales_{NOMBRE_TEST}")


EVAL_A45 = {s: A45[s] / f"evaluacion_local_{NOMBRE_TEST}" for s in (0, 1)}


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def entradas_protegidas():
    rutas = [*sorted(TEST.iterdir()), MANCHAS, VISIB_P0, *DETECTOR_D.values()]
    for s in (0, 1):
        rutas += [A45[s] / "mejor.pt", A45[s] / "log.csv", A45[s] / "config.yaml"]
        rutas += [EVAL_A45[s] / f for f in ("gt_eval.csv", "predicciones.csv", "resumen.yaml")]
        rutas += [P2[s] / f for f in ("mejor.pt", "mejor_reales.pt", "ultimo.pt", "log.csv", "log_iter.csv", "config.yaml")]
        for ck in CKPTS:
            rutas += [dir_eval_hypatia(s, ck) / f for f in ("gt_eval.csv", "predicciones.csv", "resumen.yaml")]
    return rutas


def manifiesto():
    SALIDA.mkdir(parents=True, exist_ok=True)
    if MANIFIESTO.exists():
        print(f"ya existe {MANIFIESTO.relative_to(RAIZ)}: no se reescribe")
        return
    m = {str(r.relative_to(RAIZ)): sha256(r) for r in entradas_protegidas()}
    MANIFIESTO.write_text(json.dumps(m, indent=1, sort_keys=True))
    print(f"{len(m)} archivos -> {MANIFIESTO.relative_to(RAIZ)}")


# ----------------------------------------------------------------------------
# evaluar y reflejos (GPU)
# ----------------------------------------------------------------------------

def evaluar(rehacer=False):
    """evaluate.py sin cambios, como la evaluacion local de A45 (mismo comando)."""
    env = dict(os.environ, LD_PRELOAD=str(LD_PRELOAD))
    filas = []
    for s in (0, 1):
        for ck in CKPTS:
            salida = dir_eval_local(s, ck)
            if (salida / "resumen.yaml").exists() and not rehacer:
                print(f"P2 s{s} {ck}: ya existe, se salta")
                continue
            cmd = [sys.executable, str(RAIZ / "localizacion" / "evaluate.py"), str((P2[s] / f"{ck}.pt").relative_to(RAIZ)),
                   str(TEST.relative_to(RAIZ)), "--salida", str(salida.relative_to(RAIZ)), "--r-xy", str(R_XY_NM),
                   "--r-z", str(R_Z_NM), "--amp", AMP, "--dispositivo", "cuda"]
            print(" ".join(cmd[1:]), flush=True)
            t0 = time.time()
            p = subprocess.run(cmd, cwd=RAIZ, env=env, capture_output=True, text=True)
            salida.mkdir(parents=True, exist_ok=True)
            (salida / "evaluate.log").write_text(p.stdout + p.stderr)
            if p.returncode:
                print(p.stdout[-3000:] + p.stderr[-3000:])
                sys.exit(f"evaluate.py fallo en P2 s{s} {ck}")
            filas.append(dict(semilla=s, checkpoint=ck, segundos=round(time.time() - t0, 1)))
            print(f"   {filas[-1]['segundos']} s", flush=True)
    if filas:
        SALIDA.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(filas).to_csv(SALIDA / "p2c_tiempos_evaluacion.csv", index=False)


def reflejos():
    """Una pasada por checkpoint y umbral de reflejos: reales (para comprobar que son los de
    evaluate.py) y reflejos de la cabeza. Entrada: solo la imagen y la geometria del canal de
    distancia (como en evaluate.py); sin GT."""
    from infer import leer_entradas, camara_de, reflejos_de
    from utils import cargar_modelo, elegir_dispositivo, con_postproc
    CRUDOS.mkdir(parents=True, exist_ok=True)
    dispositivo = elegir_dispositivo("cuda")
    entrada = leer_entradas([str(TEST)])[0]
    for s in (0, 1):
        for ck in CKPTS:
            modelo, cfg, _ = cargar_modelo(P2[s] / f"{ck}.pt", dispositivo)
            for u in (UMBRAL_REFL, UMBRAL_REFL_BAJO):
                c = con_postproc(cfg, [f"postproc.reflejo_umbral={u}"])
                cs = camara_de(entrada, c)
                t0 = time.time()
                reales, refl = reflejos_de(modelo, entrada, c, cs, dispositivo, AMP)
                sufijo = f"P2_s{s}_{ck}_u{u:g}"
                reales.to_csv(CRUDOS / f"reales_{sufijo}.csv.gz", index=False)
                refl.to_csv(CRUDOS / f"reflejos_{sufijo}.csv.gz", index=False)
                print(f"P2 s{s} {ck} u = {u:g}: {len(reales)} reales, {len(refl)} reflejos ({time.time() - t0:.0f} s)",
                      flush=True)


_G = {}


def _trabajo_visibilidad(i):
    _, gt, _ = _G["ds"].muestra(i)
    return gt[CLAVES + ["reflejo_en_fov", "snr_reflejo", "reflejo_visible"]]


def visibilidad(procesos=12):
    """GT del test regenerado con la config de P2 (la definicion de visible con que se
    construyo su objetivo); se compara con la del Paso 0 en verificar."""
    from multiprocessing import get_context
    from config import cargar_config
    from data.dataset import DatasetSimulado
    cfg = cargar_config(P2[0] / "config.yaml")
    t0 = time.time()
    _G["ds"] = DatasetSimulado(cfg.datos, N_IMG, 4)
    with get_context("fork").Pool(procesos) as pool:
        partes = pool.map(_trabajo_visibilidad, range(N_IMG), chunksize=8)
    CRUDOS.mkdir(parents=True, exist_ok=True)
    pd.concat(partes, ignore_index=True).to_csv(CRUDOS / "visibilidad_p2_test.csv.gz", index=False)
    print(f"visibilidad de P2 en el test: {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------

class Boot:
    """Pesos multinomiales por imagen; fila 0 = estimacion puntual."""

    def __init__(self, ids, n_boot=N_BOOT, semilla=SEMILLA_BOOT):
        self.ids = np.asarray(ids)
        n = len(self.ids)
        rng = np.random.default_rng(semilla)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def s(self, vid, val=None, m=None):
        vid = np.asarray(vid)
        val = np.ones(len(vid)) if val is None else np.asarray(val, float)
        ok = np.isin(vid, self.ids) if m is None else (np.asarray(m, bool) & np.isin(vid, self.ids))
        k = np.searchsorted(self.ids, vid[ok])
        return self.W @ np.bincount(k, weights=val[ok], minlength=len(self.ids))


def ic(v):
    r = v[1:][np.isfinite(v[1:])]
    if not np.isfinite(v[0]) or not len(r):
        return float(v[0]), np.nan, np.nan
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def fila(bloque, **kw):
    v = kw.pop("v")
    p, lo, hi = ic(v)
    return dict(bloque=bloque, **kw, valor=p, ic_lo=lo, ic_hi=hi)


# ----------------------------------------------------------------------------
# Carga
# ----------------------------------------------------------------------------

def modelos_loc():
    """Evaluaciones de localizacion que se comparan (todas locales, mismo protocolo)."""
    m = {f"A45_s{s}": EVAL_A45[s] for s in (0, 1)}
    m.update({f"P2_s{s}": dir_eval_local(s, "mejor_reales") for s in (0, 1)})
    m.update({f"P2mejor_s{s}": dir_eval_local(s, "mejor") for s in (0, 1)})
    return m


def cargar_loc(carpeta):
    ge = pd.read_csv(carpeta / "gt_eval.csv")
    ge = ge[ge.en_fov].reset_index(drop=True)                 # en_fov = evaluable en gt_eval.csv
    pe = pd.read_csv(carpeta / "predicciones.csv")
    ge["lat2"] = ge.dx_nm**2 + ge.dy_nm**2
    return ge, pe


def metricas_loc(ge, pe, B, m=None):
    vid = ge.video_id.to_numpy()
    det = ge.detectado.to_numpy(bool)
    m = np.ones(len(ge), bool) if m is None else m
    n = B.s(vid, m=m)
    tp = B.s(vid, m=m & det)
    dz = ge.dz_nm.fillna(0).to_numpy()
    out = dict(n=n, tp=tp, recall=div(tp, n),
               rmse_z_nm=np.sqrt(div(B.s(vid, dz**2, m & det), tp)),
               rmse_lat_nm=np.sqrt(div(B.s(vid, ge.lat2.fillna(0), m & det), tp)),
               sesgo_z_nm=div(B.s(vid, dz, m & det), tp))
    if pe is not None:
        fp = B.s(pe.video_id.to_numpy(), m=(~pe.tp & ~pe.fuera_fov).to_numpy())
        out.update(fp=fp, fn=n - tp, precision=div(tp, tp + fp), jaccard=div(tp, n + fp))
    return out


def comun(ga, gb):
    """Emisores evaluables (alineados por clave) detectados por las dos redes."""
    e = ga[CLAVES + ["detectado", "dz_nm", "lat2", "conf", "snr", "z_nm", "d_espejo_nm"]].merge(
        gb[CLAVES + ["detectado", "dz_nm", "lat2", "conf"]], on=CLAVES, suffixes=("_a", "_b"), validate="1:1")
    return e


# ----------------------------------------------------------------------------
# Curvas de entrenamiento
# ----------------------------------------------------------------------------

def curvas():
    filas = []
    logs = {}
    for s in (0, 1):
        a = pd.read_csv(A45[s] / "log.csv")
        p = pd.read_csv(P2[s] / "log.csv")
        logs[s] = (a, p)
        ep_mejor = int(p.epoca[p.mejor].iloc[-1])
        ep_reales = int(p.epoca[p.mejor_reales].iloc[-1])
        fin = p.iloc[-1]
        ult10 = slice(len(p) - 10, len(p))
        d = p.val_reales.to_numpy() - a.val_total.to_numpy()
        dt = p.train_reales.to_numpy() - a.train_total.to_numpy()
        filas.append(dict(
            semilla=s, epocas=len(p), epoca_mejor=ep_mejor, epoca_mejor_reales=ep_reales,
            epoca_mejor_A45=int(a.epoca[a.val_total.idxmin()]),
            val_total_mejor=float(p.val_total.min()), val_reales_min=float(p.val_reales.min()),
            val_reales_en_mejor=float(p.val_reales[p.epoca == ep_mejor].iloc[0]),
            val_reflejos_en_mejor=float(p.val_reflejos[p.epoca == ep_mejor].iloc[0]),
            val_reflejos_min=float(p.val_reflejos.min()), epoca_val_reflejos_min=int(p.epoca[p.val_reflejos.idxmin()]),
            val_total_A45_min=float(a.val_total.min()),
            dif_val_reales_final=float(d[-1]), dif_val_reales_ult10=float(d[ult10].mean()),
            dif_train_reales_ult10=float(dt[ult10].mean()),
            frac_epocas_P2_peor=float((d > 0).mean()), frac_epocas_P2_peor_desde_50=float((d[50:] > 0).mean()),
            lr_final_P2=float(fin.lr), lr_final_A45=float(a.lr.iloc[-1]),
            reducciones_lr_P2=int((p.lr.diff() < 0).sum()), reducciones_lr_A45=int((a.lr.diff() < 0).sum()),
            primera_reduccion_P2=int(p.epoca[p.lr.diff() < 0].iloc[0]),
            primera_reduccion_A45=int(a.epoca[a.lr.diff() < 0].iloc[0]),
            corr_dval_reales_dval_reflejos=float(np.corrcoef(np.diff(p.val_reales), np.diff(p.val_reflejos))[0, 1]),
            corr_dtrain_reales_dtrain_reflejos=float(np.corrcoef(np.diff(p.train_reales), np.diff(p.train_reflejos))[0, 1]),
        ))
    a0, a1 = logs[0][0], logs[1][0]
    seeds_a45 = a0.val_total.to_numpy() - a1.val_total.to_numpy()
    t = pd.DataFrame(filas)
    t["dif_val_A45_s0_menos_s1_ult10"] = float(seeds_a45[-10:].mean())
    t.to_csv(SALIDA / "p2c_entrenamiento.csv", index=False)
    return t, logs


# ----------------------------------------------------------------------------
# Localizacion
# ----------------------------------------------------------------------------

def analisis_localizacion():
    B = Boot(np.arange(N_IMG))
    mods = modelos_loc()
    L = {k: cargar_loc(v) for k, v in mods.items()}
    M = {k: metricas_loc(ge, pe, B) for k, (ge, pe) in L.items()}
    filas = []
    nombres = ("recall", "precision", "jaccard", "rmse_lat_nm", "rmse_z_nm", "sesgo_z_nm")
    for k, m in M.items():
        for met in nombres:
            filas.append(fila("global", modelo=k, metrica=met, v=m[met]))
        for met in ("tp", "fp", "fn", "n"):
            filas.append(dict(bloque="global", modelo=k, metrica=met, valor=float(m[met][0]), ic_lo=np.nan, ic_hi=np.nan))
    comps = [(f"P2_s{s}", f"A45_s{s}") for s in (0, 1)] + [(f"P2mejor_s{s}", f"P2_s{s}") for s in (0, 1)] + \
            [("A45_s0", "A45_s1"), ("P2_s0", "P2_s1")]
    for a, b in comps:
        for met in nombres + ("tp", "fp", "fn"):
            filas.append(fila("global_dif", modelo=f"{a} - {b}", metrica=met, v=M[a][met] - M[b][met]))
    for met in nombres:                                      # (P2 - A45)_s0 - (P2 - A45)_s1
        v = (M["P2_s0"][met] - M["A45_s0"][met]) - (M["P2_s1"][met] - M["A45_s1"][met])
        filas.append(fila("global_dif", modelo="(P2 - A45)_s0 - (P2 - A45)_s1", metrica=met, v=v))
        v = 0.5 * ((M["P2_s0"][met] - M["A45_s0"][met]) + (M["P2_s1"][met] - M["A45_s1"][met]))
        filas.append(fila("global_dif", modelo="media de semillas (P2 - A45)", metrica=met, v=v))

    # mismos emisores detectados por las dos redes de cada semilla, y por las cuatro
    comunes = {}
    for s in (0, 1):
        e = comun(L[f"A45_s{s}"][0], L[f"P2_s{s}"][0])
        comunes[s] = e
        both = (e.detectado_a & e.detectado_b).to_numpy()
        vid = e.video_id.to_numpy()
        n = B.s(vid, m=both)
        za, zb = e.dz_nm_a.fillna(0).to_numpy(), e.dz_nm_b.fillna(0).to_numpy()
        la, lb = e.lat2_a.fillna(0).to_numpy(), e.lat2_b.fillna(0).to_numpy()
        ra, rb = np.sqrt(B.s(vid, za**2, both) / n), np.sqrt(B.s(vid, zb**2, both) / n)
        qa, qb = np.sqrt(B.s(vid, la, both) / n), np.sqrt(B.s(vid, lb, both) / n)
        c = dict(bloque="comunes_par", semilla=s)
        filas += [fila(**c, modelo=f"A45_s{s}", metrica="rmse_z_nm", v=ra),
                  fila(**c, modelo=f"P2_s{s}", metrica="rmse_z_nm", v=rb),
                  fila(**c, modelo=f"P2_s{s} - A45_s{s}", metrica="rmse_z_nm", v=rb - ra),
                  fila(**c, modelo=f"A45_s{s}", metrica="rmse_lat_nm", v=qa),
                  fila(**c, modelo=f"P2_s{s}", metrica="rmse_lat_nm", v=qb),
                  fila(**c, modelo=f"P2_s{s} - A45_s{s}", metrica="rmse_lat_nm", v=qb - qa),
                  dict(**c, modelo="n", metrica="n", valor=float(both.sum()), ic_lo=np.nan, ic_hi=np.nan)]
        za_, zb_ = np.abs(e.dz_nm_a[both]), np.abs(e.dz_nm_b[both])
        filas += [dict(**c, modelo=f"A45_s{s}", metrica="mediana_abs_dz_nm", valor=float(np.median(za_)), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo=f"P2_s{s}", metrica="mediana_abs_dz_nm", valor=float(np.median(zb_)), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo=f"A45_s{s}", metrica="frac_abs_dz_300", valor=float((za_ > 300).mean()), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo=f"P2_s{s}", metrica="frac_abs_dz_300", valor=float((zb_ > 300).mean()), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo=f"P2_s{s} / A45_s{s}", metrica="mediana_razon_conf",
                       valor=float(np.median(e.conf_b[both] / e.conf_a[both])), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo="solo A45", metrica="n", valor=float((e.detectado_a & ~e.detectado_b).sum()), ic_lo=np.nan, ic_hi=np.nan),
                  dict(**c, modelo="solo P2", metrica="n", valor=float((~e.detectado_a & e.detectado_b).sum()), ic_lo=np.nan, ic_hi=np.nan)]
        # SNR de los emisores que solo detecta una de las dos
        for nombre, mm in (("solo A45", e.detectado_a & ~e.detectado_b), ("solo P2", ~e.detectado_a & e.detectado_b),
                           ("ambas", e.detectado_a & e.detectado_b)):
            filas.append(dict(**c, modelo=nombre, metrica="mediana_snr", valor=float(e.snr[mm].median()),
                              ic_lo=np.nan, ic_hi=np.nan))
    # comun a las 4 redes (para comparar entre semillas sobre el mismo conjunto)
    g4 = L["A45_s0"][0][CLAVES + ["detectado", "dz_nm"]].rename(columns={"detectado": "d0", "dz_nm": "z0"})
    for i, k in enumerate(("A45_s1", "P2_s0", "P2_s1"), 1):
        g4 = g4.merge(L[k][0][CLAVES + ["detectado", "dz_nm"]].rename(columns={"detectado": f"d{i}", "dz_nm": f"z{i}"}),
                      on=CLAVES, validate="1:1")
    todos = (g4.d0 & g4.d1 & g4.d2 & g4.d3).to_numpy()
    vid = g4.video_id.to_numpy()
    n4 = B.s(vid, m=todos)
    r4 = {k: np.sqrt(B.s(vid, g4[f"z{i}"].fillna(0)**2, todos) / n4)
          for i, k in enumerate(("A45_s0", "A45_s1", "P2_s0", "P2_s1"))}
    for k, v in r4.items():
        filas.append(fila("comunes_4", modelo=k, metrica="rmse_z_nm", v=v))
    for a, b in (("P2_s0", "A45_s0"), ("P2_s1", "A45_s1"), ("A45_s0", "A45_s1"), ("P2_s0", "P2_s1")):
        filas.append(fila("comunes_4", modelo=f"{a} - {b}", metrica="rmse_z_nm", v=r4[a] - r4[b]))
    filas.append(dict(bloque="comunes_4", modelo="n", metrica="n", valor=float(todos.sum()), ic_lo=np.nan, ic_hi=np.nan))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "p2c_localizacion.csv", index=False)

    # desgloses
    rangos = []
    for var, bordes in (("snr", BORDES["snr"]), ("z_nm", BORDES["z_nm"]), ("d_espejo_nm", BORDES["d_espejo_nm"])):
        for s in (0, 1):
            ga, pa = L[f"A45_s{s}"]
            gb, pb = L[f"P2_s{s}"]
            e = comunes[s]
            for i in range(len(bordes) - 1):
                lo, hi = bordes[i], bordes[i + 1]
                ma = ((ga[var] >= lo) & (ga[var] < hi)).to_numpy()
                mb = ((gb[var] >= lo) & (gb[var] < hi)).to_numpy()
                xa, xb = metricas_loc(ga, None, B, ma), metricas_loc(gb, None, B, mb)
                me = ((e[var] >= lo) & (e[var] < hi) & e.detectado_a & e.detectado_b).to_numpy()
                vid = e.video_id.to_numpy()
                n = B.s(vid, m=me)
                ca = np.sqrt(div(B.s(vid, e.dz_nm_a.fillna(0)**2, me), n))
                cb = np.sqrt(div(B.s(vid, e.dz_nm_b.fillna(0)**2, me), n))
                la = np.sqrt(div(B.s(vid, e.lat2_a.fillna(0), me), n))
                lb = np.sqrt(div(B.s(vid, e.lat2_b.fillna(0), me), n))
                base = dict(variable=var, semilla=s, desde=lo, hasta=hi, n=int(ma.sum()), n_comunes=int(me.sum()))
                for met, v in (("recall_A45", xa["recall"]), ("recall_P2", xb["recall"]),
                               ("dif_recall", xb["recall"] - xa["recall"]),
                               ("rmse_z_A45", xa["rmse_z_nm"]), ("rmse_z_P2", xb["rmse_z_nm"]),
                               ("rmse_z_comun_A45", ca), ("rmse_z_comun_P2", cb), ("dif_rmse_z_comun", cb - ca),
                               ("rmse_lat_comun_A45", la), ("rmse_lat_comun_P2", lb), ("dif_rmse_lat_comun", lb - la)):
                    p, l_, h_ = ic(v)
                    rangos.append(dict(**base, metrica=met, valor=p, ic_lo=l_, ic_hi=h_))
    rangos = pd.DataFrame(rangos)
    rangos.to_csv(SALIDA / "p2c_localizacion_rangos.csv", index=False)
    return tabla, rangos, L


# ----------------------------------------------------------------------------
# Reflejos
# ----------------------------------------------------------------------------

def cargar_gt_reflejos(px, geo):
    gt = pd.read_csv(TEST / "ground_truth.csv")
    d = pd.read_csv(EVAL_A45[0] / "gt_eval.csv")[CLAVES + ["d_espejo_nm"]]
    gt = gt.merge(d, on=CLAVES, how="left", validate="1:1")
    # visible = el objetivo de P2 (reflejo_visible regenerado con su config, snr >= 3.46); el Paso 0
    # usaba SNR50 sin redondear (3.4636): difieren 4 de 13 066 reflejos (V8)
    v = pd.read_csv(VISIB_P2)[CLAVES + ["snr_reflejo", "reflejo_visible"]].rename(columns={"reflejo_visible": "visible"})
    gt = gt.merge(v, on=CLAVES, how="left", validate="1:1")
    R = gt[gt.reflejo_en_fov].reset_index(drop=True)
    R["visible"] = R.visible.astype(bool)
    R["s_gt"], R["t_gt"] = fe.st(R.x_reflejo_px, R.y_reflejo_px, R.video_id, geo, px)
    return gt, R


def excluir(man, pred, radio_px=EXCLUSION_PX):
    """Quita las detecciones de man a <= radio_px de una deteccion de pred (como D)."""
    quita = np.zeros(len(man), bool)
    gp = pred.groupby("video_id").indices
    for v, im in man.groupby("video_id").indices.items():
        ip = gp.get(v)
        if ip is None:
            continue
        d = np.hypot(man.x_px.to_numpy()[im, None] - pred.x_px.to_numpy()[None, ip],
                     man.y_px.to_numpy()[im, None] - pred.y_px.to_numpy()[None, ip])
        quita[im] = (d <= radio_px).any(1)
    return man[~quita].reset_index(drop=True)


def evaluar_reflejos(det, R, gt, geo, px, imagenes):
    """(tabla por reflejo GT, tabla por deteccion) en las imagenes dadas; hungaro solo lateral
    a 150 nm contra todos los reflejos GT en el FOV."""
    det = det[det.video_id.isin(imagenes)].reset_index(drop=True)
    R = R[R.video_id.isin(imagenes)].reset_index(drop=True)
    j = fe.asociar(det, R, px, r_xy=R_XY_NM, cols=("x_px", "y_px", None), gcols=("x_reflejo_px", "y_reflejo_px", None))
    r = R.copy()
    r["det"] = False
    r["x_det"], r["y_det"] = np.nan, np.nan
    ok = j >= 0
    r.loc[j[ok], "det"] = True
    r.loc[j[ok], "x_det"] = det.x_px.to_numpy()[ok]
    r.loc[j[ok], "y_det"] = det.y_px.to_numpy()[ok]
    r["dx_nm"] = (r.x_det - r.x_reflejo_px) * px
    r["dy_nm"] = (r.y_det - r.y_reflejo_px) * px
    r["lat2"] = r.dx_nm**2 + r.dy_nm**2
    s_, t_ = fe.st(r.x_det.fillna(0), r.y_det.fillna(0), r.video_id, geo, px)
    r["ds_nm"] = np.where(r.det, s_ - r.s_gt, np.nan)
    r["dt_nm"] = np.where(r.det, t_ - r.t_gt, np.nan)
    det = det.copy()
    det["tp"] = ok
    det["visible"] = np.where(ok, R.visible.to_numpy()[np.maximum(j, 0)], False)
    # clases de FP: sobre un real (cualquier emisor GT de la imagen a <= 150 nm), duplicado de un
    # reflejo (reflejo GT en el FOV a <= 150 nm, ya asignado a otra deteccion) u otro
    clase = np.where(ok, "tp", "otro").astype(object)
    gg, gr = gt.groupby("video_id").indices, R.groupby("video_id").indices
    for v, idx in det.groupby("video_id").indices.items():
        fp = idx[~ok[idx]]
        if not len(fp):
            continue
        x, y = det.x_px.to_numpy()[fp], det.y_px.to_numpy()[fp]
        ig = gg.get(v, np.zeros(0, int))
        d_real = (np.hypot(x[:, None] - gt.x_px.to_numpy()[None, ig], y[:, None] - gt.y_px.to_numpy()[None, ig]).min(1) * px
                  if len(ig) else np.full(len(fp), np.inf))
        ir = gr.get(v, np.zeros(0, int))
        d_ref = (np.hypot(x[:, None] - R.x_reflejo_px.to_numpy()[None, ir], y[:, None] - R.y_reflejo_px.to_numpy()[None, ir]).min(1) * px
                 if len(ir) else np.full(len(fp), np.inf))
        clase[fp] = np.where(d_real <= R_XY_NM, "sobre_real", np.where(d_ref <= R_XY_NM, "duplicado", "otro"))
    det["clase"] = clase
    return r, det


def metricas_refl(r, det, B, m=None):
    vid = r.video_id.to_numpy()
    m = np.ones(len(r), bool) if m is None else m
    dd = r.det.to_numpy(bool)
    vis = r.visible.to_numpy(bool)
    n_all, tp_all = B.s(vid, m=m), B.s(vid, m=m & dd)
    n_v, tp_v = B.s(vid, m=m & vis), B.s(vid, m=m & vis & dd)
    out = dict(n_all=n_all, tp_all=tp_all, n_vis=n_v, tp_vis=tp_v, recall_todos=div(tp_all, n_all),
               recall_visibles=div(tp_v, n_v), recall_no_visibles=div(tp_all - tp_v, n_all - n_v),
               rmse_lat_nm=np.sqrt(div(B.s(vid, r.lat2.fillna(0), m & dd), tp_all)),
               rmse_lat_visibles_nm=np.sqrt(div(B.s(vid, r.lat2.fillna(0), m & dd & vis), tp_v)),
               sesgo_s_nm=div(B.s(vid, r.ds_nm.fillna(0), m & dd), tp_all),
               sesgo_t_nm=div(B.s(vid, r.dt_nm.fillna(0), m & dd), tp_all))
    if det is not None:
        dv = det.video_id.to_numpy()
        n_det = B.s(dv)
        fp = B.s(dv, m=~det.tp.to_numpy())
        out.update(n_det=n_det, fp=fp, precision=div(tp_all, n_det),
                   f1_todos=div(2 * tp_all, n_det + n_all), jaccard_todos=div(tp_all, n_all + fp),
                   f1_visibles=div(2 * tp_v, 2 * tp_v + fp + (n_v - tp_v)),
                   precision_visibles=div(tp_v, tp_v + fp), fp_por_imagen=div(fp, B.s(np.asarray(B.ids))))
        for c in ("sobre_real", "duplicado", "otro"):
            out[f"fp_{c}"] = B.s(dv, m=(det.clase == c).to_numpy())
    return out


def detectores(s, R, gt, geo, px, imagenes, umbral_p2=UMBRAL_REFL):
    """Detecciones de reflejos de cada detector para la semilla s (sin GT en inferencia)."""
    man = pd.read_csv(MANCHAS)
    man = man[(man.r == R_DET) & (man.snr >= K_DET)].reset_index(drop=True)
    pa = pd.read_csv(EVAL_A45[s] / "predicciones.csv")
    pp = pd.read_csv(dir_eval_local(s, "mejor_reales") / "predicciones.csv")
    refl = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_reales_u{UMBRAL_REFL_BAJO:g}.csv.gz")
    refl = refl[refl.conf >= umbral_p2].reset_index(drop=True)
    return {"P2": refl, "clasico": excluir(man, pa), "clasico_excl_P2": excluir(man, pp),
            "clasico_sin_excl": man.copy(), "P2_excl": excluir(refl, pp)}


def analisis_reflejos():
    cs = fe.sim.cargar_config(TEST / "config_simulador.json")
    px = cs.pixel_nm
    fe.TESTS = {"con": TEST, "sin": TEST_SIN}
    geo = fe.geometria("con")
    gt, R = cargar_gt_reflejos(px, geo)
    B = Boot(EVAL)
    filas, rangos, crudo = [], [], {}
    # barrido en la calibracion (0-999): umbral de la cabeza y k del clasico, solo descriptivo,
    # y umbral de P2 elegido por el mismo criterio que el detector clasico (Jaccard contra los
    # reflejos en el FOV)
    barrido = []
    Bc = Boot(CALIB, n_boot=0)
    for s in (0, 1):
        man = pd.read_csv(MANCHAS)
        man = man[man.r == R_DET]
        pa = pd.read_csv(EVAL_A45[s] / "predicciones.csv")
        man_ex = excluir(man.reset_index(drop=True), pa)
        for k in np.round(np.arange(3.0, 12.01, 0.5), 2):
            r, d = evaluar_reflejos(man_ex[man_ex.snr >= k], R, gt, geo, px, CALIB)
            m = metricas_refl(r, d, Bc)
            barrido.append(dict(semilla=s, detector="clasico", parametro=k, **{c: float(m[c][0]) for c in
                           ("precision", "recall_todos", "recall_visibles", "jaccard_todos", "f1_visibles", "tp_all", "fp")}))
        refl = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_reales_u{UMBRAL_REFL_BAJO:g}.csv.gz")
        for u in np.round(np.arange(0.1, 0.951, 0.05), 2):
            r, d = evaluar_reflejos(refl[refl.conf >= u], R, gt, geo, px, CALIB)
            m = metricas_refl(r, d, Bc)
            barrido.append(dict(semilla=s, detector="P2", parametro=u, **{c: float(m[c][0]) for c in
                           ("precision", "recall_todos", "recall_visibles", "jaccard_todos", "f1_visibles", "tp_all", "fp")}))
    barrido = pd.DataFrame(barrido)
    barrido.to_csv(SALIDA / "p2c_reflejos_barrido_calibracion.csv", index=False)
    u_cal = {s: float(barrido[(barrido.semilla == s) & (barrido.detector == "P2")].set_index("parametro")
                      .jaccard_todos.idxmax()) for s in (0, 1)}

    nombres = ("precision", "recall_todos", "recall_visibles", "recall_no_visibles", "f1_todos", "f1_visibles",
               "jaccard_todos", "rmse_lat_nm", "rmse_lat_visibles_nm", "sesgo_s_nm", "sesgo_t_nm", "fp_por_imagen")
    conteos = ("n_det", "tp_all", "tp_vis", "n_vis", "n_all", "fp", "fp_sobre_real", "fp_duplicado", "fp_otro")
    for s in (0, 1):
        D = detectores(s, R, gt, geo, px, EVAL)
        D["P2_ucal"] = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_reales_u{UMBRAL_REFL_BAJO:g}.csv.gz")
        D["P2_ucal"] = D["P2_ucal"][D["P2_ucal"].conf >= u_cal[s]].reset_index(drop=True)
        T = {k: evaluar_reflejos(v, R, gt, geo, px, EVAL) for k, v in D.items()}
        crudo[s] = T
        Mt = {k: metricas_refl(r, d, B) for k, (r, d) in T.items()}
        for k, m in Mt.items():
            for met in nombres:
                filas.append(fila("global", semilla=s, detector=k, metrica=met, v=m[met]))
            for met in conteos:
                filas.append(dict(bloque="global", semilla=s, detector=k, metrica=met, valor=float(m[met][0]),
                                  ic_lo=np.nan, ic_hi=np.nan))
        for a, b in (("P2", "clasico"), ("P2", "clasico_excl_P2"), ("P2_excl", "clasico_excl_P2"), ("P2_ucal", "clasico")):
            for met in nombres:
                filas.append(fila("global_dif", semilla=s, detector=f"{a} - {b}", metrica=met, v=Mt[a][met] - Mt[b][met]))
        # reflejos detectados por los dos (P2 y clasico de D)
        ra, rb = T["P2"][0], T["clasico"][0]
        both = (ra.det & rb.det).to_numpy()
        vid = ra.video_id.to_numpy()
        n = B.s(vid, m=both)
        qa = np.sqrt(B.s(vid, ra.lat2.fillna(0), both) / n)
        qb = np.sqrt(B.s(vid, rb.lat2.fillna(0), both) / n)
        for nom, v in (("P2", qa), ("clasico", qb), ("P2 - clasico", qa - qb)):
            filas.append(fila("comunes", semilla=s, detector=nom, metrica="rmse_lat_nm", v=v))
        for nom, rr in (("P2", ra), ("clasico", rb)):
            filas.append(fila("comunes", semilla=s, detector=nom, metrica="sesgo_s_nm",
                              v=B.s(vid, rr.ds_nm.fillna(0), both) / n))
        filas += [dict(bloque="comunes", semilla=s, detector="n", metrica="n", valor=float(both.sum()), ic_lo=np.nan, ic_hi=np.nan),
                  dict(bloque="comunes", semilla=s, detector="solo P2", metrica="n", valor=float((ra.det & ~rb.det).sum()),
                       ic_lo=np.nan, ic_hi=np.nan),
                  dict(bloque="comunes", semilla=s, detector="solo clasico", metrica="n", valor=float((~ra.det & rb.det).sum()),
                       ic_lo=np.nan, ic_hi=np.nan),
                  dict(bloque="comunes", semilla=s, detector="union", metrica="recall_visibles",
                       valor=float(((ra.det | rb.det) & ra.visible).sum() / ra.visible.sum()), ic_lo=np.nan, ic_hi=np.nan),
                  dict(bloque="umbral_calibrado", semilla=s, detector="P2", metrica="umbral", valor=u_cal[s],
                       ic_lo=np.nan, ic_hi=np.nan)]
        # desgloses por SNR del reflejo y distancia al espejo
        for var in ("snr_reflejo", "d_espejo_nm"):
            bordes = BORDES[var]
            for i in range(len(bordes) - 1):
                lo, hi = bordes[i], bordes[i + 1]
                mm = ((ra[var] >= lo) & (ra[var] < hi)).to_numpy()
                xa, xb = metricas_refl(ra, None, B, mm), metricas_refl(rb, None, B, mm)
                mc = mm & both
                nc = B.s(vid, m=mc)
                ca = np.sqrt(div(B.s(vid, ra.lat2.fillna(0), mc), nc))
                cb = np.sqrt(div(B.s(vid, rb.lat2.fillna(0), mc), nc))
                base = dict(variable=var, semilla=s, desde=lo, hasta=hi, n=int(mm.sum()),
                            n_visibles=int((mm & ra.visible.to_numpy()).sum()), n_comunes=int(mc.sum()))
                for met, v in (("recall_P2", xa["recall_todos"]), ("recall_clasico", xb["recall_todos"]),
                               ("dif_recall", xa["recall_todos"] - xb["recall_todos"]),
                               ("rmse_lat_P2", xa["rmse_lat_nm"]), ("rmse_lat_clasico", xb["rmse_lat_nm"]),
                               ("rmse_lat_comun_P2", ca), ("rmse_lat_comun_clasico", cb), ("dif_rmse_lat_comun", ca - cb)):
                    p, l_, h_ = ic(v)
                    rangos.append(dict(**base, metrica=met, valor=p, ic_lo=l_, ic_hi=h_))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "p2c_reflejos.csv", index=False)
    rangos = pd.DataFrame(rangos)
    rangos.to_csv(SALIDA / "p2c_reflejos_rangos.csv", index=False)
    # calibracion (0-999) en el punto de operacion: estabilidad entre mitades
    cal = []
    for s in (0, 1):
        D = detectores(s, R, gt, geo, px, CALIB)
        for k in ("P2", "clasico"):
            r, d = evaluar_reflejos(D[k], R, gt, geo, px, CALIB)
            m = metricas_refl(r, d, Bc)
            cal.append(dict(semilla=s, detector=k, **{c: float(m[c][0]) for c in nombres + conteos}))
    pd.DataFrame(cal).to_csv(SALIDA / "p2c_reflejos_calibracion.csv", index=False)
    return tabla, rangos, barrido, crudo, (gt, R, geo, px)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _guardar(fig, nombre):
    fig.savefig(SALIDA / f"{nombre}.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / f"{nombre}.pdf", bbox_inches="tight")


def figura_curvas(logs):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for s in (0, 1):
        a, p = logs[s]
        ax[0, 0].plot(a.epoca, a.val_total, color=COLOR[f"A45_s{s}"], label=f"A45 s{s} (val)")
        ax[0, 0].plot(p.epoca, p.val_reales, color=COLOR[f"P2_s{s}"], label=f"P2 s{s} (val, reales)")
        ax[0, 0].plot(p.epoca, p.train_reales, color=COLOR[f"P2_s{s}"], ls=":", lw=1, label=f"P2 s{s} (train, reales)")
        ax[0, 0].plot(a.epoca, a.train_total, color=COLOR[f"A45_s{s}"], ls=":", lw=1, label=f"A45 s{s} (train)")
        ax[0, 1].plot(p.epoca, p.val_reales - a.val_total, color=COLOR[f"P2_s{s}"], label=f"val: P2 s{s} - A45 s{s}")
        ax[0, 1].plot(p.epoca, p.train_reales - a.train_total, color=COLOR[f"P2_s{s}"], ls=":", lw=1,
                      label=f"train: P2 s{s} - A45 s{s}")
        ax[1, 0].plot(p.epoca, p.val_reflejos, color=COLOR[f"P2_s{s}"], label=f"P2 s{s} (val)")
        ax[1, 0].plot(p.epoca, p.train_reflejos, color=COLOR[f"P2_s{s}"], ls=":", lw=1, label=f"P2 s{s} (train)")
        ax[1, 1].semilogy(a.epoca, a.lr, color=COLOR[f"A45_s{s}"], label=f"A45 s{s}")
        ax[1, 1].semilogy(p.epoca, p.lr, color=COLOR[f"P2_s{s}"], ls="--", label=f"P2 s{s}")
        for ep in p.epoca[p.mejor_reales]:
            pass
        ax[0, 0].plot(p.epoca[p.mejor_reales].iloc[-1], p.val_reales[p.mejor_reales].iloc[-1], "v", color=COLOR[f"P2_s{s}"])
    a0, a1 = logs[0][0], logs[1][0]
    ax[0, 1].plot(a0.epoca, a0.val_total - a1.val_total, color=COLOR["gris"], label="val: A45 s0 - A45 s1")
    ax[0, 1].axhline(0, color="k", lw=0.6)
    ax[0, 0].set_ylim(0.28, 0.42)
    ax[0, 1].set_ylim(-0.03, 0.07)
    ax[0, 0].set_title("a) perdida del volumen (reales): P2 frente a A45")
    ax[0, 1].set_title("b) diferencia de la perdida de reales")
    ax[1, 0].set_title("c) perdida de la cabeza de reflejos (P2)")
    ax[1, 1].set_title("d) tasa de aprendizaje")
    for a_ in ax.flat:
        a_.set_xlabel("epoca")
        a_.legend(fontsize=7, frameon=False)
        a_.grid(alpha=0.3)
    ax[0, 0].set_ylabel("MSE + Dice")
    ax[1, 0].set_ylabel("MSE + Dice (reflejos)")
    fig.tight_layout()
    _guardar(fig, "fig_p2c_curvas")
    plt.close(fig)


def figura_localizacion(tabla, rangos):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    g = tabla[tabla.bloque == "global_dif"]
    mets = [("recall", "recall"), ("precision", "precision"), ("jaccard", "Jaccard")]
    for j, (s, desp) in enumerate(((0, -0.12), (1, 0.12))):
        d = g[g.modelo == f"P2_s{s} - A45_s{s}"].set_index("metrica")
        for i, (m, _) in enumerate(mets):
            r = d.loc[m]
            ax[0, 0].errorbar(i + desp, r.valor, yerr=[[r.valor - r.ic_lo], [r.ic_hi - r.valor]], fmt="o",
                              color=COLOR[f"P2_s{s}"], label=f"s{s}" if i == 0 else None, capsize=3)
        for i, m in enumerate(("rmse_z_nm", "rmse_lat_nm")):
            r = d.loc[m]
            ax[0, 1].errorbar(i + desp, r.valor, yerr=[[r.valor - r.ic_lo], [r.ic_hi - r.valor]], fmt="o",
                              color=COLOR[f"P2_s{s}"], label=f"s{s} global" if i == 0 else None, capsize=3)
        c = tabla[(tabla.bloque == "comunes_par") & (tabla.semilla == s) & (tabla.modelo == f"P2_s{s} - A45_s{s}")].set_index("metrica")
        for i, m in enumerate(("rmse_z_nm", "rmse_lat_nm")):
            r = c.loc[m]
            ax[0, 1].errorbar(i + desp + 0.05, r.valor, yerr=[[r.valor - r.ic_lo], [r.ic_hi - r.valor]], fmt="s",
                              mfc="white", color=COLOR[f"P2_s{s}"], label=f"s{s} mismos emisores" if i == 0 else None, capsize=3)
    ref = g[g.modelo == "A45_s0 - A45_s1"].set_index("metrica")
    for i, (m, _) in enumerate(mets):
        ax[0, 0].plot(i, ref.loc[m].valor, "x", color=COLOR["gris"], label="A45 s0 - s1" if i == 0 else None)
    for i, m in enumerate(("rmse_z_nm", "rmse_lat_nm")):
        ax[0, 1].plot(i, ref.loc[m].valor, "x", color=COLOR["gris"], label="A45 s0 - s1 (global)" if i == 0 else None)
    ax[0, 0].set_xticks(range(3), [x[1] for x in mets])
    ax[0, 1].set_xticks(range(2), ["RMSE z", "RMSE lateral"])
    ax[0, 0].set_title("a) P2 - A45: deteccion (IC 95 %)")
    ax[0, 1].set_title("b) P2 - A45: RMSE [nm]")
    ax[0, 0].set_ylabel("diferencia")
    ax[0, 1].set_ylabel("diferencia [nm]")
    paneles = [(ax[0, 2], "snr", "recall_A45", "recall_P2", "recall", True),
               (ax[1, 0], "snr", "dif_rmse_z_comun", None, "P2 - A45, RMSE z mismos emisores [nm]", True),
               (ax[1, 1], "z_nm", "dif_rmse_z_comun", None, "P2 - A45, RMSE z mismos emisores [nm]", False),
               (ax[1, 2], "d_espejo_nm", "dif_rmse_z_comun", None, "P2 - A45, RMSE z mismos emisores [nm]", False)]
    for a_, var, m1, m2, ylab, logx in paneles:
        for s in (0, 1):
            d = rangos[(rangos.variable == var) & (rangos.semilla == s)]
            for m, col, ls in ((m1, COLOR[f"P2_s{s}"] if m2 is None else COLOR[f"A45_s{s}"], "-"),
                               (m2, COLOR[f"P2_s{s}"], "--")):
                if m is None:
                    continue
                x = d[d.metrica == m]
                hi = np.where(np.isinf(x.hasta), x.desde * 2, x.hasta)
                c = np.sqrt(np.maximum(x.desde, 0.5) * hi) if logx else 0.5 * (x.desde + hi)
                a_.errorbar(c, x.valor, yerr=[x.valor - x.ic_lo, x.ic_hi - x.valor], color=col, ls=ls, marker="o",
                            ms=3, capsize=2, label=f"{m.split('_')[-1] if m2 else 'P2 - A45'} s{s}")
        if m2 is None:
            a_.axhline(0, color="k", lw=0.6)
        if logx:
            a_.set_xscale("log")
        a_.set_xlabel(ETIQUETA[var])
        a_.set_ylabel(ylab)
    ax[0, 2].set_title("c) recall por SNR del real")
    ax[1, 0].set_title("d) por SNR del real")
    ax[1, 1].set_title("e) por z del real")
    ax[1, 2].set_title("f) por distancia al espejo")
    for a_ in ax.flat:
        if a_ in (ax[0, 0], ax[0, 1]):
            a_.axhline(0, color="k", lw=0.6)
        a_.legend(fontsize=7, frameon=False)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _guardar(fig, "fig_p2c_localizacion")
    plt.close(fig)


def figura_reflejos(tabla, rangos, barrido):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for s in (0, 1):
        for var, a_ in (("snr_reflejo", ax[0, 0]), ("d_espejo_nm", ax[0, 1])):
            d = rangos[(rangos.variable == var) & (rangos.semilla == s)]
            for m, col, ls, nom in (("recall_P2", COLOR[f"P2_s{s}"], "-", "P2"), ("recall_clasico", COLOR[f"clasico_s{s}"], "--", "clasico")):
                x = d[d.metrica == m]
                hi = np.where(np.isinf(x.hasta), x.desde * 2, x.hasta)
                c = np.sqrt(np.maximum(x.desde, 0.5) * hi) if var == "snr_reflejo" else 0.5 * (x.desde + hi)
                a_.errorbar(c, x.valor, yerr=[x.valor - x.ic_lo, x.ic_hi - x.valor], color=col, ls=ls, marker="o", ms=3,
                            capsize=2, label=f"{nom} s{s}")
        d = rangos[(rangos.variable == "snr_reflejo") & (rangos.semilla == s)]
        for m, col, ls, nom in (("rmse_lat_comun_P2", COLOR[f"P2_s{s}"], "-", "P2"),
                                ("rmse_lat_comun_clasico", COLOR[f"clasico_s{s}"], "--", "clasico")):
            x = d[(d.metrica == m) & (d.n_comunes >= 20)]
            hi = np.where(np.isinf(x.hasta), x.desde * 2, x.hasta)
            c = np.sqrt(np.maximum(x.desde, 0.5) * hi)
            ax[1, 0].errorbar(c, x.valor, yerr=[x.valor - x.ic_lo, x.ic_hi - x.valor], color=col, ls=ls, marker="o", ms=3,
                              capsize=2, label=f"{nom} s{s}")
        b = barrido[barrido.semilla == s]
        for det, col, nom in (("P2", COLOR[f"P2_s{s}"], "P2 (umbral)"), ("clasico", COLOR[f"clasico_s{s}"], "clasico (k)")):
            x = b[b.detector == det]
            ax[1, 1].plot(x.recall_visibles, x.precision, color=col, marker=".", ms=3, label=f"{nom} s{s}")
            op = x[np.isclose(x.parametro, UMBRAL_REFL if det == "P2" else K_DET)]
            ax[1, 1].plot(op.recall_visibles, op.precision, "o", mfc="white", color=col, ms=8)
    ax[0, 0].axvline(3.46, color=COLOR["gris"], ls=":", lw=1)
    ax[1, 0].axvline(3.46, color=COLOR["gris"], ls=":", lw=1)
    for a_ in (ax[0, 0], ax[1, 0]):
        a_.set_xscale("log")
        a_.set_xlabel(ETIQUETA["snr_reflejo"])
    ax[0, 1].set_xlabel(ETIQUETA["d_espejo_nm"])
    ax[0, 0].set_ylabel("recall (todos los reflejos en el FOV)")
    ax[0, 1].set_ylabel("recall (todos los reflejos en el FOV)")
    ax[1, 0].set_ylabel("RMSE lateral, reflejos detectados por los dos [nm]")
    ax[1, 1].set_xlabel("recall de reflejos visibles")
    ax[1, 1].set_ylabel("precision")
    ax[0, 0].set_title("a) recall por SNR del reflejo (1000-1999)")
    ax[0, 1].set_title("b) recall por distancia al espejo (1000-1999)")
    ax[1, 0].set_title("c) RMSE lateral sobre los mismos reflejos (1000-1999)")
    ax[1, 1].set_title("d) barrido en la calibracion (0-999); o = punto fijado")
    for a_ in ax.flat:
        a_.legend(fontsize=7, frameon=False)
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _guardar(fig, "fig_p2c_reflejos")
    plt.close(fig)


def figura_ejemplos(crudo, ctx, s=0, n=3):
    import matplotlib.pyplot as plt
    gt, R, geo, px = ctx
    T = crudo[s]
    r_p2, d_p2 = T["P2"]
    _, d_cl = T["clasico"]
    imgs = np.load(TEST / "imagenes.npy", mmap_mode="r")
    cuenta = R[R.video_id.isin(EVAL)].groupby("video_id").size()
    elegidas = cuenta[cuenta >= 6].index[:n]                  # regla fija: las primeras con >= 6 reflejos en el FOV
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 4.8))
    for a_, v in zip(np.atleast_1d(ax), elegidas):
        a_.imshow(imgs[v, 0], cmap="gray")
        g = gt[(gt.video_id == v) & gt.en_fov]
        a_.plot(g.x_px, g.y_px, "+", color="#ffd400", ms=7, mew=1.2, label="real (GT)")
        rr = r_p2[r_p2.video_id == v]
        a_.plot(rr.x_reflejo_px[rr.visible], rr.y_reflejo_px[rr.visible], "o", mfc="none", color="#ffffff", ms=11,
                label="reflejo GT visible")
        a_.plot(rr.x_reflejo_px[~rr.visible], rr.y_reflejo_px[~rr.visible], "o", mfc="none", color="#9a9a9a", ms=11,
                ls="none", label="reflejo GT no visible")
        dp = d_p2[d_p2.video_id == v]
        a_.plot(dp.x_px, dp.y_px, "x", color=COLOR["P2_s0"], ms=7, mew=1.5, label="cabeza P2")
        dc = d_cl[d_cl.video_id == v]
        a_.plot(dc.x_px, dc.y_px, "s", mfc="none", color="#3fd18a", ms=6, mew=1.2, label="clasico (D)")
        g_ = geo.loc[v]
        f = np.radians(g_.phi)
        t = np.linspace(-150, 150, 2)
        a_.plot(g_.p0x - t * np.sin(f), g_.p0y + t * np.cos(f), color="#00b7ff", lw=0.8, ls="--")
        a_.set_xlim(-0.5, imgs.shape[-1] - 0.5)
        a_.set_ylim(imgs.shape[-2] - 0.5, -0.5)
        a_.set_title(f"imagen {v}: {len(rr)} reflejos en el FOV, {int(rr.visible.sum())} visibles", fontsize=9)
        a_.set_xticks([])
        a_.set_yticks([])
    np.atleast_1d(ax)[0].legend(fontsize=7, loc="lower left", framealpha=0.7)
    fig.tight_layout()
    _guardar(fig, "fig_p2c_ejemplos")
    plt.close(fig)


def analisis():
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ent, logs = curvas()
    loc, loc_r, _ = analisis_localizacion()
    ref, ref_r, barrido, crudo, ctx = analisis_reflejos()
    figura_curvas(logs)
    figura_localizacion(loc, loc_r)
    figura_reflejos(ref, ref_r, barrido)
    figura_ejemplos(crudo, ctx)
    json.dump(dict(n_boot=N_BOOT, semilla_bootstrap=SEMILLA_BOOT, unidad_remuestreo="video_id (imagen)",
                   localizacion="2000 imagenes", reflejos="imagenes 1000-1999 (0-999: calibracion del clasico)",
                   detector_clasico=dict(r=R_DET, k=K_DET, exclusion_px=EXCLUSION_PX), umbral_reflejos_P2=UMBRAL_REFL,
                   r_xy_nm=R_XY_NM, r_z_nm=R_Z_NM, segundos=round(time.time() - t0, 1)),
              open(SALIDA / "p2c_meta.json", "w"), indent=1)
    print(f"analisis listo en {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# verificar
# ----------------------------------------------------------------------------

def verificar():
    import torch
    import yaml
    from config import cargar_config, a_dict
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    # V1 archivos
    falta = []
    for s in (0, 1):
        falta += [str(p.relative_to(RAIZ)) for p in [P2[s] / f for f in ("mejor.pt", "mejor_reales.pt", "log.csv")] if not p.exists()]
        for ck in CKPTS:
            for d in (dir_eval_hypatia(s, ck), dir_eval_local(s, ck)):
                falta += [str((d / f).relative_to(RAIZ)) for f in ("resumen.yaml", "gt_eval.csv", "predicciones.csv")
                          if not (d / f).exists()]
        falta += [str(p.relative_to(RAIZ)) for p in [A45[s] / "mejor.pt", A45[s] / "log.csv", EVAL_A45[s] / "gt_eval.csv",
                                                     EVAL_A45[s] / "predicciones.csv"] if not p.exists()]
    chequeo("V1 archivos de P2 (mejor.pt, mejor_reales.pt, log.csv, evaluaciones) y A45", not falta, f"faltan: {falta or 'ninguno'}")

    # V2 checkpoints
    det = []
    ok2 = True
    for s in (0, 1):
        ck = {k: torch.load(P2[s] / f"{k}.pt", map_location="cpu", weights_only=False) for k in ("mejor", "mejor_reales", "ultimo")}
        igual = all(torch.equal(ck["mejor"]["modelo"][n], ck[o]["modelo"][n]) for o in ("mejor_reales", "ultimo") for n in ck["mejor"]["modelo"])
        lg = pd.read_csv(P2[s] / "log.csv")
        ep = {k: ck[k]["epoca"] for k in ck}
        ok2 &= igual and ep["mejor"] == int(lg.epoca[lg.val_total.idxmin()]) and ep["mejor_reales"] == int(lg.epoca[lg.val_reales.idxmin()])
        ok2 &= ck["mejor"]["convencion_z"] == ck["mejor_reales"]["convencion_z"]
        det.append(f"s{s}: epocas {ep}, pesos mejor = mejor_reales = ultimo: {igual}; argmin val_total {int(lg.epoca[lg.val_total.idxmin()])}, "
                   f"argmin val_reales {int(lg.epoca[lg.val_reales.idxmin()])}")
    chequeo("V2 epocas de mejor.pt y mejor_reales.pt = argmin de log.csv; pesos", ok2, "; ".join(det))

    # V3 configs
    det, ok3 = [], True
    for s in (0, 1):
        d = fe_dif(a_dict(cargar_config(A45[s] / "config.yaml")), a_dict(cargar_config(P2[s] / "config.yaml")))
        ok3 &= set(d) == {"datos.reflejos", "modelo.cabeza_reflejos", "entrenamiento.nombre"}
        det.append(f"s{s}: {sorted(d)}")
    chequeo("V3 config de la corrida P2 frente a A45: solo reflejos, cabeza y nombre", ok3, "; ".join(det))

    # V4 mismo test y mismos parametros de evaluacion
    evals = {f"A45_s{s}": EVAL_A45[s] for s in (0, 1)}
    for s in (0, 1):
        for ck in CKPTS:
            evals[f"P2_s{s}_{ck}_local"] = dir_eval_local(s, ck)
            evals[f"P2_s{s}_{ck}_hypatia"] = dir_eval_hypatia(s, ck)
    gt_test = pd.read_csv(TEST / "ground_truth.csv")
    cols_gt = [c for c in gt_test.columns if c != "en_fov"]
    ok4, det = True, []
    for k, d in evals.items():
        ge = pd.read_csv(d / "gt_eval.csv")
        igual = len(ge) == len(gt_test) and all(np.array_equal(ge[c].to_numpy(), gt_test[c].to_numpy()) for c in cols_gt
                                               if gt_test[c].dtype != float) and all(
            np.allclose(ge[c].to_numpy(), gt_test[c].to_numpy(), rtol=1e-15, atol=0, equal_nan=True) for c in cols_gt if gt_test[c].dtype == float)
        y = yaml.safe_load(open(d / "resumen.yaml"))
        pp = {c: y["postproc"][c] for c in ("umbral", "radio_xy_vox", "radio_z_planos", "radio_cm_xy_vox", "radio_cm_z_planos", "confianza")}
        params = (tuple(y["entradas"]), y["n_imagenes"], y["r_xy_nm"], y["r_z_nm"], y["amp"], tuple(pp.items()))
        det.append((k, igual, params, int(ge.en_fov.sum())))
        ok4 &= igual
    p0 = det[0][2]
    ok4 &= all(x[2] == p0 for x in det) and all(x[3] == 12968 for x in det)
    sha = subprocess.run(["sha256sum", "-c", "--strict", "hypatia/test_celula45fijo_b45_cerca.sha256"], cwd=RAIZ,
                         capture_output=True, text=True).returncode == 0
    chequeo("V4 las 10 evaluaciones: mismo test (GT fila a fila), 2000 imagenes, 12 968 evaluables, mismos parametros",
            ok4 and sha, f"sha256 del test: {'OK' if sha else 'FALLA'}; parametros {p0}; GT igual en todas: {all(x[1] for x in det)}")

    # V5 mejor = mejor_reales en local; local = Hypatia
    det, ok5 = [], True
    for s in (0, 1):
        a = pd.read_csv(dir_eval_local(s, "mejor") / "predicciones.csv")
        b = pd.read_csv(dir_eval_local(s, "mejor_reales") / "predicciones.csv")
        igual = a.equals(b)
        ok5 &= igual
        det.append(f"s{s} local mejor = mejor_reales: {igual}")
        for ck in CKPTS:
            gl = pd.read_csv(dir_eval_local(s, ck) / "gt_eval.csv")
            gh = pd.read_csv(dir_eval_hypatia(s, ck) / "gt_eval.csv")
            e = gl.en_fov.to_numpy()
            conc = float((gl.detectado[e] == gh.detectado[e]).mean())
            yl, yh = (yaml.safe_load(open(d / "resumen.yaml"))["metricas"] for d in (dir_eval_local(s, ck), dir_eval_hypatia(s, ck)))
            dd = {m: abs(yl[m] - yh[m]) for m in ("recall", "precision", "jaccard", "rmse_z_nm", "rmse_lat_nm")}
            ok = (conc >= 0.99 and max(dd["recall"], dd["precision"], dd["jaccard"]) <= 0.003 and dd["rmse_z_nm"] <= 0.5
                  and dd["rmse_lat_nm"] <= 0.2)
            ok5 &= ok
            det.append(f"s{s} {ck} local - Hypatia: concordancia {conc:.5f}, |dJaccard| {dd['jaccard']:.1e}, |dRMSE z| {dd['rmse_z_nm']:.3f} nm")
    chequeo("V5 local: mejor.pt = mejor_reales.pt; local frente a Hypatia (tolerancias de A45)", ok5, "; ".join(det))

    # V6 pasada de reflejos: reales = evaluate.py; umbral bajo filtrado = umbral 0.4; mejor = mejor_reales
    det, ok6 = [], True
    for s in (0, 1):
        pe = pd.read_csv(dir_eval_local(s, "mejor_reales") / "predicciones.csv")
        re_ = pd.read_csv(CRUDOS / f"reales_P2_s{s}_mejor_reales_u{UMBRAL_REFL:g}.csv.gz")
        k = ["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]
        dmax = (np.abs(pe[k].to_numpy(float) - re_[k].to_numpy(float)).max() if len(pe) == len(re_) else np.inf)
        a = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_reales_u{UMBRAL_REFL:g}.csv.gz")
        b = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_reales_u{UMBRAL_REFL_BAJO:g}.csv.gz")
        b = b[b.conf >= UMBRAL_REFL].reset_index(drop=True)
        da = np.abs(a.to_numpy(float) - b.to_numpy(float)).max() if len(a) == len(b) else np.inf
        c = pd.read_csv(CRUDOS / f"reflejos_P2_s{s}_mejor_u{UMBRAL_REFL:g}.csv.gz")
        ok6 &= dmax <= 1e-3 and da == 0 and a.equals(c)
        det.append(f"s{s}: reales {len(re_)} / {len(pe)}, max |d| {dmax:.1e}; reflejos u 0.4 = (u 0.1, conf >= 0.4): "
                   f"{len(a)} / {len(b)}, max |d| {da:.1e}; mejor = mejor_reales: {a.equals(c)}")
    chequeo("V6 pasada de la cabeza: reales = predicciones.csv local; umbral equivalente; mejor = mejor_reales", ok6, "; ".join(det))

    # V7 el detector clasico evaluado aqui reproduce la tabla del detector de D (0-999)
    cs = fe.sim.cargar_config(TEST / "config_simulador.json")
    px = cs.pixel_nm
    fe.TESTS = {"con": TEST, "sin": TEST_SIN}
    geo = fe.geometria("con")
    gt, R = cargar_gt_reflejos(px, geo)
    det, ok7 = [], True
    for s in (0, 1):
        D = detectores(s, R, gt, geo, px, CALIB)
        r, d = evaluar_reflejos(D["clasico"], R, gt, geo, px, CALIB)
        ref = pd.read_csv(DETECTOR_D[s])
        ref = ref[(ref.r == R_DET) & np.isclose(ref.k, K_DET)].iloc[0]
        tp, fp = int(r.det.sum()), int((~d.tp).sum())
        ok7 &= (tp, fp) == (int(ref.tp), int(ref.fp))
        det.append(f"s{s}: TP {tp} / {int(ref.tp)}, FP {fp} / {int(ref.fp)}")
        uno = (d[d.tp].groupby("video_id").size().sum() == r.det.sum())
        ok7 &= bool(uno) and bool((r.lat2[r.det] <= R_XY_NM**2 + 1e-6).all())
    chequeo("V7 clasico (r = 2, k = 4.5, exclusion de A45) = fusion_espejo_detector.csv en 0-999; pares 1:1 dentro de 150 nm",
            ok7, "; ".join(det))

    # V8 visibilidad de P2 = Paso 0
    ruta = CRUDOS / "visibilidad_p2_test.csv.gz"
    if ruta.exists():
        vp = pd.read_csv(ruta)
        v0 = pd.read_csv(VISIB_P0)
        m = vp.merge(v0[CLAVES + ["snr_reflejo", "visible"]], on=CLAVES, suffixes=("_p2", "_p0"), validate="1:1")
        e = m.reflejo_en_fov.astype(bool)
        dif = m[e & (m.reflejo_visible.astype(bool) != m.visible.astype(bool))]
        dsnr = float(np.nanmax(np.abs(m.snr_reflejo_p2[e] - m.snr_reflejo_p0[e])))
        snr50 = float(pd.read_csv(AQUI / "pinn_paso0" / "p0_visibilidad.csv").snr50.iloc[0])
        solo_redondeo = bool(((dif.snr_reflejo_p2 >= 3.46) & (dif.snr_reflejo_p2 < snr50)).all())
        chequeo("V8 objetivo de P2 (reflejo_visible regenerado) = visibilidad del Paso 0, salvo el redondeo de SNR50",
                dsnr < 1e-9 and solo_redondeo and len(dif) <= 10,
                f"{int(e.sum())} reflejos en el FOV; visibles P2 {int(m.reflejo_visible[e].sum())}, Paso 0 {int(m.visible[e].sum())}; "
                f"max |d snr| {dsnr:.1e}; {len(dif)} distintos, todos con 3.46 <= snr < SNR50 = {snr50:.5f}: {solo_redondeo}")
    else:
        chequeo("V8 objetivo de P2 = visibilidad del Paso 0", False, "falta correr la parte visibilidad")

    # V9 entradas protegidas sin cambios
    if MANIFIESTO.exists():
        m0 = json.loads(MANIFIESTO.read_text())
        cambiados = [k for k, v in m0.items() if sha256(RAIZ / k) != v]
        chequeo("V9 entradas de solo lectura sin cambios (sha256)", not cambiados, f"{len(m0)} archivos; cambiados: {cambiados or 'ninguno'}")
    else:
        chequeo("V9 entradas de solo lectura sin cambios", False, "falta el manifiesto")

    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_csv(SALIDA / "p2c_verificacion.csv", index=False)
    fallas = [r["chequeo"] for r in res if not r["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


def fe_dif(a, b, p=""):
    """Diferencias entre dos configs anidadas, como claves "seccion.campo"."""
    out = {}
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, dict) and isinstance(y, dict) and k not in ("terminos", "terminos_reflejos"):
            out.update(fe_dif(x, y, f"{p}{k}."))
        elif x != y:
            out[f"{p}{k}"] = (x, y)
    return out


if __name__ == "__main__":
    partes = sys.argv[1:] or ["analisis"]
    for parte in partes:
        {"manifiesto": manifiesto, "evaluar": evaluar, "reflejos": reflejos, "visibilidad": visibilidad,
         "analisis": analisis, "verificar": verificar}[parte]()
