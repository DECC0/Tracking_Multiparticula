"""
Referencia A45: la CNN existente (celula.yaml) entrenada con beta = 45 grados
fijo, con reflejo (A45, configs/celula_b45fijo.yaml) y sin luz de reflejo
(A45_sin, configs/celula_b45fijo_sin_reflejo.yaml), para medir si aprende a
usar el reflejo. Ver resultados/resultados_a45_espejo.md.

Tests (semilla 4, independientes de train = 1, val = 2 y del test anterior = 3):
    localizacion/datos/test_celula45fijo_b45_cerca          con reflejo
    localizacion/datos/test_celula45fijo_sinrefl_b45_cerca  las mismas escenas, ratio_reflejo = 0
    (nombres test_<PREFIJO>_b45_cerca de hypatia/espejo.sbatch con PREFIJO = celula45fijo y
    celula45fijo_sinrefl: el job encuentra el test ya generado y no lo regenera)

Partes:
    verificar_tests   antes de entrenar: configs (solo difieren en lo previsto), banco de PSF
                      identico al de la referencia A (rango, planos, K y el stack bit a bit),
                      beta = 45 en todas las muestras, escenas equivalentes salvo la luz del
                      reflejo (GT, muestras.csv, imagen sin ruido por linealidad en
                      ratio_reflejo) y lo mismo en muestras de entrenamiento; sale con error si
                      algo falla
    verificar_lanzamiento  antes de lanzar en Hypatia: las configs efectivas de las cuatro
                      corridas (las que arma hypatia/espejo.sbatch: anillos cerca, epocas,
                      workers, nombre y semilla) difieren solo en lo previsto, nombres de corrida
                      unicos, el job encuentra los tests de semilla 4 (no regenera con la 3) y
                      manifiesto sha256 de los tests (a45_espejo/a45_tests_sha256.txt, para
                      comprobarlos en Hypatia con sha256sum -c)
    verificar_evaluacion  despues de entrenar, antes de evaluar: GT de los dos tests identico
                      (claves video_id, frame, particle_id unicas), checkpoints (mejor.pt = minimo
                      de val, config = config.yaml, diferencias solo las previstas), protocolo
                      del evaluador identico para las cinco redes y evaluaciones de Hypatia
                      hechas sobre estos tests; manifiesto sha256 de los mejor.pt
    evaluar           las 10 celdas red x test (A45 s0/s1, A45_sin s0/s1, A) con evaluate.py sin
                      cambios -> <corrida>/evaluacion_local_<test>/ (las de Hypatia no se tocan)
    consistencia      auditoria del emparejamiento de las 10 celdas y diagonales locales frente
                      a Hypatia; sale con error si algo no cuadra
    analisis          efectos factoriales con IC 95 % por bootstrap pareado de imagenes, por
                      semilla, global y sobre emisores comunes; desgloses; criterios del
                      documento; CSV y figuras en a45_espejo/, crudos por emisor en
                      localizacion/datos/a45_espejo/

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/a45_espejo.py verificar_tests [--n-imagenes 40]   # ~3 min (construye dos bancos)
    $PY figuras/a45_espejo.py verificar_lanzamiento               # ~5 s
    $PY figuras/a45_espejo.py verificar_evaluacion evaluar consistencia analisis   # ~10 min GPU + ~2 min
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "localizacion"))
from config import cargar_config, a_dict  # noqa: E402
from data.simulacion import (sim, config_simulador, config_muestra, generar_muestra, banco_compatible,  # noqa: E402
                             CAMPOS_PSF, DESFASE_REINTENTO)

CONFIGS = {"con": RAIZ / "localizacion" / "configs" / "celula_b45fijo.yaml",
           "sin": RAIZ / "localizacion" / "configs" / "celula_b45fijo_sin_reflejo.yaml"}
CELULA = RAIZ / "localizacion" / "configs" / "celula.yaml"
CORRIDA_A = RAIZ / "localizacion" / "corridas" / "hypatia_celula_b45_cerca_20261110-234627"
TEST_A = RAIZ / "localizacion" / "datos" / "test_celula_b45_cerca"
TESTS = {"con": RAIZ / "localizacion" / "datos" / "test_celula45fijo_b45_cerca",
         "sin": RAIZ / "localizacion" / "datos" / "test_celula45fijo_sinrefl_b45_cerca"}
SEMILLA_TEST = 4
CERCA = ["datos.simulador.anillos_hacia_objetivo=true"]      # lo que fija hypatia/espejo.sbatch para cerca
SALIDA = AQUI / "a45_espejo"


def aplanar(d, pref=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(aplanar(v, f"{pref}{k}."))
        else:
            out[f"{pref}{k}"] = tuple(v) if isinstance(v, list) else v
    return out


def diferencias(a, b):
    a, b = aplanar(a), aplanar(b)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def verificar_tests(n_imagenes):
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    t0 = time.time()
    # ---- 1. configs ----
    cfg = {k: cargar_config(v, CERCA) for k, v in CONFIGS.items()}
    base = cargar_config(CELULA, CERCA)
    corrida_a = cargar_config(CORRIDA_A / "config.yaml")
    d_base = diferencias(a_dict(base), a_dict(cfg["con"]))
    esperado = {"datos.espejo_angulo_eje_rango_deg", "datos.simulador.z_banco_nm", "entrenamiento.nombre"}
    chequeo("C1 celula.yaml -> celula_b45fijo.yaml", set(d_base) == esperado,
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d_base.items()))
    d_sin = diferencias(a_dict(cfg["con"]), a_dict(cfg["sin"]))
    chequeo("C2 celula_b45fijo -> celula_b45fijo_sin_reflejo", set(d_sin) == {"datos.ratio_reflejo_rango", "entrenamiento.nombre"},
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d_sin.items()))
    # la corrida A ademas tiene lo que fija el job (epocas, workers, nombre)
    d_a = diferencias(a_dict(corrida_a), a_dict(cfg["con"]))
    previstas = esperado | {"entrenamiento.workers", "entrenamiento.epocas"}
    chequeo("C3 config de la corrida A -> celula_b45fijo (+ anillos cerca)", set(d_a) <= previstas,
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d_a.items()))

    # ---- 2. banco de PSF ----
    cs_a = config_simulador(corrida_a.datos, 3)
    cs = {k: config_simulador(c.datos, SEMILLA_TEST) for k, c in cfg.items()}
    for k in ("con", "sin"):
        dif = [c for c in CAMPOS_PSF + ("z_banco_nm",) if getattr(cs_a, c) != getattr(cs[k], c)]
        za, zn = sim.rejilla_z(cs_a), sim.rejilla_z(cs[k])
        chequeo(f"B1 campos de PSF y rejilla z ({k})", not dif and np.array_equal(za, zn),
                f"campos distintos {dif or 'ninguno'}; z_banco {cs[k].z_banco_nm}; {len(zn)} planos de "
                f"{zn[0]:.1f} a {zn[-1]:.1f} nm, paso {np.diff(zn).max():.1f} nm (A: {len(za)} planos)")
    ks = {}
    for nombre, carpeta in (("A", TEST_A), ("con", TESTS["con"]), ("sin", TESTS["sin"])):
        ks[nombre] = json.loads((carpeta / "config_simulador.json").read_text()).get("K_psf_usado")
    chequeo("B2 K_psf usado", len(set(ks.values())) == 1, f"{ks}")
    print("  construyendo los bancos de A y de A45...", flush=True)
    banco_a = sim.BancoPSF(cs_a)
    banco = sim.BancoPSF(cs["con"])
    chequeo("B3 stack del banco bit a bit", banco_a.K == banco.K and np.array_equal(banco_a.z_grid, banco.z_grid)
            and np.array_equal(banco_a.stack, banco.stack),
            f"K {banco_a.K} / {banco.K}, stack {banco.stack.shape}, max |diferencia| "
            f"{np.abs(banco_a.stack - banco.stack).max() if banco_a.stack.shape == banco.stack.shape else 'formas distintas'}")
    chequeo("B4 el banco sirve a las dos configs", banco_compatible(banco, cs["con"]) and banco_compatible(banco, cs["sin"]), "")

    # ---- 3. tests: beta, GT y muestras ----
    gt = {k: pd.read_csv(TESTS[k] / "ground_truth.csv") for k in TESTS}
    mu = {k: pd.read_csv(TESTS[k] / "muestras.csv") for k in TESTS}
    for k in TESTS:
        b = mu[k].espejo_angulo_eje_deg.to_numpy()
        chequeo(f"T1 beta = 45 en todas las muestras ({k})", np.all(b == 45.0), f"min {b.min()}, max {b.max()}, n {len(b)}")
    import yaml
    for k in TESTS:
        meta = yaml.safe_load((TESTS[k] / "datos.yaml").read_text())
        chequeo(f"T2 semilla y n ({k})", meta["seed"] == SEMILLA_TEST and meta["n"] == 2000, f"seed {meta['seed']}, n {meta['n']}")
    g1, g0 = gt["con"], gt["sin"]
    mismas_cols = list(g1.columns) == list(g0.columns) and len(g1) == len(g0)
    otras = [c for c in g1.columns if c != "photons_reflejo"]
    dif_cols = [c for c in otras if not g1[c].equals(g0[c])]
    chequeo("T3 GT identico salvo photons_reflejo", mismas_cols and not dif_cols,
            f"{len(g1)} filas; columnas distintas: {dif_cols or 'ninguna'}")
    r = g1.video_id.map(mu["con"].set_index("video_id").ratio_reflejo)
    chequeo("T4 photons_reflejo: con = ratio x photons, sin = 0",
            np.allclose(g1.photons_reflejo, r * g1.photons, rtol=1e-12, atol=0) and (g0.photons_reflejo == 0).all(),
            f"ratio en [{r.min():.3f}, {r.max():.3f}]")
    m1, m0 = mu["con"], mu["sin"]
    dif_m = [c for c in m1.columns if c != "ratio_reflejo" and not m1[c].equals(m0[c])]
    chequeo("T5 muestras.csv identico salvo ratio_reflejo", list(m1.columns) == list(m0.columns) and not dif_m
            and (m0.ratio_reflejo == 0).all(), f"columnas distintas: {dif_m or 'ninguna'}; reintentos con/sin "
            f"{int(m1.reintentos.sum())}/{int(m0.reintentos.sum())}")

    # ---- 4. imagenes: regeneradas, sin ruido y lineales en ratio_reflejo ----
    img = {k: np.load(TESTS[k] / "imagenes.npy", mmap_mode="r") for k in TESTS}
    ids = np.linspace(0, 1999, n_imagenes).astype(int)
    filas = []
    ok_rep = ok_fondo = ok_sub = ok_lin = ok_pos = True
    for idx in ids:
        ex, vid = {}, {}
        for k in TESTS:
            cm = config_muestra(cfg[k].datos, cs[k], int(idx), 0)
            vid[k], _, ex[k] = sim.generar_video(cm, banco, int(idx), extra=True)
            ok_rep &= np.array_equal(vid[k][0], img[k][idx, 0])
        cm1 = replace(config_muestra(cfg["con"].datos, cs["con"], int(idx), 0), ratio_reflejo=1.0)
        _, _, ex1 = sim.generar_video(cm1, banco, int(idx), extra=True)
        ok_fondo &= np.array_equal(ex["con"]["fondo"], ex["sin"]["fondo"])
        ok_sub &= np.array_equal(ex["con"]["sub"], ex["sin"]["sub"]) and np.array_equal(ex["con"]["sub_reflejo"], ex["sin"]["sub_reflejo"])
        R1 = ex1["limpio"][0] - ex["sin"]["limpio"][0]              # luz del reflejo con ratio 1
        dif = ex["con"]["limpio"][0] - ex["sin"]["limpio"][0]
        ratio = float(m1.ratio_reflejo.iloc[idx])
        err = np.abs(dif - ratio * R1).max() / max(np.abs(dif).max(), 1e-12)
        ok_lin &= err < 1e-9
        ok_pos &= R1.min() > -1e-9
        filas.append(dict(video_id=int(idx), ratio=ratio, fotones_reflejo_imagen=float(dif.sum()),
                          error_linealidad_rel=float(err), min_R1=float(R1.min()),
                          pixeles_ruido_distintos=float(np.mean(vid["con"][0] != vid["sin"][0]))))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "a45_verificacion_imagenes.csv", index=False)
    chequeo("I1 imagenes del test = regeneradas (bit a bit)", ok_rep, f"{len(ids)} imagenes por test")
    chequeo("I2 fondo y subposiciones (real y reflejo) identicos", ok_fondo and ok_sub, "")
    chequeo("I3 imagen sin ruido: con - sin = ratio x (luz del reflejo con ratio 1)", ok_lin and ok_pos,
            f"error relativo max {t.error_linealidad_rel.max():.1e}; min de la luz del reflejo {t.min_R1.min():.1e}; "
            f"fotones del reflejo en la imagen: mediana {t.fotones_reflejo_imagen.median():.0f}")
    chequeo("I4 ruido: realizacion distinta (informativo)", True,
            f"pixeles con distinto valor ADU: mediana {t.pixeles_ruido_distintos.median():.2f}")

    # ---- 5. muestras de entrenamiento y validacion emparejadas ----
    for split, semilla in (("train", cfg["con"].datos.seed_train), ("val", cfg["con"].datos.seed_val)):
        cst = {k: config_simulador(c.datos, semilla) for k, c in cfg.items()}
        dif_tr = 0
        for idx in range(0, 200, 10):
            gts = {k: generar_muestra(cfg[k].datos, cst[k], banco, idx)[1] for k in cfg}
            a, b = gts["con"].drop(columns="photons_reflejo"), gts["sin"].drop(columns="photons_reflejo")
            dif_tr += int(not a.equals(b))
        chequeo(f"E1 {split}: escenas con/sin reflejo identicas (20 muestras)", dif_tr == 0, f"distintas: {dif_tr}")

    pd.DataFrame(res).to_csv(SALIDA / "a45_verificacion.csv", index=False)
    fallas = [r_["chequeo"] for r_ in res if not r_["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan ({time.time() - t0:.0f} s)"
          + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


# corridas aprobadas: (condicion, PREFIJO de lanzar_espejo.sh, SEMILLA)
CORRIDAS = [("con", "celula45fijo", 0), ("con", "celula45fijo", 1),
            ("sin", "celula45fijo_sinrefl", 0), ("sin", "celula45fijo_sinrefl", 1)]
EPOCAS, WORKERS, ANILLOS = 100, 8, "cerca"


def overrides_job(nombre, semilla):
    """Los --set que agrega hypatia/espejo.sbatch (con EXTRA_SET vacio)."""
    return CERCA + [f"entrenamiento.epocas={EPOCAS}", f"entrenamiento.workers={WORKERS}",
                    f"entrenamiento.nombre={nombre}", f"entrenamiento.semilla={semilla}"]


def verificar_lanzamiento():
    import hashlib
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    sbatch = (RAIZ / "hypatia" / "espejo.sbatch").read_text()
    lanzar = (RAIZ / "hypatia" / "lanzar_espejo.sh").read_text()
    patrones = ["NOMBRE=hypatia_${PREFIJO}_b45_${ANILLOS}", "TEST=$DATOS/test_${PREFIJO}_b45_${ANILLOS}",
                "NOMBRE=${NOMBRE}_s$SEMILLA", "SET_SEMILLA=entrenamiento.semilla=$SEMILLA",
                'if [ ! -f "$TEST/imagenes.npy" ]', "entrenamiento.workers=$WORKERS",
                "entrenamiento.epocas=$EPOCAS", "datos.simulador.anillos_hacia_objetivo=$BANDERA"]
    faltan = [x for x in patrones if x not in sbatch]
    chequeo("L0 espejo.sbatch arma nombre, test y overrides como se supone aqui", not faltan,
            f"faltan {faltan}" if faltan else "patrones presentes; DATOS por defecto "
            + ("localizacion/datos" if "DATOS=${DATOS:-localizacion/datos}" in lanzar else "DISTINTO"))

    # ---- configs efectivas ----
    nombres = {(c, s): f"hypatia_{pref}_b45_{ANILLOS}_s{s}" for c, pref, s in CORRIDAS}
    ef = {(c, s): a_dict(cargar_config(CONFIGS[c], overrides_job(nombres[(c, s)], s))) for c, _, s in CORRIDAS}
    for c in ("con", "sin"):
        d = diferencias(ef[(c, 0)], ef[(c, 1)])
        chequeo(f"L1 {c}: semilla 0 -> 1", set(d) == {"entrenamiento.semilla", "entrenamiento.nombre"},
                "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    for s in (0, 1):
        d = diferencias(ef[("con", s)], ef[("sin", s)])
        chequeo(f"L2 semilla {s}: A45 -> A45_sin", set(d) == {"datos.ratio_reflejo_rango", "entrenamiento.nombre"},
                "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    d = diferencias(a_dict(cargar_config(CORRIDA_A / "config.yaml")), ef[("con", 0)])
    esperado = {"datos.espejo_angulo_eje_rango_deg", "datos.simulador.z_banco_nm", "entrenamiento.nombre"}
    chequeo("L3 corrida A -> A45 s0 (efectiva)", set(d) == esperado,
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    sem = {k: (v["entrenamiento"]["semilla"], v["datos"]["seed_train"], v["datos"]["seed_val"]) for k, v in ef.items()}
    chequeo("L4 semillas (entrenamiento, seed_train, seed_val)",
            all(v == (k[1], 1, 2) for k, v in sem.items()),
            "; ".join(f"{c} s{s}: {v}" for (c, s), v in sem.items()))

    # ---- nombres y carpetas ----
    ns = list(nombres.values())
    choque = [(a, b) for a in ns for b in ns if a != b and b.startswith(a + "_")]
    previas = sorted(p.name for n in ns for p in (RAIZ / "localizacion" / "corridas").glob(n + "_*"))
    chequeo("L5 nombres de corrida unicos (el glob ${NOMBRE}_* del job no cruza corridas)",
            len(set(ns)) == 4 and not choque and not previas,
            f"{ns}; cruces {choque or 'ninguno'}; corridas locales previas con esos nombres {previas or 'ninguna'}")

    # ---- tests ----
    lineas = []
    for c, pref, _ in CORRIDAS[::2]:
        t = RAIZ / "localizacion" / "datos" / f"test_{pref}_b45_{ANILLOS}"
        dy = (t / "datos.yaml").read_text()
        ok = t == TESTS[c] and (t / "imagenes.npy").is_file() and "seed: 4" in dy and "n: 2000" in dy
        chequeo(f"L6 test del job para {pref}", ok, f"{t.relative_to(RAIZ)}: imagenes.npy "
                f"{'existe' if (t / 'imagenes.npy').is_file() else 'NO existe'}, datos.yaml seed 4 y n 2000: "
                f"{'si' if ok else 'no'}")
        for f in sorted(t.iterdir()):
            lineas.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(RAIZ)}")
    (SALIDA / "a45_tests_sha256.txt").write_text("\n".join(lineas) + "\n")
    print(f"  manifiesto: {(SALIDA / 'a45_tests_sha256.txt').relative_to(RAIZ)} ({len(lineas)} archivos)")

    pd.DataFrame(res).to_csv(SALIDA / "a45_verificacion_lanzamiento.csv", index=False)
    fallas = [r_["chequeo"] for r_ in res if not r_["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


# ============================================================================
# Evaluacion factorial (despues de entrenar)
# ============================================================================

DIR_CORRIDAS = RAIZ / "localizacion" / "corridas"
# red -> {semilla: carpeta de la corrida}; A es la referencia de beta variable (contexto, no endpoint)
REDES = {"A45": {0: DIR_CORRIDAS / "hypatia_celula45fijo_b45_cerca_s0_20261118-075106",
                 1: DIR_CORRIDAS / "hypatia_celula45fijo_b45_cerca_s1_20261118-075106"},
         "A45_sin": {0: DIR_CORRIDAS / "hypatia_celula45fijo_sinrefl_b45_cerca_s0_20261118-170454",
                     1: DIR_CORRIDAS / "hypatia_celula45fijo_sinrefl_b45_cerca_s1_20261118-170511"},
         "A": {0: CORRIDA_A}}
DIAGONAL = {"A45": "con", "A45_sin": "sin"}          # el test que cada red ya evaluo en Hypatia
CLAVE_EMISOR = ["video_id", "frame", "particle_id"]
R_XY_NM, R_Z_NM, AMP = 150.0, 300.0, "fp16"          # los valores por defecto de evaluate.py (los de Hypatia)
LD_PRELOAD = Path.home() / "miniforge3" / "envs" / "tesis" / "lib" / "libstdc++.so.6"


def celdas():
    """[(red, semilla, img)] de las 10 celdas modelo x test."""
    return [(r, s, i) for r, ss in REDES.items() for s in ss for i in ("con", "sin")]


def dir_eval(red, semilla, img, local=True):
    """Carpeta de la evaluacion local (nueva) o la de Hypatia (original, solo diagonales)."""
    return REDES[red][semilla] / f"evaluacion_{'local_' if local else ''}{TESTS[img].name}"


def sha256(ruta):
    import hashlib
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def manifiesto_checkpoints():
    return {f"{r} s{s}": sha256(REDES[r][s] / "mejor.pt") for r in REDES for s in REDES[r]}


ENTRENAMIENTO_SOLO = {"checkpoint_cada": 0, "metricas_val": False}   # opciones de train.py posteriores a A (None en A)


def solo_entrenamiento(c):
    """Config del checkpoint con las opciones de entrenamiento que no existian cuando se
    entreno A (None) en su valor por defecto (0 y False: apagadas, no tocan la red)."""
    c = json.loads(json.dumps(c))
    for k, v in ENTRENAMIENTO_SOLO.items():
        if c["entrenamiento"].get(k) is None:
            c["entrenamiento"][k] = v
    return c


def leer_gt(img):
    """ground_truth.csv del test leido como lo lee evaluate.py (parser de floats por defecto de
    pandas, que puede diferir en 1 ulp del texto). gt_eval.csv guarda esos valores, asi que se
    lee con float_precision="round_trip" (leer_gt_eval) y la comparacion es bit a bit."""
    return pd.read_csv(TESTS[img] / "ground_truth.csv")


def leer_gt_eval(carpeta):
    return pd.read_csv(Path(carpeta) / "gt_eval.csv", float_precision="round_trip")


def gt_eval_igual_al_test(ge, img):
    """gt_eval.csv de evaluate.py = GT del test fila a fila por (video_id, frame, particle_id):
    mismas claves y todas las columnas del GT iguales, salvo en_fov, que evaluate.py
    reemplaza por en_fov & en_rango_z (evaluable)."""
    gt = leer_gt(img)
    m = ge.merge(gt, on=CLAVE_EMISOR, suffixes=("", "_t"), how="outer", indicator=True, validate="1:1")
    if not (m._merge == "both").all() or len(ge) != len(gt):
        return False
    ok = all(np.array_equal(m[c].to_numpy(), m[c + "_t"].to_numpy()) for c in gt.columns
             if c not in CLAVE_EMISOR and c != "en_fov")
    return ok and np.array_equal(m.en_fov.to_numpy(bool), (m.en_fov_t & m.en_rango_z_t).to_numpy(bool))


def verificar_evaluacion():
    """Antes de evaluar: GT emparejado entre los dos tests, checkpoints (rutas, convencion,
    config = config.yaml de la corrida, diferencias solo las previstas, epoca = mejor val)
    y protocolo del evaluador identico para las cinco redes (PSF y camara del test,
    rejilla de voxeles, post-procesado, normalizacion, canal de distancia)."""
    import torch
    import yaml
    from utils import cargar_checkpoint, rejilla_de
    from config import desde_dict
    from infer import leer_entradas, camara_de
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    # ---- tests ----
    gt = {k: leer_gt(k) for k in TESTS}
    g1, g0 = gt["con"], gt["sin"]
    unicas = all(not g.duplicated(CLAVE_EMISOR).any() for g in gt.values())
    dif = [c for c in g1.columns if c != "photons_reflejo" and not g1[c].equals(g0[c])]
    chequeo("V1 GT con/sin: mismas filas y claves (video_id, frame, particle_id) unicas; identico salvo photons_reflejo",
            unicas and list(g1.columns) == list(g0.columns) and len(g1) == len(g0) and not dif,
            f"{len(g1)} filas, {g1.video_id.nunique()} imagenes, frames {sorted(g1.frame.unique())}; "
            f"columnas distintas {dif or 'ninguna'}; evaluables {int((g1.en_fov & g1.en_rango_z).sum())}")
    mu = {k: pd.read_csv(TESTS[k] / "muestras.csv") for k in TESTS}
    dif_m = [c for c in mu["con"].columns if c != "ratio_reflejo" and not mu["con"][c].equals(mu["sin"][c])]
    chequeo("V2 muestras.csv con/sin identico salvo ratio_reflejo (incluye la geometria del canal de distancia)",
            not dif_m, f"columnas distintas {dif_m or 'ninguna'}")
    cfg_t = {k: json.loads((TESTS[k] / "config_simulador.json").read_text()) for k in TESTS}
    d_t = diferencias(cfg_t["con"], cfg_t["sin"])
    chequeo("V3 config_simulador.json de los tests identicos (PSF, camara, pixel, K_psf)", not d_t,
            f"diferencias {d_t or 'ninguna'}")
    imgs = {k: np.load(TESTS[k] / "imagenes.npy", mmap_mode="r") for k in TESTS}
    chequeo("V4 imagenes.npy: misma forma y tipo", imgs["con"].shape == imgs["sin"].shape
            and imgs["con"].dtype == imgs["sin"].dtype, f"{imgs['con'].shape} {imgs['con'].dtype}")

    # ---- checkpoints ----
    cfgs, epocas = {}, {}
    for r in REDES:
        for s, carpeta in REDES[r].items():
            ruta = carpeta / "mejor.pt"
            ck = cargar_checkpoint(ruta)                              # rechaza la convencion anterior de z
            cfgs[(r, s)] = solo_entrenamiento(ck["config"])
            d_yaml = diferencias(cfgs[(r, s)], a_dict(cargar_config(carpeta / "config.yaml")))
            log = pd.read_csv(carpeta / "log.csv")
            mejor = int(log.epoca[log.val_total.idxmin()])
            epocas[(r, s)] = (int(ck["epoca"]), mejor, len(log), float(ck["mejor_val"]))
            nombre_ok = ck["config"]["entrenamiento"]["nombre"] in carpeta.name
            chequeo(f"K1 {r} s{s}: {ruta.relative_to(RAIZ)}",
                    ruta.is_file() and not d_yaml and int(ck["epoca"]) == mejor and len(log) == 100 and nombre_ok
                    and ck["config"]["entrenamiento"]["semilla"] == s,
                    f"convencion {ck['convencion_z']}; config del checkpoint = config.yaml: {'si' if not d_yaml else d_yaml}; "
                    f"epoca del checkpoint {ck['epoca']}, minimo de val_total en el log {mejor} "
                    f"({ck['mejor_val']:.5f}), {len(log)} epocas; nombre {ck['config']['entrenamiento']['nombre']}")
            del ck
    for s in (0, 1):
        d = diferencias(cfgs[("A45", s)], cfgs[("A45_sin", s)])
        chequeo(f"K2 s{s}: A45 -> A45_sin solo ratio_reflejo_rango y nombre",
                set(d) == {"datos.ratio_reflejo_rango", "entrenamiento.nombre"}, "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    for r in ("A45", "A45_sin"):
        d = diferencias(cfgs[(r, 0)], cfgs[(r, 1)])
        chequeo(f"K3 {r}: s0 -> s1 solo semilla y nombre", set(d) == {"entrenamiento.semilla", "entrenamiento.nombre"},
                "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    d = diferencias(cfgs[("A", 0)], cfgs[("A45", 0)])
    chequeo("K4 A -> A45 s0 solo beta, z_banco_nm y nombre",
            set(d) == {"datos.espejo_angulo_eje_rango_deg", "datos.simulador.z_banco_nm", "entrenamiento.nombre"},
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))

    # ---- protocolo del evaluador ----
    entradas = {k: leer_entradas([str(TESTS[k])])[0] for k in TESTS}
    firmas = {}
    for (r, s), c in cfgs.items():
        cfg = desde_dict(c)
        rej = rejilla_de(cfg)
        avisos = []
        cams = {k: camara_de(entradas[k], cfg, avisar=avisos.append) for k in TESTS}
        cam = {k: (v.pixel_nm, v.gain, v.offset, v.NA, v.lambda_nm, v.mascara, tuple(v.z_rango_nm),
                   v.anillos_hacia_objetivo, v.H, v.W) for k, v in cams.items()}
        firmas[(r, s)] = dict(
            camara_con=cam["con"], camara_sin=cam["sin"], avisos=tuple(avisos),
            rejilla=(rej.s, rej.Nz, rej.dz, rej.m, rej.z_min, rej.z_max, rej.sigma_xy, rej.sigma_z, rej.escala,
                     float(rej.z_planos[0]), float(rej.z_planos[-1])),
            postproc=tuple(sorted(a_dict(cfg.postproc).items())),
            entrada=(cfg.datos.normalizacion, cfg.datos.canales, cfg.datos.canal_distancia_espejo,
                     cfg.datos.escala_distancia_px, cfg.datos.escala_entrada),
            psf=tuple((k, str(getattr(config_simulador(cfg.datos, SEMILLA_TEST), k))) for k in CAMPOS_PSF))
    ref = firmas[("A45", 0)]
    for campo in ref:
        iguales = all(f[campo] == ref[campo] for f in firmas.values())
        extra = ""
        if campo in ("camara_con", "camara_sin"):
            iguales &= ref["camara_con"] == ref["camara_sin"]
        chequeo(f"P {campo}: identico en las cinco redes" + (" y en los dos tests" if campo.startswith("camara") else ""),
                iguales and (campo != "avisos" or ref["avisos"] == ()), f"{ref[campo]}{extra}")
    chequeo("P tolerancias del emparejamiento y amp (se pasan explicitas a evaluate.py)", True,
            f"r_xy {R_XY_NM} nm, r_z {R_Z_NM} nm, amp {AMP}: los valores por defecto, los de Hypatia")
    # las evaluaciones de Hypatia usaron estos mismos tests (semilla 4) y criterios
    for r, img in DIAGONAL.items():
        for s in (0, 1):
            d = dir_eval(r, s, img, local=False)
            rs = yaml.safe_load((d / "resumen.yaml").read_text())
            ok_gt = gt_eval_igual_al_test(leer_gt_eval(d), img)
            ok = (ok_gt and rs["r_xy_nm"] == R_XY_NM and rs["r_z_nm"] == R_Z_NM and rs["amp"] == AMP
                  and rs["postproc"] == dict(ref["postproc"]) and rs["n_imagenes"] == 2000
                  and Path(rs["checkpoint"]).name == "mejor.pt" and REDES[r][s].name in rs["checkpoint"])
            chequeo(f"H {r} s{s} (Hypatia, test {img}): mismo GT, mejor.pt, tolerancias, amp y postproc", ok,
                    f"{d.relative_to(RAIZ)}; GT igual al local: {'si' if ok_gt else 'NO'}; checkpoint {rs['checkpoint']}")

    man = manifiesto_checkpoints()
    (SALIDA / "a45_checkpoints_sha256.txt").write_text(
        "".join(f"{h}  {(REDES[k.split()[0]][int(k[-1])] / 'mejor.pt').relative_to(RAIZ)}\n" for k, h in man.items()))
    pd.DataFrame(res).to_csv(SALIDA / "a45_verificacion_evaluacion.csv", index=False)
    pd.DataFrame([dict(red=r, semilla=s, epoca_checkpoint=e[0], epoca_mejor_val=e[1], epocas=e[2], mejor_val=e[3])
                  for (r, s), e in epocas.items()]).to_csv(SALIDA / "a45_checkpoints.csv", index=False)
    fallas = [r_["chequeo"] for r_ in res if not r_["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


def evaluar(rehacer=False):
    """Las 10 celdas red x test con localizacion/evaluate.py sin cambios (mejor.pt, fp16,
    150/300 nm, postproc del checkpoint), en <corrida>/evaluacion_local_<test>; las de
    Hypatia no se tocan."""
    import os
    import subprocess
    py = sys.executable
    antes = manifiesto_checkpoints()
    env = dict(os.environ, LD_PRELOAD=str(LD_PRELOAD))
    filas = []
    for r, s, img in celdas():
        salida = dir_eval(r, s, img)
        if (salida / "resumen.yaml").exists() and not rehacer:
            print(f"{r} s{s} {img}: ya existe {salida.relative_to(RAIZ)}, se salta", flush=True)
            continue
        cmd = [py, str(RAIZ / "localizacion" / "evaluate.py"), str((REDES[r][s] / "mejor.pt").relative_to(RAIZ)),
               str(TESTS[img].relative_to(RAIZ)), "--salida", str(salida.relative_to(RAIZ)),
               "--r-xy", str(R_XY_NM), "--r-z", str(R_Z_NM), "--amp", AMP, "--dispositivo", "cuda"]
        print(f"{r} s{s} {img}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        p = subprocess.run(cmd, cwd=RAIZ, env=env, capture_output=True, text=True)
        salida.mkdir(parents=True, exist_ok=True)
        (salida / "evaluate.log").write_text(p.stdout + p.stderr)
        if p.returncode:
            print(p.stdout[-3000:] + p.stderr[-3000:])
            sys.exit(f"evaluate.py fallo en {r} s{s} {img}")
        filas.append(dict(red=r, semilla=s, img=img, segundos=round(time.time() - t0, 1)))
        print(f"   {filas[-1]['segundos']} s", flush=True)
    despues = manifiesto_checkpoints()
    if antes != despues:
        sys.exit("los mejor.pt cambiaron durante la evaluacion")
    if filas:
        pd.DataFrame(filas).to_csv(SALIDA / "a45_tiempos_evaluacion.csv", index=False)
    print("mejor.pt sin cambios (sha256 antes = despues)")


# ---------------------------------------------------------------------------
# Consistencia con Hypatia y auditoria del emparejamiento
# ---------------------------------------------------------------------------

# diferencias admitidas entre la evaluacion local y la de Hypatia de la misma celda (otra GPU,
# fp16: precedente de A, 78.478 frente a 78.485 nm y Jaccard 2e-5). Si se superan, se detiene.
TOL_HYPATIA = {"recall": 0.003, "precision": 0.003, "jaccard": 0.003, "rmse_z_nm": 0.5, "rmse_lat_nm": 0.2,
               "sesgo_z_nm": 0.5}
MIN_CONCORDANCIA = 0.99                       # fraccion de emisores evaluables con el mismo detectado


def pixel_nm():
    return sim.cargar_config(TESTS["con"] / "config_simulador.json").pixel_nm


def leer_pred(carpeta):
    return pd.read_csv(Path(carpeta) / "predicciones.csv", float_precision="round_trip")


def auditar_emparejamiento(ge, pr, px, tol=1e-6):
    """Comprueba sobre los CSV de evaluate.py que cada emisor detectado corresponde a una
    prediccion real: la posicion GT + error reconstruye una prediccion emparejada (tp o
    fuera_fov) del mismo (video_id, frame), la correspondencia es uno a uno y cubre todas
    las emparejadas, esta dentro del cilindro y tp = evaluable del emisor."""
    pr = pr.reset_index().rename(columns={"index": "ip"})
    emp = pr[pr.tp | pr.fuera_fov]
    det = ge[ge.detectado].assign(xr=lambda d: (d.x_px * px + d.dx_nm) / px, yr=lambda d: (d.y_px * px + d.dy_nm) / px,
                                  zr=lambda d: d.z_nm + d.dz_nm)
    m = det.merge(emp, on=["video_id", "frame"], suffixes=("", "_p"))
    m["dist"] = np.maximum.reduce([np.abs(m.xr - m.x_px_p), np.abs(m.yr - m.y_px_p), np.abs(m.zr - m.z_nm_p) / px])
    mejor = m.loc[m.groupby(CLAVE_EMISOR).dist.idxmin()]
    lat = np.hypot(det.dx_nm, det.dy_nm)
    return dict(n_detectados=int(len(det)), n_pred_emparejadas=int(len(emp)),
                todos_reconstruyen=bool(len(mejor) == len(det) and (mejor.dist < tol).all()),
                dist_max_px=float(mejor.dist.max()) if len(mejor) else 0.0,
                uno_a_uno=bool(mejor.ip.is_unique and len(mejor) == len(emp)),
                en_cilindro=bool((lat <= R_XY_NM + 1e-9).all() and (det.dz_nm.abs() <= R_Z_NM + 1e-9).all()),
                tp_igual_evaluable=bool((mejor.tp.to_numpy() == mejor.en_fov.to_numpy()).all()),
                sin_conf_nan=bool(det.conf.notna().all()))


def consistencia():
    """(1) Auditoria de las 10 celdas locales: gt_eval = GT del test fila a fila y emparejamiento
    reconstruible; (2) diagonales locales frente a las de Hypatia: metricas globales y
    concordancia por emisor. Sale con error si algo no cuadra (no se sigue al analisis)."""
    import yaml
    px = pixel_nm()
    filas, fallas = [], []
    for r, s, img in celdas():
        d = dir_eval(r, s, img)
        rs = yaml.safe_load((d / "resumen.yaml").read_text())
        ge, pr = leer_gt_eval(d), leer_pred(d)
        a = auditar_emparejamiento(ge, pr, px)
        a.update(red=r, semilla=s, img=img, gt_igual_test=gt_eval_igual_al_test(ge, img),
                 protocolo=bool(rs["r_xy_nm"] == R_XY_NM and rs["r_z_nm"] == R_Z_NM and rs["amp"] == AMP
                                and rs["n_imagenes"] == 2000 and rs["postproc"]["umbral"] == 0.4
                                and Path(rs["checkpoint"]).name == "mejor.pt"))
        ok = all(a[k] for k in ("todos_reconstruyen", "uno_a_uno", "en_cilindro", "tp_igual_evaluable", "sin_conf_nan",
                                "gt_igual_test", "protocolo")) and a["n_detectados"] == a["n_pred_emparejadas"]
        a["pasa"] = ok
        filas.append(a)
        print(f"[{'PASA' if ok else 'FALLA'}] auditoria {r} s{s} {img}: {a}", flush=True)
        if not ok:
            fallas.append(f"auditoria {r} s{s} {img}")
    pd.DataFrame(filas).to_csv(SALIDA / "a45_auditoria_emparejamiento.csv", index=False)

    filas = []
    for r, img in DIAGONAL.items():
        for s in (0, 1):
            dl, dh = dir_eval(r, s, img), dir_eval(r, s, img, local=False)
            ml = yaml.safe_load((dl / "resumen.yaml").read_text())["metricas"]
            mh = yaml.safe_load((dh / "resumen.yaml").read_text())["metricas"]
            gl, gh = leer_gt_eval(dl), leer_gt_eval(dh)
            m = gl.merge(gh, on=CLAVE_EMISOR, suffixes=("_l", "_h"), validate="1:1")
            m = m[m.en_fov_l]
            ambos = m.detectado_l & m.detectado_h
            f = dict(red=r, semilla=s, img=img, n_eval=len(m),
                     concordancia_detectado=float((m.detectado_l == m.detectado_h).mean()),
                     solo_local=int((m.detectado_l & ~m.detectado_h).sum()),
                     solo_hypatia=int((~m.detectado_l & m.detectado_h).sum()),
                     dz_mediana_abs_nm=float((m.dz_nm_l - m.dz_nm_h)[ambos].abs().median()),
                     dz_max_abs_nm=float((m.dz_nm_l - m.dz_nm_h)[ambos].abs().max()))
            ok = f["concordancia_detectado"] >= MIN_CONCORDANCIA
            for k, t in TOL_HYPATIA.items():
                f[f"{k}_local"], f[f"{k}_hypatia"], f[f"d_{k}"] = ml[k], mh[k], ml[k] - mh[k]
                ok &= abs(ml[k] - mh[k]) <= t
            f["pasa"] = ok
            filas.append(f)
            print(f"[{'PASA' if ok else 'FALLA'}] Hypatia {r} s{s} {img}: " + ", ".join(
                f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in f.items()
                if k.startswith(("d_", "concordancia", "solo_", "dz_"))), flush=True)
            if not ok:
                fallas.append(f"Hypatia {r} s{s} {img}")
    pd.DataFrame(filas).to_csv(SALIDA / "a45_consistencia_hypatia.csv", index=False)
    man = dict(l.split("  ")[::-1] for l in (SALIDA / "a45_checkpoints_sha256.txt").read_text().splitlines())
    iguales = all(sha256(RAIZ / k) == v for k, v in man.items())
    print(f"[{'PASA' if iguales else 'FALLA'}] mejor.pt iguales al manifiesto previo a la evaluacion")
    if not iguales:
        fallas.append("sha256 de mejor.pt")
    print(f"\n{'todo consistente' if not fallas else 'FALLAN: ' + str(fallas)}")
    if fallas:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Analisis factorial
# ---------------------------------------------------------------------------

SEMILLA_BOOT = 20261119
FAMILIA = ("A45", "A45_sin")
EFECTOS = {  # nombre -> [(coef, red, img)]; M = metrica de la celda
    "I(A45)": [(1, "A45", "con"), (-1, "A45", "sin")],
    "I(A45_sin)": [(1, "A45_sin", "con"), (-1, "A45_sin", "sin")],
    "E(con)": [(1, "A45", "con"), (-1, "A45_sin", "con")],
    "E(sin)": [(1, "A45", "sin"), (-1, "A45_sin", "sin")],
    "interaccion": [(1, "A45", "con"), (-1, "A45", "sin"), (-1, "A45_sin", "con"), (1, "A45_sin", "sin")],
    "diagonal": [(1, "A45", "con"), (-1, "A45_sin", "sin")],
}
METRICAS_DET = ("recall", "precision", "jaccard", "fp", "fp_sobre_reflejo")
METRICAS_ERR = ("rmse_z_nm", "rmse_lat_nm", "sesgo_z_nm")
MARGEN_NM = 3.0
RANGOS = {  # variable -> (bordes, etiqueta, log)
    "ratio_reflejo": (np.linspace(0.45, 1.0, 5), "ratio_reflejo (test con reflejo)", False),
    "photons_reflejo": (np.geomspace(450, 30000, 7), "fotones del reflejo (test con reflejo)", True),
    "d_espejo_nm": (np.array([0, 500, 1000, 2000, 3000, 4500, np.inf]), "distancia al espejo [nm]", False),
    "z_nm": (np.linspace(-2500, 2500, 9), "z del emisor [nm]", False),
    "photons": (np.geomspace(1000, 30000, 7), "fotones del real", True),
    "vecino_px": (np.array([0, 4, 8, 15, 30, np.inf]), "vecino real mas cercano [px]", False),
    "reflejo_ajeno_px": (np.array([0, 4, 8, 15, 30, np.inf]), "reflejo ajeno mas cercano [px]", False),
}


class Bootstrap:
    """Pesos de remuestreo de imagenes (video_id), comunes a todas las celdas y semillas:
    la fila 0 es la estimacion puntual (pesos 1) y las demas, B replicas multinomiales."""

    def __init__(self, n_img, n_boot, semilla=SEMILLA_BOOT):
        rng = np.random.default_rng(semilla)
        self.n_img = n_img
        self.W = np.vstack([np.ones((1, n_img)), rng.multinomial(n_img, np.full(n_img, 1 / n_img), size=n_boot)])

    def suma(self, vid, valores=None):
        v = np.ones(len(vid)) if valores is None else np.asarray(valores, float)
        return self.W @ np.bincount(vid, weights=v, minlength=self.n_img)

    def por_imagen(self, conteo):
        return self.W @ np.asarray(conteo, float)


def resumir(v):
    """(estimacion, IC 95% lo, hi) de un vector [punto, replicas...]."""
    r = v[1:][np.isfinite(v[1:])]
    if not len(r) or not np.isfinite(v[0]):
        return float(v[0]), np.nan, np.nan
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def vecinos(E, px):
    """Distancia lateral [px] al emisor real mas cercano (cualquiera, de la misma imagen) y al
    reflejo ajeno (de otro emisor, en el FOV) mas cercano."""
    vec = np.full(len(E), np.inf)
    ref = np.full(len(E), np.inf)
    for _, idx in E.groupby("video_id").indices.items():
        x, y = E.x_px.to_numpy()[idx], E.y_px.to_numpy()[idx]
        xr, yr = E.x_reflejo_px.to_numpy()[idx], E.y_reflejo_px.to_numpy()[idx]
        en = E.reflejo_en_fov.to_numpy(bool)[idx]
        d = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
        np.fill_diagonal(d, np.inf)
        dr = np.hypot(x[:, None] - xr[None], y[:, None] - yr[None])
        np.fill_diagonal(dr, np.inf)
        dr[:, ~en] = np.inf
        vec[idx] = d.min(1)
        ref[idx] = dr.min(1)
    return vec, ref


def cargar_factorial(px):
    """E: una fila por emisor del GT (claves estables video_id, frame, particle_id) con las
    variables de los desgloses; C[(red, s, img)]: detectado y errores alineados a E por merge
    sobre las claves (no por indice de fila), FP por imagen."""
    gt_con = leer_gt("con")
    E = gt_con.sort_values(CLAVE_EMISOR).reset_index(drop=True)
    E["evaluable"] = (E.en_fov & E.en_rango_z).to_numpy(bool)
    E["ratio_reflejo"] = E.photons_reflejo / E.photons
    E["vecino_px"], E["reflejo_ajeno_px"] = vecinos(E, px)
    assert (E.frame == 0).all() and E.video_id.between(0, 1999).all()
    n_img = 2000
    C, d_espejo = {}, None
    for r, s, img in celdas():
        d = dir_eval(r, s, img)
        ge = leer_gt_eval(d)
        m = E[CLAVE_EMISOR].merge(ge[CLAVE_EMISOR + ["en_fov", "detectado", "dx_nm", "dy_nm", "dz_nm", "d_espejo_nm"]],
                                  on=CLAVE_EMISOR, how="left", validate="1:1", indicator=True)
        assert (m._merge == "both").all() and np.array_equal(m.en_fov.to_numpy(bool), E.evaluable.to_numpy())
        if d_espejo is None:
            d_espejo = m.d_espejo_nm.to_numpy()
        assert np.allclose(m.d_espejo_nm.to_numpy(), d_espejo, rtol=0, atol=1e-9)
        pr = leer_pred(d)
        fp = ~pr.tp & ~pr.fuera_fov
        C[(r, s, img)] = dict(
            det=m.detectado.to_numpy(bool), dx=m.dx_nm.to_numpy(), dy=m.dy_nm.to_numpy(), dz=m.dz_nm.to_numpy(),
            fp=np.bincount(pr.video_id[fp], minlength=n_img).astype(float),
            fp_refl=np.bincount(pr.video_id[fp & pr.sobre_reflejo.astype(bool)], minlength=n_img).astype(float))
    E["d_espejo_nm"] = d_espejo
    return E, C, n_img


def metricas_celda(bs, E, c, mascara=None, deteccion=True):
    """Vectores [punto, replicas] de las metricas de una celda. Sin mascara: todos los
    evaluables, con las detecciones de la celda (y sus FP). Con mascara (conjunto comun de
    emisores, todos detectados por la celda): solo RMSE y sesgo."""
    vid = E.video_id.to_numpy()
    base = E.evaluable.to_numpy() if mascara is None else mascara
    tpm = base & c["det"]
    tp = bs.suma(vid[tpm])
    sdz2, sdz = bs.suma(vid[tpm], c["dz"][tpm] ** 2), bs.suma(vid[tpm], c["dz"][tpm])
    sdl2 = bs.suma(vid[tpm], c["dx"][tpm] ** 2 + c["dy"][tpm] ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(rmse_z_nm=np.sqrt(sdz2 / tp), rmse_lat_nm=np.sqrt(sdl2 / tp), sesgo_z_nm=sdz / tp, n=tp)
        if deteccion and mascara is None:
            n = bs.suma(vid[base])
            fp, fpr = bs.por_imagen(c["fp"]), bs.por_imagen(c["fp_refl"])
            out.update(recall=tp / n, precision=tp / (tp + fp), jaccard=tp / (n + fp), fp=fp, fp_sobre_reflejo=fpr,
                       n_gt=n)
    return out


def recall_en(bs, E, c, mascara):
    vid = E.video_id.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return bs.suma(vid[mascara & c["det"]]) / bs.suma(vid[mascara])


def comun(E, C, claves):
    m = E.evaluable.to_numpy().copy()
    for k in claves:
        m &= C[k]["det"]
    return m


def efecto(vectores, terminos):
    return sum(coef * vectores[(red, img)] for coef, red, img in terminos)


def analisis_factorial(bs, E, C):
    """Tablas: celdas, efectos (por semilla, media y diferencia entre semillas; global, comun
    del par y comun de las 4 celdas de la semilla), semillas por celda y referencia A."""
    ev = E.evaluable.to_numpy()
    filas_c, filas_e, filas_s, filas_a = [], [], [], []
    comun10 = comun(E, C, list(C))
    comun4 = {s: comun(E, C, [(r, s, i) for r in FAMILIA for i in ("con", "sin")]) for s in (0, 1)}
    glob = {k: metricas_celda(bs, E, c) for k, c in C.items()}
    c10 = {k: metricas_celda(bs, E, c, comun10) for k, c in C.items()}
    c4 = {(r, s, i): metricas_celda(bs, E, C[(r, s, i)], comun4[s]) for r in FAMILIA for s in (0, 1) for i in ("con", "sin")}

    for k in C:
        r, s, i = k
        f = dict(red=r, semilla=s, img=i)
        for met in METRICAS_DET + METRICAS_ERR:
            f[met], f[f"{met}_lo"], f[f"{met}_hi"] = resumir(glob[k][met])
        f["n_gt"], f["tp"] = int(glob[k]["n_gt"][0]), int(glob[k]["n"][0])
        for nombre, dic in (("comun4", c4), ("comun10", c10)):
            if k in dic:
                for met in METRICAS_ERR:
                    f[f"{met}_{nombre}"], f[f"{met}_{nombre}_lo"], f[f"{met}_{nombre}_hi"] = resumir(dic[k][met])
                f[f"n_{nombre}"] = int(dic[k]["n"][0])
        filas_c.append(f)

    # efectos por semilla; la "media" promedia los dos efectos (IC: solo imagenes)
    vec = {}                                  # (version, metrica, efecto, s) -> vector
    for s in (0, 1):
        for nombre, terminos in EFECTOS.items():
            celdas_e = [(red, s, img) for _, red, img in terminos]
            for met in METRICAS_DET + METRICAS_ERR:
                vec[("global", met, nombre, s)] = efecto({(r, i): glob[(r, s, i)][met] for _, r, i in terminos}, terminos)
            for met in METRICAS_ERR:
                vec[("comun4", met, nombre, s)] = efecto({(r, i): c4[(r, s, i)][met] for _, r, i in terminos}, terminos)
                if len(terminos) == 2:
                    m = comun(E, C, celdas_e)
                    v = {(r, i): metricas_celda(bs, E, C[(r, s, i)], m)[met] for _, r, i in terminos}
                    vec[("comun_par", met, nombre, s)] = efecto(v, terminos)
                    vec[("n_comun_par", met, nombre, s)] = np.full(1, m.sum())
    for (version, met, nombre, s), v in list(vec.items()):
        if version.startswith("n_") or s != 0:
            continue
        v1 = vec[(version, met, nombre, 1)]
        for sem, vv in ((0, v), (1, v1), ("media", (v + v1) / 2), ("s0-s1", v - v1)):
            e, lo, hi = resumir(vv)
            n = (vec.get(("n_comun_par", met, nombre, sem)) if version == "comun_par" and sem in (0, 1) else None)
            filas_e.append(dict(version=version, metrica=met, efecto=nombre, semilla=sem, valor=e, ic_lo=lo, ic_hi=hi,
                                ic_excluye_0=bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
                                n_emisores=(int(n[0]) if n is not None else
                                            int(comun4[sem].sum()) if version == "comun4" and sem in (0, 1) else None)))

    # semillas: misma celda, s0 - s1 (global y sobre los emisores detectados por ambas)
    for r in FAMILIA:
        for i in ("con", "sin"):
            m = comun(E, C, [(r, 0, i), (r, 1, i)])
            p0, p1 = metricas_celda(bs, E, C[(r, 0, i)], m), metricas_celda(bs, E, C[(r, 1, i)], m)
            for met in METRICAS_DET + METRICAS_ERR:
                e, lo, hi = resumir(glob[(r, 0, i)][met] - glob[(r, 1, i)][met])
                filas_s.append(dict(red=r, img=i, version="global", metrica=met, s0_menos_s1=e, ic_lo=lo, ic_hi=hi))
            for met in METRICAS_ERR:
                e, lo, hi = resumir(p0[met] - p1[met])
                filas_s.append(dict(red=r, img=i, version="comun_par", metrica=met, s0_menos_s1=e, ic_lo=lo, ic_hi=hi,
                                    n_emisores=int(m.sum())))

    # referencia A (beta variable): I(A) y A45/A45_sin frente a A en el mismo test (contexto)
    comparaciones = [("I(A)", [(1, ("A", 0, "con")), (-1, ("A", 0, "sin"))])]
    for s in (0, 1):
        for r in FAMILIA:
            for i in ("con", "sin"):
                comparaciones.append((f"{r} s{s} - A ({i})", [(1, (r, s, i)), (-1, ("A", 0, i))]))
    for nombre, terminos in comparaciones:
        m = comun(E, C, [k for _, k in terminos])
        for version in ("global", "comun_par"):
            for met in (METRICAS_DET + METRICAS_ERR if version == "global" else METRICAS_ERR):
                if version == "global":
                    v = sum(cf * glob[k][met] for cf, k in terminos)
                else:
                    v = sum(cf * metricas_celda(bs, E, C[k], m)[met] for cf, k in terminos)
                e, lo, hi = resumir(v)
                filas_a.append(dict(comparacion=nombre, version=version, metrica=met, valor=e, ic_lo=lo, ic_hi=hi,
                                    n_emisores=int(m.sum()) if version == "comun_par" else None))
    return (pd.DataFrame(filas_c), pd.DataFrame(filas_e), pd.DataFrame(filas_s), pd.DataFrame(filas_a),
            dict(comun10=int(comun10.sum()), comun4_s0=int(comun4[0].sum()), comun4_s1=int(comun4[1].sum()),
                 evaluables=int(ev.sum())))


def criterios(ef, sem):
    """Los criterios de resultados_a45_espejo.md ("Uso del reflejo" y "Rechazo de H1") sobre
    el RMSE z pareado (comun: emisores detectados por las celdas comparadas)."""
    def g(version, met, nombre, s):
        f = ef[(ef.version == version) & (ef.metrica == met) & (ef.efecto == nombre) & (ef.semilla == s)].iloc[0]
        return f.valor, f.ic_lo, f.ic_hi
    # variabilidad de entrenamiento: diferencia entre semillas de la misma celda (A45 con y A45_sin sin,
    # sobre los emisores detectados por ambas semillas) y del propio efecto diagonal; se toma la mayor
    d_celda = sem[(sem.version == "comun_par") & (sem.metrica == "rmse_z_nm")
                  & (((sem.red == "A45") & (sem.img == "con")) | ((sem.red == "A45_sin") & (sem.img == "sin")))]
    d_sem = max(d_celda.s0_menos_s1.abs().max(), abs(g("comun_par", "rmse_z_nm", "diagonal", "s0-s1")[0]))
    margen = max(MARGEN_NM, d_sem)
    filas = []

    def fila(crit, ok, detalle):
        filas.append(dict(criterio=crit, cumple=bool(ok), detalle=detalle))

    diag = [g("comun_par", "rmse_z_nm", "diagonal", s) for s in (0, 1)]
    media = g("comun_par", "rmse_z_nm", "diagonal", "media")[0]
    fila("1 diagonal < 0 (RMSE z pareado), IC excluye 0 en ambas semillas y |media| > 2 x variabilidad entre semillas",
         all(h < 0 for _, _, h in diag) and abs(media) > 2 * d_sem and media < 0,
         f"s0 {diag[0][0]:+.2f} [{diag[0][1]:+.2f}, {diag[0][2]:+.2f}], s1 {diag[1][0]:+.2f} [{diag[1][1]:+.2f}, "
         f"{diag[1][2]:+.2f}] nm; media {media:+.2f}; variabilidad entre semillas {d_sem:.2f} nm")
    ia = [g("comun_par", "rmse_z_nm", "I(A45)", s) for s in (0, 1)]
    fila("2 I(A45) < 0 (RMSE z pareado), IC excluye 0 en ambas semillas", all(h < 0 for _, _, h in ia),
         "; ".join(f"s{s} {v:+.2f} [{lo:+.2f}, {hi:+.2f}] nm" for s, (v, lo, hi) in enumerate(ia)))
    it = [g("comun4", "rmse_z_nm", "interaccion", s) for s in (0, 1)]
    fila("3 interaccion < 0 (RMSE z, comun a las 4 celdas), IC excluye 0 en ambas semillas", all(h < 0 for _, _, h in it),
         "; ".join(f"s{s} {v:+.2f} [{lo:+.2f}, {hi:+.2f}] nm" for s, (v, lo, hi) in enumerate(it)))
    jd = [g("global", "jaccard", "diagonal", s) for s in (0, 1)]
    fila("4 Jaccard no inferior en la diagonal (delta >= -0.01 en ambas semillas)", all(v >= -0.01 for v, _, _ in jd),
         "; ".join(f"s{s} {v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for s, (v, lo, hi) in enumerate(jd)))
    for nombre, version in (("diagonal", "comun_par"), ("interaccion", "comun4"), ("I(A45)", "comun_par")):
        v, lo, hi = g(version, "rmse_z_nm", nombre, "media")
        fila(f"R {nombre} dentro de +-{margen:.2f} nm (rechazo de H1: estimacion; equivalencia: IC entero)",
             abs(v) <= margen, f"media {v:+.2f} [{lo:+.2f}, {hi:+.2f}] nm; IC dentro del margen: "
             f"{'si' if -margen <= lo and hi <= margen else 'no'}")
    fila("R ganancia de la fusion D sobre A45 frente a la que tuvo sobre A", False, "pendiente: la fusion D no se corrio")
    return pd.DataFrame(filas), d_sem, margen


def por_rango(bs, E, C):
    """Desgloses por variable (RANGOS): recall de cada celda (evaluables del rango), RMSE z
    sobre el comun de las 4 celdas de la semilla y los efectos con IC."""
    filas = []
    ev = E.evaluable.to_numpy()
    for var, (b, _, _) in RANGOS.items():
        x = E[var].to_numpy(float)
        k = np.clip(np.digitize(x, b[1:-1]), 0, len(b) - 2)
        for j in range(len(b) - 1):
            en = ev & (k == j)
            for s in (0, 1):
                c4 = comun(E, C, [(r, s, i) for r in FAMILIA for i in ("con", "sin")]) & en
                rz, rc = {}, {}
                for r in FAMILIA:
                    for i in ("con", "sin"):
                        rz[(r, i)] = metricas_celda(bs, E, C[(r, s, i)], c4)["rmse_z_nm"]
                        rc[(r, i)] = recall_en(bs, E, C[(r, s, i)], en)
                        for met, v in (("rmse_z_nm", rz[(r, i)]), ("recall", rc[(r, i)])):
                            e, lo, hi = resumir(v)
                            filas.append(dict(variable=var, desde=b[j], hasta=b[j + 1], semilla=s, tipo="celda",
                                              nombre=f"{r} {i}", metrica=met, valor=e, ic_lo=lo, ic_hi=hi,
                                              n_eval=int(en.sum()), n_comun4=int(c4.sum())))
                for nombre, terminos in EFECTOS.items():
                    for met, d in (("rmse_z_nm", rz), ("recall", rc)):
                        e, lo, hi = resumir(efecto(d, terminos))
                        filas.append(dict(variable=var, desde=b[j], hasta=b[j + 1], semilla=s, tipo="efecto",
                                          nombre=nombre, metrica=met, valor=e, ic_lo=lo, ic_hi=hi,
                                          n_eval=int(en.sum()), n_comun4=int(c4.sum())))
    return pd.DataFrame(filas)


# ---- figuras ----
COLOR_RED = {"A45": "#2a78d6", "A45_sin": "#eb6834", "A": "#8a8984"}
MARCA = {0: "o", 1: "s"}
LINEA = {0: "-", 1: "--"}


def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "savefig.dpi": 300})
    return plt


def _guardar(fig, nombre):
    fig.savefig(SALIDA / f"{nombre}.png", bbox_inches="tight")
    fig.savefig(SALIDA / f"{nombre}.pdf", bbox_inches="tight")


def figura_celdas(tc):
    plt = _estilo()
    paneles = [("rmse_z_nm", "RMSE z global [nm]"), ("rmse_z_nm_comun10", "RMSE z, emisores comunes a las 10 celdas [nm]"),
               ("rmse_lat_nm", "RMSE lateral global [nm]"), ("jaccard", "Jaccard"), ("recall", "recall"),
               ("precision", "precision")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    x = {"sin": 0, "con": 1}
    for ax, (col, titulo) in zip(axes.flat, paneles):
        for (r, s), t in tc.groupby(["red", "semilla"]):
            t = t.set_index("img").loc[["sin", "con"]]
            xs = np.array([x[i] for i in t.index]) + {"A45": -0.04, "A45_sin": 0.04, "A": 0}[r] + (s - 0.5) * 0.03
            err = np.abs(np.vstack([t[col] - t[col + "_lo"], t[col + "_hi"] - t[col]]))
            ax.errorbar(xs, t[col], yerr=err, color=COLOR_RED[r], ls=":" if r == "A" else LINEA[s],
                        marker="D" if r == "A" else MARCA[s], ms=6, lw=1.6, capsize=2,
                        label=f"{r} (beta 40-50, contexto)" if r == "A" else f"{r} s{s}")
        ax.set_xticks([0, 1], ["test sin reflejo", "test con reflejo"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(titulo, fontsize=9)
    axes[0, 0].legend(fontsize=7.5, loc="best")
    fig.suptitle("A45: las 10 celdas red x test (IC 95 % por bootstrap de imagenes; lineas no paralelas = interaccion)",
                 fontsize=10)
    fig.tight_layout()
    _guardar(fig, "fig_a45_celdas")
    plt.close(fig)


def figura_efectos(ef, margen):
    plt = _estilo()
    orden = list(EFECTOS)
    paneles = [("comun_par", "rmse_z_nm", "RMSE z pareado [nm]\n(interaccion: comun a las 4 celdas)"),
               ("global", "rmse_z_nm", "RMSE z global [nm]"),
               ("global", "jaccard", "Jaccard"), ("global", "recall", "recall")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, (version, met, titulo) in zip(axes, paneles):
        for j, nombre in enumerate(orden):
            v = "comun4" if (version == "comun_par" and nombre == "interaccion") else version
            for s, dy in ((0, -0.15), (1, 0.15)):
                f = ef[(ef.version == v) & (ef.metrica == met) & (ef.efecto == nombre) & (ef.semilla == s)].iloc[0]
                ax.errorbar(f.valor, j + dy, xerr=[[f.valor - f.ic_lo], [f.ic_hi - f.valor]], fmt=MARCA[s],
                            color="#2a78d6" if s == 0 else "#0b3f7a", ms=5, capsize=2, lw=1.4,
                            label=f"semilla {s}" if j == 0 else None)
        ax.axvline(0, color="#52514e", lw=0.8)
        if met == "rmse_z_nm":
            ax.axvspan(-margen, margen, color="#d9d8d3", alpha=0.5, lw=0, label=f"+-{margen:.1f} nm" if version == "comun_par" else None)
        if met == "jaccard":
            ax.axvline(-0.01, color="#52514e", lw=0.8, ls=":")
        ax.set_title(titulo, fontsize=9)
        ax.set_yticks(range(len(orden)), orden)
        ax.invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Efectos factoriales por semilla (IC 95 % por bootstrap pareado de imagenes; negativo en RMSE = mejora)",
                 fontsize=10)
    fig.tight_layout()
    _guardar(fig, "fig_a45_efectos")
    plt.close(fig)


def figura_por_rango(pr):
    plt = _estilo()
    variables = list(RANGOS)
    cols = [("rmse_z_nm", ("I(A45)", "I(A45_sin)"), "I(red) en RMSE z [nm]\n(comun a las 4 celdas)"),
            ("rmse_z_nm", ("interaccion", "diagonal"), "interaccion y diagonal en RMSE z [nm]"),
            ("recall", ("I(A45)", "I(A45_sin)"), "I(red) en recall")]
    color = {"I(A45)": COLOR_RED["A45"], "I(A45_sin)": COLOR_RED["A45_sin"], "interaccion": "#6250d6",
             "diagonal": "#1baf7a"}
    fig, axes = plt.subplots(len(variables), 3, figsize=(11, 2.3 * len(variables)))
    for fi, var in enumerate(variables):
        b, etiqueta, log = RANGOS[var]
        for ci, (met, nombres, titulo) in enumerate(cols):
            ax = axes[fi, ci]
            for nombre in nombres:
                for s in (0, 1):
                    t = pr[(pr.variable == var) & (pr.tipo == "efecto") & (pr.nombre == nombre) & (pr.metrica == met)
                           & (pr.semilla == s)]
                    hasta = np.where(np.isfinite(t.hasta), t.hasta, t.desde * 1.5 if not log else t.desde * 2)
                    xc = np.sqrt(t.desde.clip(lower=1e-9) * hasta) if log else (t.desde + hasta) / 2
                    xc = xc * (1 + 0.02 * (s - 0.5)) if log else xc + (s - 0.5) * 0.01 * np.nanmax(hasta)
                    ax.errorbar(xc, t.valor, yerr=[t.valor - t.ic_lo, t.ic_hi - t.valor], color=color[nombre],
                                ls=LINEA[s], marker=MARCA[s], ms=4, lw=1.3, capsize=1.5,
                                label=f"{nombre} s{s}" if fi == 0 else None)
            ax.axhline(0, color="#52514e", lw=0.8)
            if log:                                          # marcas en 1, 2 y 5 por decada, sin notacion cientifica
                from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(etiqueta, fontsize=8)
            if fi == 0:
                ax.set_title(titulo, fontsize=9)
                ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Desgloses: efecto de la imagen I(red) = M(red, con) - M(red, sin) por rango (IC 95 % bootstrap de imagenes)",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    _guardar(fig, "fig_a45_por_rango")
    plt.close(fig)


def figura_curvas():
    plt = _estilo()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for r in FAMILIA:
        for s, carpeta in REDES[r].items():
            log = pd.read_csv(carpeta / "log.csv")
            axes[0].plot(log.epoca + 1, log.val_total, color=COLOR_RED[r], ls=LINEA[s], lw=1.4, label=f"{r} s{s}")
            i = log.val_total.idxmin()
            axes[0].plot(log.epoca[i] + 1, log.val_total[i], MARCA[s], color=COLOR_RED[r], ms=6)
            axes[1].plot(log.epoca + 1, log.lr, color=COLOR_RED[r], ls=LINEA[s], lw=1.4, label=f"{r} s{s}")
    axes[0].set_ylim(0.26, 0.33)
    axes[0].set_title("val_total (marca: mejor.pt). Con y sin reflejo se validan en imagenes distintas:\n"
                      "el nivel no es comparable entre A45 y A45_sin", fontsize=8.5)
    axes[1].set_yscale("log")
    axes[1].set_title("lr (ReduceLROnPlateau, minimo 1e-5)", fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("epoca")
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    _guardar(fig, "fig_a45_curvas")
    plt.close(fig)


def analisis(n_boot):
    t0 = time.time()
    px = pixel_nm()
    E, C, n_img = cargar_factorial(px)
    bs = Bootstrap(n_img, n_boot)
    tc, ef, sem, ref, conj = analisis_factorial(bs, E, C)
    crit, d_sem, margen = criterios(ef, sem)
    pr = por_rango(bs, E, C)
    tc.to_csv(SALIDA / "a45_celdas.csv", index=False)
    ef.to_csv(SALIDA / "a45_efectos.csv", index=False)
    sem.to_csv(SALIDA / "a45_semillas.csv", index=False)
    ref.to_csv(SALIDA / "a45_referencia_A.csv", index=False)
    crit.to_csv(SALIDA / "a45_criterios.csv", index=False)
    pr.to_csv(SALIDA / "a45_por_rango.csv", index=False)
    # crudos por emisor (auditoria): E + detectado y errores de cada celda
    crudo = RAIZ / "localizacion" / "datos" / "a45_espejo"
    crudo.mkdir(parents=True, exist_ok=True)
    w = E[CLAVE_EMISOR + ["evaluable", "x_px", "y_px", "z_nm", "photons", "photons_reflejo", "ratio_reflejo",
                          "d_espejo_nm", "vecino_px", "reflejo_ajeno_px"]].copy()
    for (r, s, i), c in C.items():
        p = f"{r}_s{s}_{i}"
        w[f"det_{p}"], w[f"dx_{p}"], w[f"dy_{p}"], w[f"dz_{p}"] = c["det"], c["dx"], c["dy"], c["dz"]
    w.to_csv(crudo / "a45_emisores.csv.gz", index=False)
    meta = dict(n_boot=n_boot, semilla_bootstrap=SEMILLA_BOOT, unidad_remuestreo="video_id (imagen)", n_imagenes=n_img,
                variabilidad_entre_semillas_nm=d_sem, margen_nm=margen, **conj, segundos=round(time.time() - t0, 1))
    (SALIDA / "a45_analisis_meta.json").write_text(json.dumps(meta, indent=2))
    figura_celdas(tc)
    figura_efectos(ef, margen)
    figura_por_rango(pr)
    figura_curvas()

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n== celdas (global) ==")
    print(tc[["red", "semilla", "img", "recall", "precision", "jaccard", "fp", "fp_sobre_reflejo", "rmse_z_nm",
              "rmse_lat_nm", "sesgo_z_nm", "rmse_z_nm_comun4", "rmse_z_nm_comun10"]].round(4).to_string(index=False))
    print("\n== efectos ==")
    sel = ef[ef.metrica.isin(["rmse_z_nm", "jaccard", "recall", "precision", "rmse_lat_nm", "sesgo_z_nm"])]
    print(sel.round(4).to_string(index=False))
    print("\n== semillas ==")
    print(sem.round(4).to_string(index=False))
    print("\n== referencia A ==")
    print(ref[ref.metrica.isin(["rmse_z_nm", "jaccard"])].round(4).to_string(index=False))
    print("\n== criterios ==")
    print(crit.to_string(index=False))
    print(f"\n{meta}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("partes", nargs="+", choices=["verificar_tests", "verificar_lanzamiento", "verificar_evaluacion",
                                                  "evaluar", "consistencia", "analisis"])
    p.add_argument("--n-imagenes", type=int, default=40)
    p.add_argument("--rehacer", action="store_true", help="evaluar: rehace las celdas que ya existen")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    for parte in a.partes:
        if parte == "verificar_tests":
            verificar_tests(a.n_imagenes)
        elif parte == "verificar_lanzamiento":
            verificar_lanzamiento()
        elif parte == "verificar_evaluacion":
            verificar_evaluacion()
        elif parte == "evaluar":
            evaluar(a.rehacer)
        elif parte == "consistencia":
            consistencia()
        elif parte == "analisis":
            analisis(a.n_boot)


if __name__ == "__main__":
    main()
