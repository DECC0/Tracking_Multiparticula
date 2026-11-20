"""
P2 (cabeza de reflejos): comprobaciones antes de lanzar los dos entrenamientos completos en Hypatia.
No entrena ni evalua; no escribe nada fuera de figuras/p2_verificacion/ salvo un directorio temporal
para el ensayo en seco del job, que se borra al terminar.

    $PY figuras/p2_verificacion.py lanzamiento

Comprobaciones (figuras/p2_verificacion/p2_verificacion_lanzamiento.csv):
    J0  espejo.sbatch / lanzar_espejo.sh: TEST, EXIGIR_TEST, TEST_SHA256 y la evaluacion de mejor_reales.pt
    C1  config efectiva de P2 (con los --set del job) frente a la config.yaml de la corrida A45 de la
        misma semilla: solo cambian datos.reflejos, modelo.cabeza_reflejos y entrenamiento.nombre
    C2  semillas (entrenamiento, seed_train, seed_val), epocas, beta, rango axial, PSF, distribucion de
        particulas y protocolo de postproc iguales a A45
    C3  visibilidad (snr >= 3.46), sigma del objetivo (25 nm), peso (1) y campos de reflejos fijados
    D1  mismas muestras: imagenes y posiciones de los items de A45 y P2 identicas en train (varias
        epocas), val y test; P2 agrega solo refl
    T1  el test del job es el de A45 (semilla 4, 2000 imagenes) y cumple hypatia/test_celula45fijo_b45_cerca.sha256,
        igual al manifiesto con que se lanzo A45
    N1  nombres de corrida unicos y sin corridas locales previas con esos nombres
    S1-S3  ensayo en seco de espejo.sbatch (python, module y nvidia-smi simulados): sin test y con
        EXIGIR_TEST=1 termina con error sin generar nada; con el test y el sha256 correctos entrena con
        los --set esperados y evalua mejor.pt y mejor_reales.pt; con un sha256 que no cumple, termina
        con error antes de entrenar
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "localizacion"))
from config import cargar_config, a_dict  # noqa: E402
from data.dataset import DatasetSimulado  # noqa: E402
from data.simulacion import sim, config_simulador  # noqa: E402

SALIDA = RAIZ / "figuras" / "p2_verificacion"
CONFIG_P2 = RAIZ / "localizacion" / "configs" / "celula_b45fijo_p2.yaml"
PREFIJO, ANILLOS, EPOCAS, WORKERS = "celula45fijo_p2", "cerca", 100, 8
TEST = "localizacion/datos/test_celula45fijo_b45_cerca"
SHA = "hypatia/test_celula45fijo_b45_cerca.sha256"
MANIFIESTO_A45 = RAIZ / "figuras" / "a45_espejo" / "a45_tests_sha256.txt"
A45 = {0: RAIZ / "localizacion/corridas/hypatia_celula45fijo_b45_cerca_s0_20261118-075106",
       1: RAIZ / "localizacion/corridas/hypatia_celula45fijo_b45_cerca_s1_20261118-075106"}
ESPERADO_P2 = {"datos.reflejos", "modelo.cabeza_reflejos", "entrenamiento.nombre"}


def nombre_corrida(s):
    return f"hypatia_{PREFIJO}_b45_{ANILLOS}_s{s}"


def overrides_job(s):
    """Los --set que agrega hypatia/espejo.sbatch (EXTRA_SET vacio)."""
    return [f"datos.simulador.anillos_hacia_objetivo={'true' if ANILLOS == 'cerca' else 'false'}",
            f"entrenamiento.epocas={EPOCAS}", f"entrenamiento.workers={WORKERS}",
            f"entrenamiento.nombre={nombre_corrida(s)}", f"entrenamiento.semilla={s}"]


def plano(d, p=""):
    """dict anidado -> {"seccion.campo": valor}; datos.simulador tambien se aplana."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("terminos", "terminos_reflejos"):
            out.update(plano(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


def diferencias(a, b):
    A, B = plano(a), plano(b)
    return {k: (A.get(k), B.get(k)) for k in sorted(set(A) | set(B)) if A.get(k) != B.get(k)}


def ensayo_sbatch(caso, tmp):
    """Corre hypatia/espejo.sbatch en una copia minima del repo con python, module y nvidia-smi
    simulados. Devuelve (codigo de salida, llamadas a python, salida)."""
    rep = Path(tmp) / caso
    (rep / "hypatia").mkdir(parents=True)
    shutil.copy(RAIZ / "hypatia" / "espejo.sbatch", rep / "hypatia")
    (rep / "localizacion" / "corridas").mkdir(parents=True)
    (rep / "localizacion" / "train.py").write_text("")
    if caso != "sin_test":
        t = rep / TEST
        t.mkdir(parents=True)
        for f in (RAIZ / TEST).iterdir():                          # enlaces: no se copian 100 MB
            os.symlink(f, t / f.name)
    sha = (RAIZ / SHA).read_text()
    if caso == "sha_malo":
        sha = sha.replace(sha[:8], "00000000", 1)
    (rep / SHA).write_text(sha)
    bin_ = rep / "bin"
    bin_.mkdir()
    llamadas = rep / "llamadas.txt"
    (bin_ / "python").write_text(f"""#!/bin/bash
echo "python $*" >> {llamadas}
if [ "$2" = "localizacion/train.py" ]; then
    for a in "$@"; do case "$a" in entrenamiento.nombre=*) n=${{a#entrenamiento.nombre=}};; esac; done
    mkdir -p "localizacion/corridas/${{n}}_20990101-000000"
    touch "localizacion/corridas/${{n}}_20990101-000000/mejor.pt" "localizacion/corridas/${{n}}_20990101-000000/mejor_reales.pt"
fi
""")
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\necho nvidia-smi simulado\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    venv = rep / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", SLURM_SUBMIT_DIR=str(rep), SLURM_CPUS_PER_TASK=str(WORKERS),
               ANILLOS=ANILLOS, PREFIJO=PREFIJO, EPOCAS=str(EPOCAS), CONFIG="localizacion/configs/celula_b45fijo_p2.yaml",
               VENV=str(rep / "venv"), DATOS="localizacion/datos", N_TEST="2000", SEMILLA="0", EXTRA_SET="",
               TEST=TEST, EXIGIR_TEST="1", TEST_SHA256=SHA)
    guion = "module() { :; }; export -f module; bash hypatia/espejo.sbatch"
    r = subprocess.run(["bash", "-c", guion], cwd=rep, env=env, capture_output=True, text=True)
    hechas = llamadas.read_text().splitlines() if llamadas.exists() else []
    return r.returncode, hechas, r.stdout + r.stderr


def lanzamiento():
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    sbatch = (RAIZ / "hypatia" / "espejo.sbatch").read_text()
    lanzar = (RAIZ / "hypatia" / "lanzar_espejo.sh").read_text()
    patrones = ['TEST=${TEST:-$DATOS/test_${PREFIJO}_b45_${ANILLOS}}', 'if [ "$EXIGIR_TEST" = "1" ]',
                'sha256sum -c --strict "$TEST_SHA256"', '"$CORRIDA/mejor_reales.pt"', "entrenamiento.semilla=$SEMILLA",
                "entrenamiento.epocas=$EPOCAS", "entrenamiento.workers=$WORKERS", "datos.simulador.anillos_hacia_objetivo=$BANDERA"]
    faltan = [x for x in patrones if x not in sbatch]
    exporta = all(f'{v}="${v}"' in lanzar for v in ("TEST", "EXIGIR_TEST", "TEST_SHA256"))
    chequeo("J0 espejo.sbatch y lanzar_espejo.sh", not faltan and exporta,
            f"faltan {faltan}" if faltan else "TEST, EXIGIR_TEST, TEST_SHA256 y evaluacion de mejor_reales.pt presentes; "
            f"lanzar_espejo.sh los exporta: {exporta}")

    # ---- configuracion ----
    ef = {s: cargar_config(CONFIG_P2, overrides_job(s)) for s in (0, 1)}
    a45 = {s: cargar_config(A45[s] / "config.yaml") for s in (0, 1)}
    for s in (0, 1):
        d = diferencias(a_dict(a45[s]), a_dict(ef[s]))
        chequeo(f"C1 semilla {s}: A45 (config.yaml de la corrida) -> P2 (efectiva)", set(d) == ESPERADO_P2,
                "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d.items()))
    d01 = diferencias(a_dict(ef[0]), a_dict(ef[1]))
    chequeo("C1 P2 semilla 0 -> 1", set(d01) == {"entrenamiento.semilla", "entrenamiento.nombre"},
            "; ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in d01.items()))
    filas = []
    for s in (0, 1):
        c, a = ef[s], a45[s]
        sim_ = c.datos.simulador
        filas.append(all([
            (c.entrenamiento.semilla, c.datos.seed_train, c.datos.seed_val) == (s, 1, 2) == (a.entrenamiento.semilla, a.datos.seed_train, a.datos.seed_val),
            c.entrenamiento.epocas == a.entrenamiento.epocas == 100, c.datos.n_train == 20000, c.datos.renovar_por_epoca,
            sim_["angulo_espejo_eje_deg"] == 45.0 and c.datos.espejo_angulo_eje_rango_deg is None,
            tuple(sim_["z_rango_nm"]) == (-2500.0, 2500.0), sim_["anillos_hacia_objetivo"] is True,
            sim_ == a.datos.simulador, c.target == a.target and c.postproc.umbral == a.postproc.umbral,
            a_dict(c.postproc) == a_dict(a.postproc)]))
    cs = {k: config_simulador(v.datos, 4) for k, v in (("p2", ef[0]), ("a45", a45[0]))}
    psf_igual = all(getattr(cs["p2"], f) == getattr(cs["a45"], f) for f in
                    ("mascara", "amp_esferica", "NA", "lambda_nm", "pixel_nm", "K_psf", "z_banco_nm", "z_paso_nm",
                     "recorte_pupila_reflejo", "recorte_pupila_real", "n_emisores_rango", "fotones_rango", "fondo_rango"))
    chequeo("C2 semillas, epocas, beta = 45 fijo, z +-2500, PSF cerca, particulas, target y postproc = A45",
            all(filas) and psf_igual, f"por semilla {filas}; campos de PSF / particulas del simulador iguales: {psf_igual}; "
            f"semillas (entrenamiento, train, val) = (s, 1, 2), 100 epocas x 20000 muestras renovadas")
    c = ef[0]
    fijos = dict(reflejos=c.datos.reflejos, visibilidad=c.datos.reflejos_visibilidad, snr_min=c.datos.reflejos_snr_min,
                 sigma_nm=c.target.sigma_reflejo_nm, peso=c.perdida.peso_reflejos, terminos=c.perdida.terminos_reflejos,
                 cabeza=c.modelo.cabeza_reflejos, canales=c.modelo.canales_cabeza_reflejos)
    texto = CONFIG_P2.read_text()
    explicitos = all(x in texto for x in ("reflejos_snr_min: 3.46", "reflejos_visibilidad: snr", "sigma_reflejo_nm: 25.0",
                                          "peso_reflejos: 1.0", "cabeza_reflejos: true"))
    chequeo("C3 visibilidad snr >= 3.46, sigma 25 nm, peso 1, escritos en la config",
            fijos == dict(reflejos=True, visibilidad="snr", snr_min=3.46, sigma_nm=25.0, peso=1.0,
                          terminos={"mse": 1.0, "dice": 1.0}, cabeza=True, canales=16) and explicitos,
            f"{fijos}; escritos explicitamente en {CONFIG_P2.name}: {explicitos}")

    # ---- datos: mismas muestras ----
    banco = sim.BancoPSF(config_simulador(a45[0].datos, a45[0].datos.seed_train))
    casos = {"train": (a45[0].datos.seed_train, [0, 1, 777, 19999, 57 * 20000 + 3, 99 * 20000 + 19999]),
             "val": (a45[0].datos.seed_val, [0, 500, 999]), "test (semilla 4)": (4, [0, 1234, 1999])}
    detalle, ok = [], True
    for nombre, (seed, ids) in casos.items():
        da = DatasetSimulado(a45[0].datos, max(ids) + 1, seed, banco=banco)
        dp = DatasetSimulado(ef[0].datos, max(ids) + 1, seed, banco=banco)
        n_refl = 0
        for i in ids:
            ia, ip = da[i], dp[i]
            ok &= set(ip) - set(ia) == {"refl"} and all(np.array_equal(ia[k].numpy(), ip[k].numpy()) for k in ("imagen", "pos"))
            n_refl += len(ip["refl"])
        detalle.append(f"{nombre} {ids}: {n_refl} reflejos objetivo")
    test_npy = np.load(RAIZ / TEST / "imagenes.npy", mmap_mode="r")
    dp = DatasetSimulado(ef[0].datos, 2000, 4, banco=banco)
    ok_test = all(np.array_equal(dp.muestra(i)[0], test_npy[i]) for i in (0, 1234, 1999))
    chequeo("D1 mismas imagenes y posiciones que A45 (P2 solo agrega refl); P2 regenera el test guardado",
            ok and ok_test, "; ".join(detalle) + f"; imagenes 0, 1234, 1999 del test guardado regeneradas por P2: {ok_test}")

    # ---- test ----
    r = subprocess.run(["sha256sum", "-c", "--strict", SHA], cwd=RAIZ, capture_output=True, text=True)
    propio = sorted(l.split()[0] for l in (RAIZ / SHA).read_text().splitlines())
    man = sorted(l.split()[0] for l in MANIFIESTO_A45.read_text().splitlines() if "test_celula45fijo_b45_cerca/" in l)
    dy = (RAIZ / TEST / "datos.yaml").read_text()
    chequeo("T1 test del job = test con reflejo de semilla 4 de A45", r.returncode == 0 and propio == man
            and "seed: 4" in dy and "n: 2000" in dy,
            f"sha256sum -c {SHA}: {'OK' if r.returncode == 0 else 'FALLA'}; igual al manifiesto del lanzamiento de A45 "
            f"({MANIFIESTO_A45.relative_to(RAIZ)}): {propio == man}; datos.yaml seed 4, n 2000")

    # ---- nombres ----
    ns = [nombre_corrida(s) for s in (0, 1)]
    previas = sorted(p.name for n in ns for p in (RAIZ / "localizacion" / "corridas").glob(n + "_*"))
    cruces = [(a, b) for a in ns for b in ns if a != b and b.startswith(a + "_")]
    otros = sorted(p.name for p in (RAIZ / "localizacion" / "corridas").glob("hypatia_*")
                   if any(p.name.startswith(n + "_") for n in ns))
    chequeo("N1 nombres de corrida unicos", not previas and not cruces and not otros,
            f"{ns}; corridas locales previas con esos nombres: {previas or 'ninguna'}; cruces: {cruces or 'ninguno'}")

    # ---- ensayo en seco del job ----
    with tempfile.TemporaryDirectory() as tmp:
        cod, ll, txt = ensayo_sbatch("sin_test", tmp)
        chequeo("S1 sin el test y EXIGIR_TEST=1: error, sin generar otro test", cod != 0 and not ll,
                f"codigo {cod}; llamadas a python: {ll or 'ninguna'}; '{txt.strip().splitlines()[-1]}'")
        cod, ll, txt = ensayo_sbatch("ok", tmp)
        tren = [x for x in ll if "localizacion/train.py" in x]
        esperado = ("python -u localizacion/train.py --config localizacion/configs/celula_b45fijo_p2.yaml --set "
                    + " ".join(["datos.simulador.anillos_hacia_objetivo=true", f"entrenamiento.epocas={EPOCAS}",
                                f"entrenamiento.workers={WORKERS}", f"entrenamiento.nombre={nombre_corrida(0)}",
                                "entrenamiento.semilla=0"]))
        evals = [x for x in ll if "evaluate.py" in x]
        ok = (cod == 0 and not any("generar_espejo" in x for x in ll) and tren == [esperado] and len(evals) == 2
              and all(f" {TEST} " in x + " " for x in evals) and "mejor_reales.pt" in evals[1]
              and f"--salida localizacion/corridas/{nombre_corrida(0)}_20990101-000000/evaluacion_mejor_reales_test_celula45fijo_b45_cerca" in evals[1].replace("//", "/"))
        chequeo("S2 con el test y su sha256: entrena con los --set esperados y evalua mejor.pt y mejor_reales.pt",
                ok, f"codigo {cod}; " + " | ".join(ll))
        cod, ll, txt = ensayo_sbatch("sha_malo", tmp)
        chequeo("S3 sha256 que no cumple: error antes de entrenar", cod != 0 and not any("train.py" in x for x in ll),
                f"codigo {cod}; llamadas a python: {ll or 'ninguna'}")

    pd.DataFrame(res).to_csv(SALIDA / "p2_verificacion_lanzamiento.csv", index=False)
    fallas = [r_["chequeo"] for r_ in res if not r_["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


if __name__ == "__main__":
    partes = sys.argv[1:] or ["lanzamiento"]
    for p in partes:
        {"lanzamiento": lanzamiento}[p]()
