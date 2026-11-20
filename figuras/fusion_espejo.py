"""
Etapa 0 de la red physics-informed: complementariedad entre la z de la red
(informacion de la PSF esferica) y la z triangulada con el reflejo (geometria
del espejo), sin entrenar nada. Ver resultados/resultados_fusion_espejo.md.

Datos (todos existentes, no se regeneran):
    test        localizacion/datos/test_celula_b45_cerca (2000 imagenes de 96 px,
                semilla 3, beta sorteado en [40, 50] por muestra) y su gemelo
                test_celula_b45_cerca_sin_reflejo (ratio_reflejo = 0)
    red A       hypatia_celula_b45_cerca_20261110-234627 (celula.yaml, cerca),
                predicciones.csv de sus evaluaciones locales (umbral 0.4)
    CRLB        figuras/crlb_espejo/crlb_celula_b45_cerca.csv (por emisor)

Geometria (geometria_espejo.py, z_ref = 0): s = (p - p0) . m, t = (p - p0) . t,
s' = -s cos 2b - z sin 2b, t' = t, asi que z = -(s' + s cos 2b) / sin 2b
(tracking/espejo.triangular_z); a 45 grados z = -s'. Se reconstruye con la
geometria de cada muestra (beta, phi, p0 verdaderos = calibracion perfecta) y,
en la sensibilidad, con beta + db, p0 + dp m y phi + dphi (errores sistematicos
de calibracion, comunes a todas las imagenes).

Brazos (sobre las detecciones de A; ninguno agrega ni quita detecciones salvo B,
que solo da z a las que tienen reflejo emparejado):
    A           z de la red
    B           triangulacion existente por cuadro: manchas de tracking/reflejos.py
                sin las que estan a <= 2 px de una deteccion de A, emparejamiento
                tracking/espejo.emparejar_pistas con un solo cuadro (dt = t_real -
                t_reflejo, lado s' < s), sin usar la z de A
    B_corrGT    las mismas manchas con la correspondencia del GT (control: sin
                errores de emparejamiento)
    B_oraculo   reflejo GT + ruido gaussiano de sigma(photons_reflejo) calibrado
                (control idealizado: sin deteccion ni emparejamiento; no es una cota)
    D_iv        fusion por varianza inversa de A y z_tri con emparejamiento
                epipolar (|dt| < 3 sigma_t, |z_tri - z_A| < 3 sigma_comb, lado);
                sin reflejo consistente se queda con z_A
    D_cov       igual con la fusion que usa la covarianza calibrada (BLUE)
    D_sin_comp  emparejamiento de B y fusion sin compuerta en z
    D_corrGT    correspondencia GT y fusion sin compuerta
    D_oraculo   B_oraculo fusionado (control idealizado)
Toda la calibracion (r, k del detector, sigma_t, sigma_A(conf), sigma_tri(snr),
sigma(photons_reflejo), correlacion) sale de las imagenes 0-999; todas las
cifras, de las 1000-1999. IC 95 % por bootstrap de imagenes, pareado.

Partes:
    detectar   manchas (k = 3, r = 1, 2) en las 2000 imagenes de los dos tests
               -> localizacion/datos/fusion_espejo/ (no versionado)
    analisis   brazos, metricas, desgloses, sensibilidad y control sin reflejo
               -> figuras/fusion_espejo/ (tablas CSV y figuras PNG)
    verificar  comprobaciones (identidad de la triangulacion con el GT, limites de
               la fusion, reproduccion de la evaluacion de A); sale con error si
               alguna falla

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/fusion_espejo.py detectar [--procesos 12]   # ~2 min
    $PY figuras/fusion_espejo.py analisis [--n-boot 2000]
    $PY figuras/fusion_espejo.py verificar
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "simulador_nuevo"))
sys.path.insert(0, str(RAIZ / "localizacion"))
import simulador as sim  # noqa: E402
import metricas as mloc  # noqa: E402  (localizacion/metricas.py)


def _modulo(nombre, ruta):
    """tracking/ tiene su propio metricas.py: sus modulos se cargan por ruta."""
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


esp = _modulo("tracking_espejo", RAIZ / "tracking" / "espejo.py")
refl = _modulo("tracking_reflejos", RAIZ / "tracking" / "reflejos.py")

DATOS = RAIZ / "localizacion" / "datos"
TESTS = {"con": DATOS / "test_celula_b45_cerca", "sin": DATOS / "test_celula_b45_cerca_sin_reflejo"}
CORRIDA = RAIZ / "localizacion" / "corridas" / "hypatia_celula_b45_cerca_20261110-234627"
EVALS = {"con": CORRIDA / "evaluacion_local_test_celula_b45_cerca",
         "sin": CORRIDA / "evaluacion_test_celula_b45_cerca_sin_reflejo"}
CRLB = AQUI / "crlb_espejo" / "crlb_celula_b45_cerca.csv"
CRUDOS = DATOS / "fusion_espejo"
SALIDA = AQUI / "fusion_espejo"

K_MIN = 3.0
RADIOS = (1, 2)
KS = np.round(np.arange(3.0, 12.01, 0.5), 2)
EXCLUSION_PX = 2.0                       # manchas a <= 2 px de una deteccion de A son el real
R_XY, R_Z = 150.0, 300.0                 # tolerancia de evaluate.py
K_SIGMA = 3.0                            # compuertas en sigmas
SEMILLA = 0
CALIB = np.arange(0, 1000)               # imagenes de calibracion
EVAL = np.arange(1000, 2000)             # imagenes de evaluacion
CLAVES = ["video_id", "frame", "particle_id"]

D_BETA = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)     # beta_rec - beta [grados]
D_P0 = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)                  # linea corrida a lo largo de m [px]
D_PHI = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)                   # phi_rec - phi [grados]

BORDES = {"z": np.arange(-2500.0, 2500.1, 250.0),
          "fotones": np.geomspace(1000.0, 30000.0, 9),
          "fotones_reflejo": np.geomspace(450.0, 30000.0, 9),
          "dist_espejo": np.array([0, 500, 1000, 1500, 2000, 3000, 4000, 6000.0]),
          "vecino": np.array([0, 300, 500, 750, 1000, 1500, 2000, 3000, np.inf]),
          "reflejo_vecino": np.array([0, 300, 500, 750, 1000, 1500, 2000, 3000, np.inf]),
          "ratio_reflejo": np.linspace(0.45, 1.0, 5),
          "ambiguo": np.array([-0.5, 0.5, 1.5])}
COLUMNA_BIN = {"z": "z_gt", "fotones": "photons", "fotones_reflejo": "photons_reflejo", "dist_espejo": "d_espejo_nm",
               "vecino": "d_vecino_nm", "reflejo_vecino": "d_reflejo_vecino_nm", "ratio_reflejo": "ratio_reflejo",
               "ambiguo": "ambiguo"}
COLOR = {"A": "#2a78d6", "B": "#eb6834", "D_iv": "#1a9e5c", "D_oraculo": "#8a8984", "B_corrGT": "#f2a477",
         "D_cov": "#0f6b3c", "gris": "#8a8984"}


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------

def config(conj="con"):
    return sim.cargar_config(TESTS[conj] / "config_simulador.json")


def geometria(conj="con"):
    """DataFrame por video_id con beta, phi y p0 [px] de cada muestra."""
    m = pd.read_csv(TESTS[conj] / "muestras.csv").set_index("video_id")
    return pd.DataFrame({"beta": m.espejo_angulo_eje_deg, "phi": m.espejo_orientacion_deg,
                         "p0x": m.espejo_punto_x_px, "p0y": m.espejo_punto_y_px, "ratio_reflejo": m.ratio_reflejo})


def perturbar(geo, d_beta=0.0, d_p0=0.0, d_phi=0.0):
    """Geometria de reconstruccion con errores sistematicos: beta + d_beta, la linea
    corrida d_p0 px a lo largo de m y phi + d_phi (rotacion alrededor de p0)."""
    g = geo.copy()
    f = np.radians(geo.phi.to_numpy())
    g["beta"] = geo.beta + d_beta
    g["p0x"] = geo.p0x + d_p0 * np.cos(f)
    g["p0y"] = geo.p0y + d_p0 * np.sin(f)
    g["phi"] = geo.phi + d_phi
    return g


def st(x, y, vid, geo, px):
    """(s, t) [nm] de puntos (x, y) [px] de las imagenes vid con la geometria geo."""
    g = geo.loc[vid]
    return esp.coordenadas_espejo(x, y, px, g.phi.to_numpy(), (g.p0x.to_numpy(), g.p0y.to_numpy()))


def vecinos(gt, px):
    """Distancia lateral [nm] al real y al reflejo (de otro emisor) mas cercanos del frame
    (como figuras/diagnostico_celula.vecinos)."""
    d_real, d_refl = np.full(len(gt), np.inf), np.full(len(gt), np.inf)
    xy = gt[["x_px", "y_px"]].to_numpy(float) * px
    xr = gt[["x_reflejo_px", "y_reflejo_px"]].to_numpy(float) * px
    for idx in gt.groupby(["video_id", "frame"]).indices.values():
        if len(idx) < 2:
            continue
        a = xy[idx]
        d = np.hypot(*(a[:, None] - a[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        d_real[idx] = d.min(1)
        d = np.hypot(*(a[:, None] - xr[idx][None]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        d_refl[idx] = d.min(1)
    return d_real, d_refl


def cargar_gt(conj, px, geo):
    gt = pd.read_csv(TESTS[conj] / "ground_truth.csv")
    gt["evaluable"] = gt.en_fov & gt.en_rango_z
    ge = pd.read_csv(EVALS["con"] / "gt_eval.csv")[CLAVES + ["d_espejo_nm"]]
    gt = gt.merge(ge, on=CLAVES, how="left", validate="1:1")
    gt["d_vecino_nm"], gt["d_reflejo_vecino_nm"] = vecinos(gt, px)
    gt["ratio_reflejo"] = gt.video_id.map(geo.ratio_reflejo)
    gt["s_gt"], gt["t_gt"] = st(gt.x_px, gt.y_px, gt.video_id, geo, px)
    gt["s_refl_gt"], gt["t_refl_gt"] = st(gt.x_reflejo_px, gt.y_reflejo_px, gt.video_id, geo, px)
    return gt


def _por_imagen(df):
    return df.groupby("video_id").indices if len(df) else {}


def asociar(pred, gt, px, r_xy=R_XY, r_z=np.inf, cols=("x_px", "y_px", "z_nm"), gcols=("x_px", "y_px", "z_nm")):
    """Indice (en gt) del emisor asociado a cada fila de pred por imagen (hungaro con
    tolerancia lateral r_xy y axial r_z; -1 si no hay)."""
    out = np.full(len(pred), -1)
    gp, gg = _por_imagen(pred), _por_imagen(gt)
    P = np.c_[pred[cols[0]].to_numpy(float) * px, pred[cols[1]].to_numpy(float) * px,
              pred[cols[2]].to_numpy(float) if cols[2] else np.zeros(len(pred))]
    G = np.c_[gt[gcols[0]].to_numpy(float) * px, gt[gcols[1]].to_numpy(float) * px,
              gt[gcols[2]].to_numpy(float) if gcols[2] else np.zeros(len(gt))]
    for v, ip in gp.items():
        ig = gg.get(v)
        if ig is None:
            continue
        a, b = mloc.emparejar(P[ip], G[ig], r_xy, r_z)
        out[ip[a]] = ig[b]
    return out


def asociar_dos_pasos(pred, gt, px):
    """Emisor de cada deteccion de A: primero el emparejamiento de evaluate.py (cilindro
    150 / 300 nm, asi los TP son los mismos) y despues, entre las detecciones y emisores que
    quedan libres, el emparejamiento solo lateral (<= 150 nm): ahi entran las detecciones con
    |dz| > 300 nm de un emisor no detectado (la clase z_fuera). Un duplicado de un emisor ya
    detectado no se asocia."""
    i = asociar(pred, gt, px, R_XY, R_Z)
    libre_p = i < 0
    libre_g = np.ones(len(gt), bool)
    libre_g[i[i >= 0]] = False
    ig = np.flatnonzero(libre_g)
    i2 = asociar(pred[libre_p], gt.iloc[ig], px)
    i[np.flatnonzero(libre_p)] = np.where(i2 >= 0, ig[np.maximum(i2, 0)], -1)
    return i


def cargar_red(conj, gt, px, geo):
    """Detecciones de A con su emisor asociado (asociar_dos_pasos): la identidad es la misma
    para todos los brazos."""
    pr = pd.read_csv(EVALS[conj] / "predicciones.csv")[["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]]
    i = asociar_dos_pasos(pr, gt, px)
    pr["ig"] = i
    pr["pid"] = np.where(i >= 0, gt.particle_id.to_numpy()[np.maximum(i, 0)], -1)
    pr["evaluable"] = (i >= 0) & gt.evaluable.to_numpy()[np.maximum(i, 0)]
    pr["z_gt"] = np.where(i >= 0, gt.z_nm.to_numpy()[np.maximum(i, 0)], np.nan)
    pr["e_A"] = pr.z_nm - pr.z_gt
    for c in ("photons", "photons_reflejo", "d_espejo_nm", "d_vecino_nm", "d_reflejo_vecino_nm", "ratio_reflejo",
              "reflejo_en_fov", "s_refl_gt", "z_reflejo_nm"):
        pr[c] = np.where(i >= 0, gt[c].to_numpy()[np.maximum(i, 0)], np.nan)
    return pr


def cargar_manchas(conj, r, k, pred, gt, px):
    """Manchas candidatas a reflejo (radio r, snr >= k), sin las que estan a <= 2 px de una
    deteccion de A, con el emisor cuyo reflejo GT esta a <= 150 nm (hungaro; -1 si no hay)."""
    man = pd.read_csv(CRUDOS / f"manchas_{conj}.csv.gz")
    man = man[(man.r == r) & (man.snr >= k)].reset_index(drop=True)
    quita = np.zeros(len(man), bool)
    gp = _por_imagen(pred)
    for v, im in _por_imagen(man).items():
        ip = gp.get(v)
        if ip is None:
            continue
        d = np.hypot(man.x_px.to_numpy()[im, None] - pred.x_px.to_numpy()[None, ip],
                     man.y_px.to_numpy()[im, None] - pred.y_px.to_numpy()[None, ip])
        quita[im] = (d <= EXCLUSION_PX).any(1)
    man = man[~quita].reset_index(drop=True)
    gr = gt[gt.reflejo_en_fov].reset_index()
    j = asociar(man, gr, px, cols=("x_px", "y_px", None), gcols=("x_reflejo_px", "y_reflejo_px", None))
    man["pid_refl"] = np.where(j >= 0, gr.particle_id.to_numpy()[np.maximum(j, 0)], -1)
    return man


# ----------------------------------------------------------------------------
# detectar
# ----------------------------------------------------------------------------

_G = {}


def _trabajo_detectar(v):
    e = sim.adu_a_electrones(_G["imgs"][v, 0], _G["cfg"])
    partes = [pd.DataFrame(refl.detectar_manchas(e, k=K_MIN, r=r)).assign(video_id=v, frame=0, r=r) for r in RADIOS]
    return pd.concat(partes, ignore_index=True)


def detectar(procesos):
    from multiprocessing import get_context
    CRUDOS.mkdir(parents=True, exist_ok=True)
    for conj in ("con", "sin"):
        t0 = time.time()
        imgs = np.load(TESTS[conj] / "imagenes.npy", mmap_mode="r")
        _G.update(imgs=imgs, cfg=config(conj))
        with get_context("fork").Pool(procesos) as pool:
            partes = pool.map(_trabajo_detectar, range(len(imgs)), chunksize=8)
        man = pd.concat(partes, ignore_index=True)
        man.to_csv(CRUDOS / f"manchas_{conj}.csv.gz", index=False)
        print(f"{conj}: {len(man)} manchas (DoG > {K_MIN} sigma, r = {RADIOS}) en {len(imgs)} imagenes "
              f"({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------
# Calibracion (solo imagenes 0-999)
# ----------------------------------------------------------------------------

def sigma_robusta(e):
    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    return float(1.4826 * np.median(np.abs(e - np.median(e)))) if len(e) else np.nan


def tabla_sigma(x, e, n_bins=8, log=True):
    """(centros, sigma robusta) de e en bins de cuantiles de x."""
    x, e = np.asarray(x, float), np.asarray(e, float)
    ok = np.isfinite(x) & np.isfinite(e)
    x, e = x[ok], e[ok]
    b = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    k = np.clip(np.digitize(x, b[1:-1]), 0, len(b) - 2)
    c = np.array([np.median(x[k == i]) for i in range(len(b) - 1)])
    s = np.array([sigma_robusta(e[k == i]) for i in range(len(b) - 1)])
    return (np.log(c) if log else c), s, log


def evaluar_sigma(tabla, x):
    c, s, log = tabla
    x = np.asarray(x, float)
    return np.interp(np.log(np.maximum(x, 1e-9)) if log else x, c, s)


def elegir_detector(conj_pred, gt, px):
    """(r, k) con el mayor Jaccard de las manchas candidatas frente a los reflejos GT en el
    FOV, en las imagenes de calibracion."""
    filas = []
    pr = conj_pred[conj_pred.video_id.isin(CALIB)]
    g = gt[gt.video_id.isin(CALIB)]
    n_refl = int(g.reflejo_en_fov.sum())
    for r in RADIOS:
        man = cargar_manchas("con", r, K_MIN, pr, g, px)
        man = man[man.video_id.isin(CALIB)]
        for k in KS:
            mk = man[man.snr >= k]
            tp = int((mk.pid_refl >= 0).sum())
            fp = len(mk) - tp
            filas.append(dict(r=r, k=k, tp=tp, fp=fp, fn=n_refl - tp, jaccard=tp / (n_refl + fp),
                              recall=tp / n_refl, precision=tp / max(len(mk), 1)))
    t = pd.DataFrame(filas)
    mejor = t.loc[t.jaccard.idxmax()]
    return int(mejor.r), float(mejor.k), t


def pares_correctos(pred, man, geo, px):
    """Detecciones de A (evaluables) con la mancha del reflejo GT de su emisor: (i_pred, j_man)."""
    clave = pd.Series(np.arange(len(man)), index=pd.MultiIndex.from_arrays([man.video_id, man.pid_refl]))
    clave = clave[clave.index.get_level_values(1) >= 0]
    clave = clave[~clave.index.duplicated()]
    ok = pred.evaluable.to_numpy()
    idx = pd.MultiIndex.from_arrays([pred.video_id, pred.pid])
    j = clave.reindex(idx).to_numpy()
    tiene = ok & np.isfinite(j)
    return np.flatnonzero(tiene), j[tiene].astype(int)


def calibrar(pred, man, gt, geo, px):
    """sigma_t, sigma_A(conf), sigma_tri(snr), sigma_tri(photons_reflejo), correlacion y
    covarianza de los errores, con los pares correctos de las imagenes de calibracion."""
    pc = pred[pred.video_id.isin(CALIB)]
    i, j = pares_correctos(pred, man, geo, px)
    sel = pred.video_id.to_numpy()[i] < 1000
    i, j = i[sel], j[sel]
    sA, tA = st(pred.x_px.to_numpy()[i], pred.y_px.to_numpy()[i], pred.video_id.to_numpy()[i], geo, px)
    sF, tF = st(man.x_px.to_numpy()[j], man.y_px.to_numpy()[j], man.video_id.to_numpy()[j], geo, px)
    beta = geo.beta.loc[pred.video_id.to_numpy()[i]].to_numpy()
    zt = esp.triangular_z(sA, sF, beta)
    e_t = zt - pred.z_gt.to_numpy()[i]
    e_a = pred.e_A.to_numpy()[i]
    sig_t = sigma_robusta(tA - tF)
    t_A = tabla_sigma(pc.conf[pc.evaluable], pc.e_A[pc.evaluable])
    t_tri = tabla_sigma(man.snr.to_numpy()[j], e_t, n_bins=6)
    t_fr = tabla_sigma(pred.photons_reflejo.to_numpy()[i], e_t, n_bins=6)
    sa, s_t = sigma_robusta(e_a), sigma_robusta(e_t)
    rec = (np.abs(e_a) < 4 * sa) & (np.abs(e_t) < 4 * s_t)            # sin colas para la correlacion del nucleo
    rho = float(np.corrcoef(e_a[rec], e_t[rec])[0, 1])
    from scipy.stats import spearmanr
    return dict(sigma_t=sig_t, tabla_A=t_A, tabla_tri=t_tri, tabla_fr=t_fr, rho=rho,
                rho_todos=float(np.corrcoef(e_a, e_t)[0, 1]), rho_spearman=float(spearmanr(e_a, e_t)[0]),
                cov=float(np.cov(e_a[rec], e_t[rec])[0, 1]), n_pares=len(i), sigma_A_pares=sa, sigma_tri_pares=s_t,
                sesgo_tri_pares=float(np.median(e_t)))


# ----------------------------------------------------------------------------
# Brazos
# ----------------------------------------------------------------------------

def fusionar(zA, sA, zt, st_, rho=0.0):
    """Fusion de dos estimadores insesgados con sigmas sA, st_ y correlacion rho (rho = 0:
    varianza inversa). El peso de A se acota a [0, 1]."""
    c = rho * sA * st_
    den = sA ** 2 + st_ ** 2 - 2 * c
    w = np.clip((st_ ** 2 - c) / np.where(den > 0, den, np.inf), 0.0, 1.0)
    w = np.where(np.isfinite(zt), w, 1.0)
    return w * zA + (1 - w) * np.where(np.isfinite(zt), zt, 0.0)


def _asignar(score, valido):
    """Asignacion hungara que maximiza la suma de score (> 0) entre pares validos;
    no emparejar vale 0. Devuelve (filas, columnas)."""
    n, m = score.shape
    if n == 0 or m == 0 or not valido.any():
        return np.zeros(0, int), np.zeros(0, int)
    G = 1e9
    A = np.full((n + m, m + n), G)
    A[:n, :m] = np.where(valido, -score, G)
    A[:n, m:] = np.where(np.eye(n, dtype=bool), 0.0, G)
    A[n:, :m] = np.where(np.eye(m, dtype=bool), 0.0, G)
    A[n:, m:] = np.where(valido.T, 0.0, G)
    f, c = linear_sum_assignment(A)
    ok = (f < n) & (c < m)
    f, c = f[ok], c[ok]
    ok = valido[f, c]
    return f[ok], c[ok]


def emparejar_B(sA, tA, sF, tF, sigma_t):
    """Triangulacion existente: tracking/espejo.emparejar_pistas con un cuadro (n_min = 1,
    puntaje >= 0, |dt| < sigma_t, lado s' < s), sin la z de la red."""
    if len(sA) == 0 or len(sF) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    R = np.stack([sA, tA], -1)[:, None, :]
    F = np.stack([sF, tF], -1)[:, None, :]
    pares, _ = esp.emparejar_pistas(R, F, sigma_t, n_min=1, puntaje_min=0.0, rondas=1)
    return np.array([p["i"] for p in pares], int), np.array([p["j"] for p in pares], int)


def emparejar_D(sA, tA, zA, sigA, sF, tF, sigF, beta, sigma_t, k=K_SIGMA):
    """Emparejamiento epipolar: el reflejo de un real con z_A esta en t' = t y s' cerca de
    s'(z_A); costo chi2 en (dt, z_tri - z_A), compuertas de k sigmas y lado."""
    if len(sA) == 0 or len(sF) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    zt = esp.triangular_z(sA[:, None], sF[None, :], beta)
    dt = tA[:, None] - tF[None, :]
    var = sigA[:, None] ** 2 + sigF[None, :] ** 2
    chi = (dt / sigma_t) ** 2 + (zt - zA[:, None]) ** 2 / var
    ok = (np.abs(dt) < k * sigma_t) & ((zt - zA[:, None]) ** 2 < k * k * var) & (sF[None, :] < sA[:, None])
    return _asignar(2 * k * k - chi, ok)


def brazos(pred, man, gt, geo, cal, px, rng):
    """z de cada brazo sobre las detecciones de pred (NaN si el brazo no da z) y, para los que
    emparejan, el indice de la mancha (-1 si no hay)."""
    n = len(pred)
    vid = pred.video_id.to_numpy()
    sA, tA = st(pred.x_px.to_numpy(), pred.y_px.to_numpy(), vid, geo, px)
    zA = pred.z_nm.to_numpy()
    sigA = evaluar_sigma(cal["tabla_A"], pred.conf.to_numpy())
    sF_all, tF_all = st(man.x_px.to_numpy(), man.y_px.to_numpy(), man.video_id.to_numpy(), geo, px)
    sigF_all = evaluar_sigma(cal["tabla_tri"], man.snr.to_numpy())
    beta_d = geo.beta.loc[vid].to_numpy()
    jB, jD = np.full(n, -1), np.full(n, -1)
    gm = _por_imagen(man)
    for v, ip in _por_imagen(pred).items():
        im = gm.get(v)
        if im is None:
            continue
        b = geo.beta.at[v]
        a, c = emparejar_B(sA[ip], tA[ip], sF_all[im], tF_all[im], cal["sigma_t"])
        jB[ip[a]] = im[c]
        a, c = emparejar_D(sA[ip], tA[ip], zA[ip], sigA[ip], sF_all[im], tF_all[im], sigF_all[im], b, cal["sigma_t"])
        jD[ip[a]] = im[c]
    # correspondencia GT: la mancha etiquetada con el reflejo del emisor asociado
    jG = np.full(n, -1)
    i, j = pares_correctos(pred, man, geo, px)
    jG[i] = j

    def tri(jj):
        ok = jj >= 0
        z = np.full(n, np.nan)
        z[ok] = esp.triangular_z(sA[ok], sF_all[jj[ok]], beta_d[ok])
        s = np.full(n, np.nan)
        s[ok] = sigF_all[jj[ok]]
        return z, s

    zB, sB = tri(jB)
    zDt, sDt = tri(jD)
    zG, sG = tri(jG)
    # oraculo: reflejo GT + ruido de sigma(photons_reflejo) calibrado (control idealizado)
    ok_o = pred.evaluable.to_numpy() & (pred.reflejo_en_fov.to_numpy() == 1)
    sO = np.where(ok_o, evaluar_sigma(cal["tabla_fr"], np.nan_to_num(pred.photons_reflejo.to_numpy(), nan=1.0)), np.nan)
    sR_gt = pred.s_refl_gt.to_numpy() + rng.normal(size=n) * np.nan_to_num(sO)
    zO = np.where(ok_o, esp.triangular_z(sA, sR_gt, beta_d), np.nan)
    z = {"A": zA, "B": zB, "B_corrGT": zG, "B_oraculo": zO,
         "D_iv": fusionar(zA, sigA, zDt, sDt), "D_cov": fusionar(zA, sigA, zDt, sDt, cal["rho"]),
         "D_sin_comp": fusionar(zA, sigA, zB, sB), "D_corrGT": fusionar(zA, sigA, zG, sG),
         "D_oraculo": fusionar(zA, sigA, zO, sO), "D_sel": np.where(np.isfinite(zDt), zDt, zA), "tri_D": zDt}
    j = {"B": jB, "B_corrGT": jG, "D_iv": jD, "D_cov": jD, "D_sin_comp": jB, "D_corrGT": jG, "D_sel": jD}
    return z, j, dict(sigA=sigA, sigF=np.where(jD >= 0, sDt, np.nan), s=sA, t=tA)


# ----------------------------------------------------------------------------
# Metricas
# ----------------------------------------------------------------------------

class Boot:
    """Bootstrap de imagenes: W (n_boot, n_img) con las veces que sale cada imagen."""

    def __init__(self, imagenes, n_boot, rng):
        self.pos = {v: i for i, v in enumerate(imagenes)}
        n = len(imagenes)
        idx = rng.integers(0, n, (n_boot, n))
        self.W = np.stack([np.bincount(f, minlength=n) for f in idx]).astype(np.float32)
        self.n = n

    def sumas(self, vid, x):
        k = np.fromiter((self.pos[v] for v in vid), int, len(vid))
        return np.bincount(k, weights=x, minlength=self.n)

    def rmse(self, vid, e):
        """(punto, muestras) del RMSE de e."""
        s2, s0 = self.sumas(vid, e ** 2), self.sumas(vid, np.ones(len(e)))
        return np.sqrt(s2.sum() / max(s0.sum(), 1)), np.sqrt((self.W @ s2) / np.maximum(self.W @ s0, 1))

    def cociente(self, vid, num, den):
        a, b = self.sumas(vid, num), self.sumas(vid, den)
        return a.sum() / max(b.sum(), 1e-12), (self.W @ a) / np.maximum(self.W @ b, 1e-12)


def ic(m):
    return np.percentile(m, [2.5, 97.5]) if len(m) else (np.nan, np.nan)


def resumen_error(e):
    e = np.asarray(e, float)
    if len(e) == 0:
        return dict(n=0, rmse=np.nan, sesgo=np.nan, mediana_abs=np.nan, sigma_rob=np.nan, frac_300=np.nan)
    return dict(n=len(e), rmse=float(np.sqrt(np.mean(e ** 2))), sesgo=float(np.mean(e)),
                mediana_abs=float(np.median(np.abs(e))), sigma_rob=sigma_robusta(e), frac_300=float(np.mean(np.abs(e) > R_Z)))


def correcto(pred, man, j):
    """True si la mancha j de cada deteccion es el reflejo GT de su emisor (NaN sin mancha)."""
    out = np.full(len(pred), np.nan)
    ok = j >= 0
    out[ok] = (man.pid_refl.to_numpy()[j[ok]] == pred.pid.to_numpy()[ok]) & (man.pid_refl.to_numpy()[j[ok]] >= 0)
    return out


def globales(pred, gt, z, px, boot):
    """Recall, precision, Jaccard y RMSE z (cilindro 150/300 nm) de cada brazo con todas sus
    detecciones (B: solo las que tienen z), en las imagenes de evaluacion, con el IC de la
    diferencia de Jaccard frente a A."""
    g = gt[gt.video_id.isin(EVAL)].assign(en_fov=lambda d: d.evaluable)
    sel = pred.video_id.isin(EVAL).to_numpy()
    filas, jac = [], {}
    for nombre, zz in z.items():
        if nombre == "tri_D":
            continue
        ok = sel & np.isfinite(zz)
        p = pred.loc[ok, ["video_id", "frame", "x_px", "y_px", "conf"]].assign(z_nm=zz[ok])
        ge, pe = mloc.evaluar(p, g, px, R_XY, R_Z)
        r = mloc.resumen(ge, pe)
        gv = ge[ge.en_fov]
        tp = boot.sumas(gv.video_id.to_numpy(), gv.detectado.to_numpy(float))
        fn = boot.sumas(gv.video_id.to_numpy(), (~gv.detectado).to_numpy(float))
        fp = boot.sumas(pe.video_id.to_numpy(), (~pe.tp & ~pe.fuera_fov).to_numpy(float))
        jac[nombre] = (boot.W @ tp) / np.maximum(boot.W @ (tp + fp + fn), 1)
        filas.append(dict(brazo=nombre, **{k: r[k] for k in ("tp", "fp", "fn", "recall", "precision", "jaccard",
                                                              "rmse_z_nm", "sesgo_z_nm", "rmse_lat_nm")}))
    t = pd.DataFrame(filas)
    lo, hi = zip(*(ic(jac[b] - jac["A"]) for b in t.brazo))
    t["dif_jaccard_lo"], t["dif_jaccard_hi"] = lo, hi
    return t


def mismos_emisores(pred, z, j, man, boot, mascara=None):
    """Sobre las detecciones de A asociadas a un emisor evaluable (imagenes de evaluacion):
    para cada brazo, su cobertura (con z_tri propia), la tasa de emparejamientos
    incorrectos, el error de A y del brazo sobre su conjunto cubierto, y para los D tambien
    sobre todas las asociadas (con la z de A donde no hay reflejo)."""
    base = pred.evaluable.to_numpy() & pred.video_id.isin(EVAL).to_numpy()
    if mascara is not None:
        base &= mascara
    vid, zg, eA = pred.video_id.to_numpy(), pred.z_gt.to_numpy(), pred.e_A.to_numpy()
    filas = []
    for nombre in ("B", "B_corrGT", "B_oraculo", "D_iv", "D_cov", "D_sel", "D_sin_comp", "D_corrGT", "D_oraculo"):
        zb = z[nombre]
        if nombre.startswith("D"):
            ztri = {"D_iv": z["tri_D"], "D_cov": z["tri_D"], "D_sel": z["tri_D"], "D_sin_comp": z["B"],
                    "D_corrGT": z["B_corrGT"], "D_oraculo": z["B_oraculo"]}[nombre]
        else:
            ztri = zb
        cub = base & np.isfinite(ztri)
        cor = correcto(pred, man, j[nombre]) if nombre in j else np.where(cub, 1.0, np.nan)   # oraculo: GT
        eb = zb - zg
        f = dict(brazo=nombre, n_asociadas=int(base.sum()), n_cubiertas=int(cub.sum()),
                 cobertura=cub.sum() / max(base.sum(), 1),
                 incorrectos=float(np.nanmean(1 - cor[cub])) if cub.any() else np.nan)
        a, b = resumen_error(eA[cub]), resumen_error(eb[cub])
        f.update({f"A_{k}": v for k, v in a.items() if k != "n"})
        f.update({f"brazo_{k}": v for k, v in b.items() if k != "n"})
        ra, ma = boot.rmse(vid[cub], eA[cub])
        rb, mb = boot.rmse(vid[cub], eb[cub])
        f["dif_rmse_cub"], (f["dif_rmse_cub_lo"], f["dif_rmse_cub_hi"]) = rb - ra, ic(mb - ma)
        if nombre.startswith("D"):
            et = ztri - zg
            t = resumen_error(et[cub])
            f.update({f"tri_{k}": v for k, v in t.items() if k != "n"})
            rt, mt = boot.rmse(vid[cub], et[cub])                     # fusion frente a la triangulacion sola
            rb, mb = boot.rmse(vid[cub], eb[cub])
            f["dif_rmse_fus_tri"], (f["dif_rmse_fus_tri_lo"], f["dif_rmse_fus_tri_hi"]) = rb - rt, ic(mb - mt)
            ra, ma = boot.rmse(vid[base], eA[base])
            rb, mb = boot.rmse(vid[base], eb[base])
            f.update(A_rmse_todas=ra, brazo_rmse_todas=rb, dif_rmse_todas=rb - ra)
            f["dif_rmse_todas_lo"], f["dif_rmse_todas_hi"] = ic(mb - ma)
            f["A_frac300_todas"] = float(np.mean(np.abs(eA[base]) > R_Z))
            f["brazo_frac300_todas"] = float(np.mean(np.abs(eb[base]) > R_Z))
        filas.append(f)
    return pd.DataFrame(filas)


def por_rangos(pred, z, j, man, crlb, boot):
    """Desgloses: para cada variable y rango, sobre las asociadas evaluables de evaluacion."""
    base = pred.evaluable.to_numpy() & pred.video_id.isin(EVAL).to_numpy()
    vid, zg, eA = pred.video_id.to_numpy(), pred.z_gt.to_numpy(), pred.e_A.to_numpy()
    eD = z["D_iv"] - zg
    eO = z["D_oraculo"] - zg
    eB = z["B"] - zg
    cubD = np.isfinite(z["tri_D"])
    cubB = np.isfinite(z["B"])
    corD = correcto(pred, man, j["D_iv"])
    corB = correcto(pred, man, j["B"])
    filas = []
    for var, bordes in BORDES.items():
        x = pred[COLUMNA_BIN[var]].to_numpy(float)
        k = np.clip(np.digitize(x, bordes[1:-1]), 0, len(bordes) - 2)
        for i in range(len(bordes) - 1):
            m = base & (k == i) & np.isfinite(x)
            if m.sum() < 5:
                continue
            ra, ma = boot.rmse(vid[m], eA[m])
            rd, md = boot.rmse(vid[m], eD[m])
            lo, hi = ic(md - ma)
            mc = m & cubD
            mb = m & cubB
            filas.append(dict(variable=var, lo=bordes[i], hi=bordes[i + 1], n=int(m.sum()),
                              rmse_A=ra, rmse_D=rd, dif_D_A=rd - ra, dif_lo=lo, dif_hi=hi,
                              frac300_A=np.mean(np.abs(eA[m]) > R_Z), frac300_D=np.mean(np.abs(eD[m]) > R_Z),
                              rmse_D_oraculo=float(np.sqrt(np.mean(eO[m] ** 2))),
                              cobertura_D=mc.sum() / m.sum(), incorrectos_D=float(np.nanmean(1 - corD[mc])) if mc.any() else np.nan,
                              rmse_A_cubD=float(np.sqrt(np.mean(eA[mc] ** 2))) if mc.any() else np.nan,
                              rmse_D_cubD=float(np.sqrt(np.mean(eD[mc] ** 2))) if mc.any() else np.nan,
                              cobertura_B=mb.sum() / m.sum(), incorrectos_B=float(np.nanmean(1 - corB[mb])) if mb.any() else np.nan,
                              rmse_B_cubB=float(np.sqrt(np.mean(eB[mb] ** 2))) if mb.any() else np.nan,
                              rmse_A_cubB=float(np.sqrt(np.mean(eA[mb] ** 2))) if mb.any() else np.nan,
                              crlb_solo=float(np.sqrt(np.nanmean(crlb[0][m] ** 2))),
                              crlb_conjunta=float(np.sqrt(np.nanmean(crlb[1][m] ** 2)))))
    return pd.DataFrame(filas)


def sesgo_centroide(pred, man, geo, px):
    """Error de la mancha del reflejo a lo largo de m (s'_mancha - s'_GT) frente a z' del
    reflejo, en los pares correctos de evaluacion; el sesgo implicito en z es -ds' / sin 2b."""
    i, j = pares_correctos(pred, man, geo, px)
    sel = pred.video_id.to_numpy()[i] >= 1000
    i, j = i[sel], j[sel]
    sF, _ = st(man.x_px.to_numpy()[j], man.y_px.to_numpy()[j], man.video_id.to_numpy()[j], geo, px)
    ds = sF - pred.s_refl_gt.to_numpy()[i]
    zr = pred.z_reflejo_nm.to_numpy()[i]
    b = np.array([-9000, -6000, -5000, -4000, -3000, -2000, -1000, 0.0])
    k = np.clip(np.digitize(zr, b[1:-1]), 0, len(b) - 2)
    beta = geo.beta.loc[pred.video_id.to_numpy()[i]].to_numpy()
    dz = -ds / np.sin(2 * np.radians(beta))
    return pd.DataFrame([dict(z_refl_lo=b[q], z_refl_hi=b[q + 1], n=int((k == q).sum()),
                              ds_media_nm=float(np.mean(ds[k == q])), ds_mediana_nm=float(np.median(ds[k == q])),
                              ds_sigma_rob_nm=sigma_robusta(ds[k == q]), dz_implicito_nm=float(np.median(dz[k == q])))
                         for q in range(len(b) - 1) if (k == q).sum() >= 5])


def sensibilidad(pred, man, gt, geo, cal, px, boot):
    """B, B_corrGT y D_iv con la geometria de reconstruccion perturbada (errores sistematicos
    comunes a todas las imagenes). La calibracion (sigmas) es la de la geometria verdadera."""
    base = pred.evaluable.to_numpy() & pred.video_id.isin(EVAL).to_numpy()
    vid, zg, eA = pred.video_id.to_numpy(), pred.z_gt.to_numpy(), pred.e_A.to_numpy()
    ra = float(np.sqrt(np.mean(eA[base] ** 2)))
    z0, _, _ = brazos(pred, man, gt, geo, cal, px, np.random.default_rng(SEMILLA))
    filas = []
    for param, valores in (("beta_deg", D_BETA), ("p0_px", D_P0), ("phi_deg", D_PHI)):
        for d in valores:
            g = perturbar(geo, **{"beta_deg": dict(d_beta=d), "p0_px": dict(d_p0=d), "phi_deg": dict(d_phi=d)}[param])
            z, j, _ = brazos(pred, man, gt, g, cal, px, np.random.default_rng(SEMILLA))
            f = dict(parametro=param, delta=d, rmse_A=ra)
            for b in ("B", "B_corrGT", "D_iv"):
                ztri = z["tri_D"] if b == "D_iv" else z[b]
                cub = base & np.isfinite(ztri)
                e = z[b] - zg
                f[f"cobertura_{b}"] = cub.sum() / base.sum()
                f[f"incorrectos_{b}"] = float(np.nanmean(1 - correcto(pred, man, j[b])[cub])) if cub.any() else np.nan
                f[f"rmse_{b}_cub"] = float(np.sqrt(np.mean(e[cub] ** 2))) if cub.any() else np.nan
                f[f"rmse_A_cub_{b}"] = float(np.sqrt(np.mean(eA[cub] ** 2))) if cub.any() else np.nan
                f[f"sesgo_{b}_cub"] = float(np.mean(e[cub])) if cub.any() else np.nan
                f[f"mediana_abs_{b}_cub"] = float(np.median(np.abs(e[cub]))) if cub.any() else np.nan
                if b == "D_iv":
                    f["rmse_D_todas"] = float(np.sqrt(np.mean(e[base] ** 2)))
                    f["frac300_D_todas"] = float(np.mean(np.abs(e[base]) > R_Z))
            # parte sistematica: cambio de z_tri de los mismos pares (correspondencia GT) por la perturbacion
            ok = base & np.isfinite(z["B_corrGT"]) & np.isfinite(z0["B_corrGT"])
            dz = z["B_corrGT"][ok] - z0["B_corrGT"][ok]
            f["sistematico_rms_nm"] = float(np.sqrt(np.mean(dz ** 2)))
            f["sistematico_medio_nm"] = float(np.mean(dz))
            f["aleatorio_rob_nm"] = sigma_robusta(z0["B_corrGT"][ok] - zg[ok])
            filas.append(f)
    return pd.DataFrame(filas)


def prediccion_primer_orden(pred, geo, px, d_beta_deg):
    """dz de z_tri (pares GT) por d_beta en primer orden: dz/db = [2 s S^2 + 2 C (s' + s C)] / S^2,
    S = sin 2b, C = cos 2b; a 45 grados, 2 s. Para la verificacion."""
    b = np.radians(geo.beta.loc[pred.video_id].to_numpy())
    S, C = np.sin(2 * b), np.cos(2 * b)
    s = pred.s_gt.to_numpy()
    sp = pred.s_refl_gt_.to_numpy()
    return (2 * s * S ** 2 + 2 * C * (sp + s * C)) / S ** 2 * np.radians(d_beta_deg)


# ----------------------------------------------------------------------------
# analisis
# ----------------------------------------------------------------------------

def preparar(conj, r=None, k=None, cal=None):
    cfg = config("con")
    px = cfg.pixel_nm
    geo = geometria(conj)
    gt = cargar_gt(conj, px, geo)
    pred = cargar_red(conj, gt, px, geo)
    return px, geo, gt, pred


def analisis(n_boot):
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEMILLA)
    px, geo, gt, pred = preparar("con")
    r, k, t_det = elegir_detector(pred, gt, px)
    t_det.to_csv(SALIDA / "fusion_espejo_detector.csv", index=False)
    man = cargar_manchas("con", r, k, pred, gt, px)
    cal = calibrar(pred, man, gt, geo, px)
    print(f"detector: r = {r}, k = {k:g}; sigma_t = {cal['sigma_t']:.1f} nm; pares de calibracion {cal['n_pares']}; "
          f"rho nucleo {cal['rho']:+.3f} (todos {cal['rho_todos']:+.3f}, Spearman {cal['rho_spearman']:+.3f}); "
          f"sigma A / tri en los pares {cal['sigma_A_pares']:.1f} / {cal['sigma_tri_pares']:.1f} nm")
    pd.DataFrame([dict(r=r, k=k, sigma_t_nm=cal["sigma_t"], rho=cal["rho"], rho_todos=cal["rho_todos"],
                       rho_spearman=cal["rho_spearman"], cov_nm2=cal["cov"], n_pares=cal["n_pares"],
                       sigma_A_pares_nm=cal["sigma_A_pares"], sigma_tri_pares_nm=cal["sigma_tri_pares"],
                       sesgo_tri_pares_nm=cal["sesgo_tri_pares"])]).to_csv(SALIDA / "fusion_espejo_calibracion.csv", index=False)
    tablas_cal = []
    for nombre in ("tabla_A", "tabla_tri", "tabla_fr"):
        c, s, log = cal[nombre]
        tablas_cal.append(pd.DataFrame({"tabla": nombre, "x": np.exp(c) if log else c, "sigma_nm": s}))
    pd.concat(tablas_cal).to_csv(SALIDA / "fusion_espejo_sigmas.csv", index=False)

    z, j, extra = brazos(pred, man, gt, geo, cal, px, rng)
    boot = Boot(EVAL, n_boot, np.random.default_rng(SEMILLA + 1))

    # correlacion de errores en evaluacion (pares correctos de D)
    sel = pred.evaluable.to_numpy() & pred.video_id.isin(EVAL).to_numpy() & (correcto(pred, man, j["D_iv"]) == 1)
    eA, eT = pred.e_A.to_numpy()[sel], (z["tri_D"] - pred.z_gt.to_numpy())[sel]
    sa, s_t = sigma_robusta(eA), sigma_robusta(eT)
    rec = (np.abs(eA) < 4 * sa) & (np.abs(eT) < 4 * s_t)
    sigA, sigF = extra["sigA"][sel], extra["sigF"][sel]
    teor = np.sqrt(1 / (1 / sigA ** 2 + 1 / sigF ** 2))
    corr = dict(n=int(sel.sum()), rho_nucleo=float(np.corrcoef(eA[rec], eT[rec])[0, 1]),
                rho_todos=float(np.corrcoef(eA, eT)[0, 1]), cov_nucleo_nm2=float(np.cov(eA[rec], eT[rec])[0, 1]),
                sigma_rob_A=sa, sigma_rob_tri=s_t,
                sigma_rob_iv=sigma_robusta((z["D_iv"] - pred.z_gt.to_numpy())[sel]),
                sigma_rob_cov=sigma_robusta((z["D_cov"] - pred.z_gt.to_numpy())[sel]),
                sigma_teorica_iv_rms=float(np.sqrt(np.mean(teor ** 2))),
                sigma_pred_A_rms=float(np.sqrt(np.mean(sigA ** 2))), sigma_pred_tri_rms=float(np.sqrt(np.mean(sigF ** 2))))
    pd.DataFrame([corr]).to_csv(SALIDA / "fusion_espejo_correlacion.csv", index=False)
    print("correlacion (evaluacion, pares correctos de D):", {k_: round(v, 3) for k_, v in corr.items()})

    glob = globales(pred, gt, z, px, boot)
    glob.to_csv(SALIDA / "fusion_espejo_globales.csv", index=False)
    mis = mismos_emisores(pred, z, j, man, boot)
    mis.to_csv(SALIDA / "fusion_espejo_mismos.csv", index=False)
    print(glob.round(4).to_string())
    print(mis[["brazo", "n_cubiertas", "cobertura", "incorrectos", "A_rmse", "brazo_rmse", "dif_rmse_cub",
               "dif_rmse_cub_lo", "dif_rmse_cub_hi"]].round(3).to_string())

    if Path(CRLB).exists():
        crlb = pd.read_csv(CRLB)
        ck = pd.MultiIndex.from_frame(crlb[CLAVES])
        pk = pd.MultiIndex.from_arrays([pred.video_id, pred.frame, pred.pid])
        cr = (crlb.crlb_z_solo_nm.set_axis(ck).reindex(pk).to_numpy(), crlb.crlb_z_conjunto_nm.set_axis(ck).reindex(pk).to_numpy())
    else:                                    # sin CRLB del test (p. ej. fusion_espejo_a45.py): solo esas columnas en NaN
        print(f"aviso: no existe {CRLB}; crlb_solo y crlb_conjunta quedan en NaN")
        cr = (np.full(len(pred), np.nan), np.full(len(pred), np.nan))
    # ambiguedad: otro real del cuadro con |t - t_otro| < 3 sigma_t
    amb = np.zeros(len(pred))
    tg = gt.t_gt.to_numpy()
    for v, ig in gt.groupby("video_id").indices.items():
        if len(ig) < 2:
            continue
        d = np.abs(tg[ig][:, None] - tg[ig][None])
        np.fill_diagonal(d, np.inf)
        a = (d < K_SIGMA * cal["sigma_t"]).any(1)
        m = (pred.video_id.to_numpy() == v) & (pred.ig.to_numpy() >= 0)
        pos = {g: q for q, g in enumerate(ig)}
        amb[m] = [a[pos[g]] for g in pred.ig.to_numpy()[m]]
    pred["ambiguo"] = amb
    rang = por_rangos(pred, z, j, man, cr, boot)
    rang.to_csv(SALIDA / "fusion_espejo_rangos.csv", index=False)

    ces = sesgo_centroide(pred, man, geo, px)
    ces.to_csv(SALIDA / "fusion_espejo_centroide.csv", index=False)
    print(ces.round(1).to_string())

    # subconjunto exploratorio |beta - 45| <= 1
    cerca45 = (geo.beta.loc[pred.video_id].sub(45.0).abs() <= 1.0).to_numpy()
    m45 = mismos_emisores(pred, z, j, man, boot, mascara=cerca45).assign(subconjunto="|beta-45|<=1")
    m45.to_csv(SALIDA / "fusion_espejo_beta45.csv", index=False)

    # sensibilidad a la calibracion
    ts = time.time()
    sens = sensibilidad(pred, man, gt, geo, cal, px, boot)
    sens.to_csv(SALIDA / "fusion_espejo_sensibilidad.csv", index=False)
    print(f"sensibilidad ({time.time() - ts:.0f} s)")
    print(sens[["parametro", "delta", "rmse_A", "rmse_D_todas", "rmse_B_corrGT_cub", "sesgo_B_corrGT_cub", "rmse_D_iv_cub",
                "cobertura_D_iv", "incorrectos_D_iv", "sistematico_rms_nm"]].round(1).to_string())

    # control sin reflejo: mismas calibraciones y detector, imagenes sin luz del reflejo
    px0, geo0, gt0, pred0 = preparar("sin")
    man0 = cargar_manchas("sin", r, k, pred0, gt0, px0)
    z0, j0, _ = brazos(pred0, man0, gt0, geo0, cal, px0, np.random.default_rng(SEMILLA))
    mis0 = mismos_emisores(pred0, z0, j0, man0, boot)
    mis0.to_csv(SALIDA / "fusion_espejo_sin_reflejo.csv", index=False)
    glob0 = globales(pred0, gt0, z0, px0, boot)
    glob0.to_csv(SALIDA / "fusion_espejo_sin_reflejo_globales.csv", index=False)
    print("sin reflejo: manchas candidatas", len(man0[man0.video_id.isin(EVAL)]), "frente a", len(man[man.video_id.isin(EVAL)]))
    print(mis0[["brazo", "n_cubiertas", "cobertura", "incorrectos", "A_rmse", "brazo_rmse", "dif_rmse_cub"]].round(3).to_string())
    pd.DataFrame([dict(conjunto=c, manchas_candidatas_eval=int(len(mm[mm.video_id.isin(EVAL)])),
                       sobre_reflejo_gt=int(((mm.pid_refl >= 0) & mm.video_id.isin(EVAL)).sum()))
                  for c, mm in (("con", man), ("sin", man0))]).to_csv(SALIDA / "fusion_espejo_manchas.csv", index=False)

    figuras(pred, z, rang, sens, sel, eA, eT, corr)
    print(f"listo en {time.time() - t0:.0f} s -> {SALIDA}")


# ----------------------------------------------------------------------------
# figuras
# ----------------------------------------------------------------------------

def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def figuras(pred, z, rang, sens, sel, eA, eT, corr):
    plt = _estilo()
    # 1. por rangos: A y D sobre las mismas detecciones (cobertura de D)
    from matplotlib.ticker import NullFormatter
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.8))
    for ax, (var, et, log) in zip(axs.flat, (("z", "z [nm]", False), ("fotones", "fotones del real", True),
                                             ("fotones_reflejo", "fotones del reflejo", True),
                                             ("dist_espejo", "distancia al espejo [nm]", False),
                                             ("reflejo_vecino", "reflejo de otro emisor mas cercano [nm]", False),
                                             ("vecino", "real vecino mas cercano [nm]", False))):
        t = rang[rang.variable == var]
        hi = np.where(np.isfinite(t.hi), t.hi, t.lo * 1.5)
        x = np.sqrt(t.lo * hi) if log else (t.lo + hi) / 2
        ax.plot(x, t.rmse_A_cubD, "o-", color=COLOR["A"], ms=3, label="A (red)")
        ax.plot(x, t.rmse_D_cubD, "o-", color=COLOR["D_iv"], ms=3, label="D (fusion)")
        ax.plot(x, t.rmse_B_cubB, "s--", color=COLOR["B"], ms=3, lw=0.8, label="B (su cobertura)")
        ax.plot(x, t.rmse_D_oraculo, ":", color=COLOR["D_oraculo"], label="D oraculo (control idealizado)")
        ax.plot(x, t.crlb_solo, "-", color="k", lw=0.6, alpha=0.4, label="CRLB real solo")
        ax.plot(x, t.crlb_conjunta, "-", color="k", lw=0.9, alpha=0.8, label="CRLB real + reflejo")
        ax.set_yscale("log")
        ax.set_ylim(4, 2000)
        ax.set_xlabel(et)
        ax.set_ylabel("RMSE z [nm]")
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax2 = ax.twinx()
        ax2.plot(x, t.cobertura_D, color=COLOR["D_iv"], lw=0.8, alpha=0.45)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("cobertura de D", color=COLOR["D_iv"], alpha=0.7)
        ax2.spines["top"].set_visible(False)
    axs.flat[0].legend(fontsize=5.5, frameon=False, loc="upper center", ncol=2)
    fig.suptitle("RMSE z sobre las detecciones de A con reflejo emparejado por D (imagenes 1000-1999); "
                 "linea verde clara: cobertura de D", fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_fusion_espejo_rangos.png", dpi=300)
    plt.close(fig)

    # 2. errores
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    ax = axs[0]
    ax.scatter(eA, eT, s=2, alpha=0.25, color=COLOR["D_iv"], lw=0)
    lim = 400
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=COLOR["gris"], lw=0.5)
    ax.axvline(0, color=COLOR["gris"], lw=0.5)
    ax.set_xlabel("error z de la red [nm]")
    ax.set_ylabel("error z triangulada [nm]")
    ax.set_title(f"pares correctos de D (n = {corr['n']}): rho nucleo {corr['rho_nucleo']:+.2f}", fontsize=8)
    ax = axs[1]
    b = np.linspace(-400, 400, 81)
    for e, c, n in ((eA, COLOR["A"], "red"), (eT, COLOR["B"], "triangulada"),
                    ((z["D_iv"] - pred.z_gt.to_numpy())[sel], COLOR["D_iv"], "fusion")):
        ax.hist(np.clip(e, -400, 400), b, histtype="step", color=c, label=f"{n}: sigma rob {sigma_robusta(e):.0f} nm")
    ax.set_xlabel("error z [nm]")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_fusion_espejo_errores.png", dpi=300)
    plt.close(fig)

    # 3. sensibilidad
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (p, et) in zip(axs, (("beta_deg", "error de beta [grados]"), ("p0_px", "linea corrida a lo largo de m [px]"),
                                 ("phi_deg", "error de phi [grados]"))):
        t = sens[sens.parametro == p]
        ax.plot(t.delta, t.rmse_A_cub_D_iv, "o-", color=COLOR["A"], ms=3, label="A, cobertura de D")
        ax.plot(t.delta, t.rmse_D_iv_cub, "o-", color=COLOR["D_iv"], ms=3, label="D, su cobertura")
        ax.plot(t.delta, t.rmse_B_corrGT_cub, "s--", color=COLOR["B_corrGT"], ms=3, label="B con corresp. GT")
        ax.plot(t.delta, t.sistematico_rms_nm, ":", color="k", label="parte sistematica (RMS)")
        ax.set_xlabel(et)
        ax.set_ylabel("RMSE z [nm]")
        ax.set_ylim(0, 260)
        ax2 = ax.twinx()
        ax2.plot(t.delta, t.cobertura_D_iv, color=COLOR["D_iv"], lw=0.8, alpha=0.45)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("cobertura de D", color=COLOR["D_iv"], alpha=0.7)
        ax2.spines["top"].set_visible(False)
    axs[0].legend(fontsize=6, frameon=False, loc="upper center")
    fig.suptitle("Sensibilidad a errores sistematicos de calibracion (imagenes 1000-1999)")
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_fusion_espejo_sensibilidad.png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------
# verificar
# ----------------------------------------------------------------------------

def verificar():
    res = []

    def chequeo(nombre, ok, detalle):
        res.append((nombre, bool(ok), detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}")

    px, geo, gt, pred = preparar("con")
    # V1: triangulacion con el GT y la geometria verdadera
    b = gt.video_id.map(geo.beta).to_numpy()
    e = esp.triangular_z(gt.s_gt.to_numpy(), gt.s_refl_gt.to_numpy(), b) - gt.z_nm.to_numpy()
    chequeo("V1 triangulacion GT", np.abs(e).max() < 1e-6, f"max |z_tri - z| = {np.abs(e).max():.2e} nm, n = {len(e)}")
    # V1b: formula general independiente
    B = np.radians(b)
    z2 = -(gt.s_refl_gt.to_numpy() + gt.s_gt.to_numpy() * np.cos(2 * B)) / np.sin(2 * B)
    chequeo("V1b formula -(s' + s cos2b)/sin2b", np.abs(z2 - gt.z_nm).max() < 1e-6, f"max = {np.abs(z2 - gt.z_nm).max():.2e} nm")
    # V1c: a 45 grados exactos, z = -s' (geometria_espejo)
    sys.path.insert(0, str(RAIZ))
    from geometria_espejo import GeometriaEspejo
    rng = np.random.default_rng(0)
    g45 = GeometriaEspejo(45.0, 37.0, [0.0, 0.0, 0.0], -3000, 3000)
    P = np.c_[rng.uniform(-6000, 6000, (300, 2)), rng.uniform(-2500, 2500, 300)]
    P = P[[g45.distancia_nm(p) >= 0 for p in P]]
    Pr = np.array([g45.reflejar_nm(p) for p in P])
    sp = Pr[:, :2] @ g45.m[:2]
    chequeo("V1c s' = -z a 45 grados", np.abs(sp + P[:, 2]).max() < 1e-6, f"max |s' + z| = {np.abs(sp + P[:, 2]).max():.2e} nm")
    # V2: error por d_beta frente al primer orden
    gt["s_refl_gt_"] = gt.s_refl_gt
    for d in (0.25, 1.0):
        zt = esp.triangular_z(gt.s_gt.to_numpy(), gt.s_refl_gt.to_numpy(), b + d)
        err = zt - gt.z_nm.to_numpy()
        pr1 = prediccion_primer_orden(gt, geo, px, d)
        rel = np.sqrt(np.mean((err - pr1) ** 2)) / np.sqrt(np.mean(pr1 ** 2))
        cerca = np.abs(b - 45) < 0.5
        r45 = np.sqrt(np.mean((err[cerca] - 2 * gt.s_gt.to_numpy()[cerca] * np.radians(d)) ** 2)) / \
            np.sqrt(np.mean((2 * gt.s_gt.to_numpy()[cerca] * np.radians(d)) ** 2))
        chequeo(f"V2 primer orden d_beta = {d}", rel < 5 * np.radians(d),           # el resto es O(d_beta)
                f"error relativo frente a dz/db: {rel:.3f}; frente a 2 s db con |beta - 45| < 0.5: {r45:.3f}")
    # V3: limites de la fusion
    zA = np.array([100.0, -300.0, 50.0])
    zt = np.array([130.0, np.nan, -20.0])
    f1 = fusionar(zA, np.array([40.0, 40, 40]), zt, np.array([1e12, 30, 1e12]))
    chequeo("V3a sigma_tri -> inf da A", np.abs(f1 - zA).max() < 1e-6, f"max |D - A| = {np.abs(f1 - zA).max():.2e}")
    f2 = fusionar(zA, np.array([1e12, 1e12, 1e12]), zt, np.array([30.0, 30, 30]))
    ok = np.isfinite(zt)
    chequeo("V3b sigma_A -> inf da z_tri (y A sin reflejo)", np.abs(f2[ok] - zt[ok]).max() < 1e-6 and f2[1] == zA[1],
            f"max |D - tri| = {np.abs(f2[ok] - zt[ok]).max():.2e}")
    f3 = fusionar(zA, np.array([40.0, 40, 40]), zt, np.array([30.0, 30, 30]), rho=0.0)
    w = 30 ** 2 / (40 ** 2 + 30 ** 2)
    chequeo("V3c varianza inversa", abs(f3[0] - (w * 100 + (1 - w) * 130)) < 1e-9, f"{f3[0]:.4f}")
    # V4: reproduce la evaluacion de A
    ge0 = pd.read_csv(EVALS["con"] / "gt_eval.csv")
    p = pred[["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]]
    g = gt.assign(en_fov=gt.evaluable)
    ge, pe = mloc.evaluar(p, g, px, R_XY, R_Z)
    r = mloc.resumen(ge, pe)
    r0 = dict(tp=int(ge0[ge0.en_fov].detectado.sum()), rmse=float(np.sqrt(np.nanmean(ge0[ge0.en_fov & ge0.detectado].dz_nm ** 2))))
    chequeo("V4 evaluacion de A (todo el test)", r["tp"] == r0["tp"] == 9799 and abs(r["rmse_z_nm"] - r0["rmse"]) < 1e-6,
            f"TP {r['tp']} (gt_eval {r0['tp']}), FP {r['fp']}, RMSE z {r['rmse_z_nm']:.3f} (gt_eval {r0['rmse']:.3f})")
    for nombre, idx in (("calibracion", CALIB), ("evaluacion", EVAL)):
        gm = ge0[ge0.video_id.isin(idx) & ge0.en_fov]
        gm2 = ge[ge.video_id.isin(idx) & ge.en_fov]
        chequeo(f"V4 mitad de {nombre}", int(gm.detectado.sum()) == int(gm2.detectado.sum()),
                f"TP {int(gm2.detectado.sum())} (gt_eval {int(gm.detectado.sum())})")
    # V5: la asociacion lateral contiene a los TP del cilindro
    tp_lat = pred.evaluable.sum()
    chequeo("V5 asociacion lateral >= TP del cilindro", tp_lat >= r["tp"], f"asociadas {tp_lat} >= TP {r['tp']}")
    fallas = [n for n, ok, _ in res if not ok]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("partes", nargs="+", choices=["detectar", "analisis", "verificar"])
    p.add_argument("--procesos", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    for parte in a.partes:
        if parte == "detectar":
            detectar(a.procesos)
        elif parte == "analisis":
            analisis(a.n_boot)
        else:
            verificar()


if __name__ == "__main__":
    main()
