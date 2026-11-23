"""
Muestras de entrenamiento a partir de simulador_nuevo, sin modificarlo (solo
se importa). Cada muestra es un frame independiente, generado con
simulador.generar_video (n_frames = 1) y determinado por (seed, idx): idx hace
de video_id, asi que la muestra idx se puede regenerar sola.

Randomizacion por muestra (estilo Newby et al. 2018), encima de la del
simulador (numero de emisores, fotones por emisor, fondo):
    - rango de fotones de la imagen: un subrango de fotones_rango de razon
      max/min = fotones_dispersion, con centro log-uniforme. Asi hay imagenes
      enteras con emisores tenues, no solo tenues mezclados con brillantes;
      con probabilidad prob_rango_completo la imagen usa todo fotones_rango
    - fondo uniforme con probabilidad prob_fondo_uniforme
    - ruido de lectura uniforme en read_noise_rango
Usa su propio flujo aleatorio, asi que no cambia las posiciones de los
emisores (las trayectorias tienen su propio flujo en el simulador).

Convencion de z: la de simulador_nuevo (+z hacia el objetivo; el angulo del
espejo desde el eje optico).

Espejo (datos.simulador.usar_espejo): la geometria se puede sortear por
muestra (beta en datos.espejo_angulo_eje_rango_deg, phi en [0, 360), punto de la
linea del espejo en el FOV o, con espejo_linea_rango_fov, en el borde de la
imagen y con la muestra hacia adentro) con otro flujo propio (spawn_key (idx,
1001, intento)), que siempre sortea 4 numeros. El banco de PSF cubre entonces las
z' de cualquier geometria (z_banco_espejo). Si aun asi algun reflejo queda
sin dibujar (reflejo_en_banco = False), la muestra se regenera con otro
video_id del simulador y otra geometria (intento 1, 2, ...) y se cuenta en
meta["reintentos"]: en los datos de entrenamiento no hay reflejos sin dibujar.

PSF aleatorizada (datos.psf_amp_esferica_rango, psf_astig_rango,
psf_coma_rango; simulador v2): la pupila de cada muestra (amp_esferica,
magnitud y angulo del astigmatismo y de la coma) se sortea con su propio flujo
(spawn_key (idx, 1004), siempre 5 uniformes; no depende del intento) y la
comparten el real y su reflejo. El banco sigue siendo el de la pupila base: el
simulador dibuja con la PSF directa de la pupila de la muestra, y la SNR de la
GT tambien la usa. Con los rangos en None las muestras son las de antes, bit a
bit (tests/test_regresion_celula.py).

Reflejos objetivo de P2 (datos.reflejos; resultados/resultados_physics_informed_paso0.md):
el GT gana snr_reflejo (SNR del pixel pico del reflejo: N_r p_max(z') /
sqrt(N_r p_max(z') + b + var_lectura), con p_max de la PSF del reflejo
centrada en un pixel, tabulada cada 20 nm de z' a orientacion 0 e interpolada;
NaN fuera del FOV) y reflejo_visible (en el FOV y snr_reflejo >=
datos.reflejos_snr_min). No consume numeros aleatorios: imagen y GT de antes
quedan iguales; apagado, la muestra es la de siempre, bit a bit.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

DIR_SIMULADOR = Path(__file__).resolve().parents[2] / "simulador_nuevo"
if str(DIR_SIMULADOR) not in sys.path:
    sys.path.insert(0, str(DIR_SIMULADOR))
import simulador as sim  # noqa: E402

CLAVE_RNG = 1000                        # spawn_key del flujo de randomizacion; el simulador usa 0..4
CLAVE_RNG_ESPEJO = 1001                 # spawn_key del flujo de la geometria del espejo
CLAVE_RNG_CELULA = 1002                 # spawn_key del flujo de la celula
CLAVE_RNG_RATIO = 1003                  # spawn_key del flujo de ratio_reflejo (un uniforme por muestra)
CLAVE_RNG_PSF = 1004                    # spawn_key del flujo de la pupila de la muestra (siempre 5 uniformes)
CLAVE_RNG_VACIA = 1005                  # spawn_key del flujo de prob_sin_emisor (un uniforme, solo si > 0)
DESFASE_REINTENTO = 2 ** 40             # video_id del simulador en el intento k: idx + k * DESFASE_REINTENTO
CAMPOS_RESERVADOS = ("n_frames", "n_videos", "seed")
COLUMNAS_GT = sim.COLUMNAS_GT + ["snr"]
# campos de simulador.Config que definen el banco de PSF
CAMPOS_PSF = ("NA", "n_medio", "lambda_nm", "pixel_camara_um", "magnificacion", "mascara",
              "anillos_corkscrew", "amp_esferica", "M_pupila", "K_psf", "energia_max_recortada",
              "z_paso_nm", "blur_extra_px", "integrar_pixel", "z_rango_nm", "anillos_hacia_objetivo",
              "amp_astig", "angulo_astig_deg", "amp_coma", "angulo_coma_deg")
CAMPOS_PUPILA = ("amp_esferica", "amp_astig", "angulo_astig_deg", "amp_coma", "angulo_coma_deg")
COLUMNAS_GEOMETRIA = ["espejo_angulo_eje_deg", "espejo_orientacion_deg", "espejo_punto_x_px", "espejo_punto_y_px"]
COLUMNAS_CELULA = ["celula_diametro_um", "celula_altura_nm", "celula_centro_x_px", "celula_centro_y_px"]


def evaluable(gt):
    """Emisores que la red debe encontrar: dentro del FOV y, con celula, del
    rango axial de la red (en_rango_z). Los demas no son objetivo ni cuentan
    como falsos negativos."""
    return gt.en_fov & gt.en_rango_z if "en_rango_z" in gt else gt.en_fov


def config_simulador(cfg_datos, seed):
    """simulador.Config base de un split: un frame por muestra."""
    reservados = [c for c in CAMPOS_RESERVADOS if c in cfg_datos.simulador]
    if reservados:
        raise ValueError(f"datos.simulador no puede fijar {reservados}: los controla el dataset")
    cfg = sim.Config(**cfg_datos.simulador, n_frames=1, n_videos=1, seed=seed)
    if cfg_datos.fotones_dispersion is not None and cfg.fotones_rango[0] <= 0:
        raise ValueError("fotones_dispersion requiere fotones_rango > 0")
    if cfg.usar_celula and cfg.z_banco_nm is None:
        cfg = replace(cfg, z_banco_nm=z_banco_celula(cfg_datos, cfg))
    elif geometria_aleatoria(cfg_datos) and cfg.z_banco_nm is None:
        cfg = replace(cfg, z_banco_nm=z_banco_espejo(cfg_datos, cfg))
    return cfg


def z_banco_celula(cfg_datos, cfg_sim):
    """Rango z [nm] que cubre la celula y, con espejo, la celula virtual, para
    cualquier diametro, altura y angulo sorteables. Los emisores estan en
    z_c +- R; el centro virtual esta en z_c - 2 R sin(beta) (la celula toca el
    espejo). Todo es monotono en cada variable: basta con las esquinas."""
    Rs = np.array(cfg_datos.celula_diametro_rango_um or (cfg_sim.diametro_celula_um,) * 2) * 500.0
    zcs = np.array(cfg_datos.celula_altura_rango_nm or (cfg_sim.altura_celula_nm,) * 2)
    lo, hi = min(cfg_sim.z_rango_nm[0], zcs[0] - Rs[1]), max(cfg_sim.z_rango_nm[1], zcs[1] + Rs[1])
    if cfg_sim.usar_espejo:
        bs = np.radians(cfg_datos.espejo_angulo_eje_rango_deg or (cfg_sim.angulo_espejo_eje_deg,) * 2)
        zv = np.array([zc - 2 * R * np.sin(b) + s * R for zc in zcs for R in Rs for b in bs for s in (-1, 1)])
        lo, hi = min(lo, zv.min()), max(hi, zv.max())
    return float(lo), float(hi)


def geometria_aleatoria(cfg_datos):
    return (cfg_datos.espejo_angulo_eje_rango_deg is not None or cfg_datos.espejo_orientacion_aleatoria
            or cfg_datos.espejo_punto_aleatorio)


def z_banco_espejo(cfg_datos, cfg_sim):
    """Rango z [nm] que cubre los reflejos de cualquier geometria sorteable.
    Para un real a distancia d >= 0 del espejo, z' - z = -2 d sin(beta) (+z
    hacia el objetivo; con beta > 0 el reflejo queda mas lejos); sin es
    monotono en (-90, 90), asi que basta con los extremos del rango de beta.
    d <= dist_max_espejo_um, o (sin el) la diagonal de la caja de posiciones
    iniciales. Con un frame por muestra no hay browniano que saque a un emisor
    de ahi."""
    lo_a, hi_a = cfg_datos.espejo_angulo_eje_rango_deg or (cfg_sim.angulo_espejo_eje_deg,) * 2
    c = -np.sin(np.radians([lo_a, hi_a]))                       # (z' - z) / (2 d) en los extremos
    zlo, zhi = cfg_sim.z_rango_nm
    if cfg_sim.dist_max_espejo_um is not None:
        dmax = cfg_sim.dist_max_espejo_um * 1000.0
    else:
        lado = np.array([cfg_sim.W, cfg_sim.H]) + 1 + 2 * cfg_sim.margen_px
        dmax = float(np.sqrt(np.sum((lado * cfg_sim.pixel_nm) ** 2) + (zhi - zlo) ** 2))
    return (float(zlo + 2 * dmax * min(0.0, c.min())), float(zhi + 2 * dmax * max(0.0, c.max())))


def banco_compatible(banco, cfg_sim):
    """True si el banco se construyo con la misma optica y PSF que cfg_sim (y los mismos planos z)."""
    return (all(getattr(banco.cfg, c) == getattr(cfg_sim, c) for c in CAMPOS_PSF)
            and np.array_equal(banco.z_grid, sim.rejilla_z(cfg_sim)))


def _sorteos(cfg_sim, idx):
    """Los uniformes de la randomizacion extra de la muestra idx: fotones,
    fondo, ruido de lectura y rango completo. Siempre son los mismos 4, asi
    activar una opcion no cambia las demas; el de prob_rango_completo va al
    final para que las muestras de antes de agregarlo no cambien."""
    rng = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG)))
    u_fot, u_fondo, u_ruido = rng.uniform(size=3)
    return u_fot, u_fondo, u_ruido, rng.uniform()


def usa_rango_completo(cfg_datos, cfg_sim, idx):
    """True si la muestra idx usa todo fotones_rango: sin fotones_dispersion, o
    por sorteo con prob_rango_completo."""
    return cfg_datos.fotones_dispersion is None or _sorteos(cfg_sim, idx)[3] < cfg_datos.prob_rango_completo


def geometria_muestra(cfg_datos, cfg_sim, idx, intento=0):
    """Campos del espejo de la muestra idx (intento k): los de cfg_sim, salvo los
    que se sortean. Siempre consume 4 uniformes de su flujo, asi activar una
    opcion no cambia las demas.

    Con espejo_linea_rango_fov = (lo, hi), la interseccion del espejo con el
    plano focal es la recta perpendicular a m a distancia u h del centro c del
    FOV, del lado opuesto a m (el centro queda del lado de la muestra): u
    uniforme en [lo, hi], h = W/2 |cos phi| + H/2 |sin phi| el semiancho del FOV
    [-0.5, W - 0.5) x [-0.5, H - 0.5) proyectado sobre m (u = 1: la recta toca
    el borde). espejo_punto_px es el punto de esa recta en el plano de
    referencia z_ref_espejo_nm, corrido en m segun Espejo.punto_en_z_nm."""
    rng = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG_ESPEJO, intento)))
    u_a, u_f, (u_x, u_y) = rng.uniform(), rng.uniform(), rng.uniform(size=2)
    g = dict(angulo_espejo_eje_deg=cfg_sim.angulo_espejo_eje_deg, orientacion_espejo_deg=cfg_sim.orientacion_espejo_deg,
             espejo_punto_px=cfg_sim.espejo_punto_px)
    if cfg_datos.espejo_angulo_eje_rango_deg is not None:
        lo, hi = cfg_datos.espejo_angulo_eje_rango_deg
        g["angulo_espejo_eje_deg"] = float(lo + u_a * (hi - lo))
    if cfg_datos.espejo_orientacion_aleatoria:
        g["orientacion_espejo_deg"] = float(360.0 * u_f)
    if cfg_datos.espejo_punto_aleatorio and cfg_datos.espejo_linea_rango_fov is None:
        g["espejo_punto_px"] = (float(-0.5 + u_x * cfg_sim.W), float(-0.5 + u_y * cfg_sim.H))
    elif cfg_datos.espejo_punto_aleatorio:
        lo, hi = cfg_datos.espejo_linea_rango_fov
        f = np.radians(g["orientacion_espejo_deg"])
        m = np.array([np.cos(f), np.sin(f)])
        c = np.array([(cfg_sim.W - 1) / 2, (cfg_sim.H - 1) / 2])
        h = cfg_sim.W / 2 * abs(m[0]) + cfg_sim.H / 2 * abs(m[1])
        q = c - (lo + u_x * (hi - lo)) * h * m                    # punto de la recta en el plano focal [px]
        s = (-(0.0 - cfg_sim.z_ref_espejo_nm) * np.tan(np.radians(g["angulo_espejo_eje_deg"]))
             / cfg_sim.pixel_nm)                                 # corrimiento en m de z_ref a z = 0 (punto_en_z_nm)
        g["espejo_punto_px"] = tuple(float(v) for v in q - s * m)
    return g


def config_geometria(cfg_sim, fila):
    """cfg_sim con la geometria del espejo de una fila de meta / muestras.csv (COLUMNAS_GEOMETRIA)."""
    return replace(cfg_sim, angulo_espejo_eje_deg=float(fila["espejo_angulo_eje_deg"]),
                   orientacion_espejo_deg=float(fila["espejo_orientacion_deg"]),
                   espejo_punto_px=(float(fila["espejo_punto_x_px"]), float(fila["espejo_punto_y_px"])))


def escala_distancia(cfg_datos, cfg_sim_entreno):
    """Longitud [px] que normaliza el canal de distancia: escala_distancia_px o max(H, W) de entrenamiento."""
    return cfg_datos.escala_distancia_px or float(max(cfg_sim_entreno.H, cfg_sim_entreno.W))


def mapa_distancia_espejo(cfg_sim, H, W, escala_px):
    """(H, W) float32: distancia lateral con signo [px] de cada centro de pixel
    (x = j, y = i) a la interseccion del espejo de cfg_sim con el plano focal
    (z = 0), positiva del lado de la muestra, dividida por escala_px."""
    e = sim.Espejo(cfg_sim)
    q = e.punto_en_z_nm(0.0)[:2] / e.pixel_nm                     # punto de la linea en el plano focal [px]
    yy, xx = np.mgrid[0:H, 0:W]
    d = (xx - q[0]) * e.m[0] + (yy - q[1]) * e.m[1]
    return (d / escala_px).astype(np.float32)


def celula_muestra(cfg_datos, cfg_sim, idx, geometria, intento=0):
    """Campos de la celula de la muestra idx (intento k), con su propio flujo:
    siempre 4 uniformes (diametro, altura, desplazamiento x, y). Con
    celula_contacto_centrado, el punto donde la celula toca el espejo queda en
    el centro del FOV (+- celula_desplazamiento_px): el contacto esta a altura
    z_c - R sin(beta); la linea del espejo pasa por el (espejo_punto_px es su
    punto a la altura z_ref, corrido -(z_ref - z_q) tan(beta) en m) y el centro
    de la celula esta R cos(beta) mas alla en m."""
    rng = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG_CELULA, intento)))
    u_d, u_h, u_x, u_y = rng.uniform(size=4)
    c = dict(diametro_celula_um=cfg_sim.diametro_celula_um, altura_celula_nm=cfg_sim.altura_celula_nm)
    if cfg_datos.celula_diametro_rango_um is not None:
        lo, hi = cfg_datos.celula_diametro_rango_um
        c["diametro_celula_um"] = float(lo + u_d * (hi - lo))
    if cfg_datos.celula_altura_rango_nm is not None:
        lo, hi = cfg_datos.celula_altura_rango_nm
        c["altura_celula_nm"] = float(lo + u_h * (hi - lo))
    if cfg_datos.celula_contacto_centrado:
        px, R = cfg_sim.pixel_nm, c["diametro_celula_um"] * 500.0
        b = np.radians(geometria.get("angulo_espejo_eje_deg", cfg_sim.angulo_espejo_eje_deg))
        f = np.radians(geometria.get("orientacion_espejo_deg", cfg_sim.orientacion_espejo_deg))
        m = np.array([np.cos(f), np.sin(f)])
        dz = cfg_datos.celula_desplazamiento_px
        Q = (np.array([(cfg_sim.W - 1) / 2, (cfg_sim.H - 1) / 2]) + dz * (2 * np.array([u_x, u_y]) - 1)) * px
        z_q = c["altura_celula_nm"] - R * np.sin(b)
        p0 = Q - (cfg_sim.z_ref_espejo_nm - z_q) * np.tan(b) * m
        c["celula_centro_px"] = tuple(float(v) for v in (Q + R * np.cos(b) * m) / px)
        c["espejo_punto_px"] = tuple(float(v) for v in p0 / px)
    return c


def pupila_muestra(cfg_datos, cfg_sim, idx):
    """Campos de la pupila de la muestra idx (amp_esferica y aberraciones), con
    su propio flujo: siempre 5 uniformes (esferica, magnitud y angulo del
    astigmatismo, magnitud y angulo de la coma), asi activar un rango no cambia
    los demas sorteos. Solo devuelve los campos con rango."""
    rng = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG_PSF)))
    u_e, u_a, u_ta, u_c, u_tc = rng.uniform(size=5)
    p = {}
    if cfg_datos.psf_amp_esferica_rango is not None:
        lo, hi = cfg_datos.psf_amp_esferica_rango
        p["amp_esferica"] = float(lo + u_e * (hi - lo))
    if cfg_datos.psf_astig_rango is not None:
        lo, hi = cfg_datos.psf_astig_rango
        p.update(amp_astig=float(lo + u_a * (hi - lo)), angulo_astig_deg=float(180.0 * u_ta))
    if cfg_datos.psf_coma_rango is not None:
        lo, hi = cfg_datos.psf_coma_rango
        p.update(amp_coma=float(lo + u_c * (hi - lo)), angulo_coma_deg=float(360.0 * u_tc))
    return p


def config_muestra(cfg_datos, cfg_sim, idx, intento=0):
    """simulador.Config de la muestra idx, con la randomizacion extra (y, con
    espejo, la geometria del intento; con celula, la celula)."""
    u_fot, u_fondo, u_ruido, _ = _sorteos(cfg_sim, idx)
    cambios = geometria_muestra(cfg_datos, cfg_sim, idx, intento) if cfg_sim.usar_espejo else {}
    if cfg_sim.usar_celula:
        cambios.update(celula_muestra(cfg_datos, cfg_sim, idx, cambios, intento))
    if cfg_datos.ratio_reflejo_rango is not None:              # su propio flujo: no cambia los demas sorteos
        u = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG_RATIO))).uniform()
        lo, hi = cfg_datos.ratio_reflejo_rango
        cambios["ratio_reflejo"] = float(lo + u * (hi - lo))
    if cfg_datos.prob_sin_emisor > 0:                          # su propio flujo: no cambia los demas sorteos
        u = np.random.default_rng(np.random.SeedSequence(cfg_sim.seed, spawn_key=(idx, CLAVE_RNG_VACIA))).uniform()
        if u < cfg_datos.prob_sin_emisor:
            cambios["n_emisores_rango"] = (0, 0)
    if cfg_datos.psf_aleatoria:                                # su propio flujo; no depende del intento
        cambios.update(pupila_muestra(cfg_datos, cfg_sim, idx))
    d = cfg_datos.fotones_dispersion
    if not usa_rango_completo(cfg_datos, cfg_sim, idx):
        Nmin, Nmax = cfg_sim.fotones_rango
        lo, hi = np.log(Nmin), np.log(Nmax)
        c, w = lo + u_fot * (hi - lo), np.log(d) / 2          # centro log-uniforme y semiancho
        cambios["fotones_rango"] = (max(Nmin, float(np.exp(c - w))), min(Nmax, float(np.exp(c + w))))
    if u_fondo < cfg_datos.prob_fondo_uniforme:
        cambios["fondo_no_uniforme"] = False
    if cfg_datos.read_noise_rango is not None:
        rlo, rhi = cfg_datos.read_noise_rango
        cambios["read_noise"] = float(rlo + u_ruido * (rhi - rlo))
    return replace(cfg_sim, **cambios)


def snr_emisores(cfg, banco, gt, fondo):
    """SNR del pixel pico de cada emisor, como simulador.snr_pico (emisor
    centrado en un pixel): senal = N p_max(z), snr = senal / sqrt(senal + b +
    var_lectura), con b el fondo en el pixel del emisor (el mas cercano dentro
    de la imagen). p_max es el de la PSF sin recorte; con la pupila sorteada
    por muestra, el de la pupila de la muestra (PSF directa)."""
    if len(gt) == 0:
        return np.zeros(0)
    if sim.pupila_del_banco(cfg, banco):
        p_max = np.array([banco.psf_en_z(z).max() for z in gt.z_nm])
    else:
        psf = sim.PSFRecortada(cfg, banco.K, recortar=False)
        p_max = np.array([psf.psf(z).max() for z in gt.z_nm])
    i = np.clip(np.round(gt.y_px.to_numpy()).astype(int), 0, cfg.H - 1)
    j = np.clip(np.round(gt.x_px.to_numpy()).astype(int), 0, cfg.W - 1)
    senal = gt.photons.to_numpy() * p_max
    return senal / np.sqrt(senal + fondo[i, j] + sim._var_lectura_e2(cfg))


PASO_TABLA_PMAX_NM = 20.0               # paso en z' de la tabla de p_max del reflejo (el del Paso 0)
_TABLAS_PMAX = {}


def _clave_tabla_pmax(cfg, banco):
    return (tuple(getattr(cfg, c) for c in CAMPOS_PSF) + (cfg.angulo_espejo_eje_deg, cfg.recorte_pupila_reflejo,
                                                          cfg.z_banco_nm, int(banco.K)))


def tabla_pmax_reflejo(cfg, banco):
    """(z', p_max): pico de la PSF del reflejo (centrada en un pixel) en una
    rejilla de z' cada PASO_TABLA_PMAX_NM, en nodos multiplos del paso que
    cubren el banco de cfg. Con recorte_pupila_reflejo, la PSF recortada exacta
    (PSFRecortada, suma la fraccion de pupila) a orientacion 0: p_max casi no
    depende de phi (<= 0.6 % a 45 grados, Paso 0); sin recorte, la del banco (o
    la directa si la pupila de cfg no es la del banco), como dibuja el
    simulador. Una tabla por (optica, beta, banco), en cache del proceso."""
    clave = _clave_tabla_pmax(cfg, banco)
    if clave not in _TABLAS_PMAX:
        zb = sim.rejilla_z(cfg)
        paso = PASO_TABLA_PMAX_NM
        tz = np.arange(np.floor(zb.min() / paso) * paso, np.ceil(zb.max() / paso) * paso + paso / 2, paso)
        if cfg.recorte_pupila_reflejo:
            psf = sim.PSFRecortada(replace(cfg, orientacion_espejo_deg=0.0), banco.K)
            tp = np.array([psf.psf(z).max() for z in tz])
        elif sim.pupila_del_banco(cfg, banco):
            tp = np.array([banco.psf_en_z(z).max() for z in tz])
        else:
            psf = sim.PSFRecortada(cfg, banco.K, recortar=False)
            tp = np.array([psf.psf(z).max() for z in tz])
        _TABLAS_PMAX[clave] = (tz, tp)
    return _TABLAS_PMAX[clave]


def snr_reflejos(cfg, banco, gt, fondo):
    """SNR del pixel pico de cada reflejo (NaN si no esta en el FOV), como
    snr_emisores pero con photons_reflejo, z' y la PSF del reflejo
    (tabla_pmax_reflejo); b es el fondo en el pixel del reflejo."""
    snr = np.full(len(gt), np.nan)
    m = gt.reflejo_en_fov.to_numpy(bool)
    if not m.any():
        return snr
    tz, tp = tabla_pmax_reflejo(cfg, banco)
    g = gt[m]
    p_max = np.interp(g.z_reflejo_nm.to_numpy(), tz, tp)
    i = np.clip(np.round(g.y_reflejo_px.to_numpy()).astype(int), 0, cfg.H - 1)
    j = np.clip(np.round(g.x_reflejo_px.to_numpy()).astype(int), 0, cfg.W - 1)
    senal = g.photons_reflejo.to_numpy() * p_max
    snr[m] = senal / np.sqrt(senal + fondo[i, j] + sim._var_lectura_e2(cfg))
    return snr


def reflejos_objetivo(cfg_datos, gt):
    """Mascara de los reflejos objetivo de P2: en el FOV y, con visibilidad
    snr, visibles (gt de generar_muestra con datos.reflejos)."""
    m = gt.reflejo_en_fov.to_numpy(bool)
    return m & gt.reflejo_visible.to_numpy(bool) if cfg_datos.reflejos_visibilidad == "snr" else m


def generar_muestra(cfg_datos, cfg_sim, banco, idx):
    """Muestra idx del split de semilla cfg_sim.seed.

    Devuelve
        imagen : (C, H, W) uint16 en ADU
        gt     : DataFrame con COLUMNAS_GT (video_id = idx, frame = 0); incluye
                 los emisores fuera del FOV, con en_fov = False
        meta   : dict con la randomizacion de la muestra"""
    if cfg_datos.canales != 1:
        raise NotImplementedError("C > 1 (biplano) queda pendiente del simulador biplano")
    intentos = cfg_datos.max_reintentos_espejo + 1 if cfg_sim.usar_espejo else 1
    for intento in range(intentos):
        cfg_m = config_muestra(cfg_datos, cfg_sim, idx, intento)
        video, gt, extra = sim.generar_video(cfg_m, banco, idx + intento * DESFASE_REINTENTO, extra=True)
        if not cfg_sim.usar_espejo or gt.reflejo_en_banco.all():
            break
    else:
        raise RuntimeError(f"muestra {idx}: quedan reflejos fuera del banco tras {intentos} intentos; "
                           "amplia datos.simulador.z_banco_nm")
    gt["video_id"] = idx
    gt["snr"] = snr_emisores(cfg_m, banco, gt, extra["fondo"])
    if cfg_datos.reflejos:
        gt["snr_reflejo"] = snr_reflejos(cfg_m, banco, gt, extra["fondo"])
        gt["reflejo_visible"] = gt.reflejo_en_fov & (gt.snr_reflejo >= cfg_datos.reflejos_snr_min)
    meta = dict(video_id=idx, n_emisores=int(evaluable(gt).sum()),
                fotones_min=cfg_m.fotones_rango[0], fotones_max=cfg_m.fotones_rango[1],
                rango_completo=bool(usa_rango_completo(cfg_datos, cfg_sim, idx)),
                fondo_medio=float(extra["fondo"].mean()), fondo_no_uniforme=cfg_m.fondo_no_uniforme,
                read_noise=cfg_m.read_noise)
    if cfg_sim.usar_espejo:
        meta.update(espejo_angulo_eje_deg=cfg_m.angulo_espejo_eje_deg, espejo_orientacion_deg=cfg_m.orientacion_espejo_deg,
                    espejo_punto_x_px=cfg_m.espejo_punto_px[0], espejo_punto_y_px=cfg_m.espejo_punto_px[1],
                    reintentos=intento, n_reflejos_en_fov=int(gt.reflejo_en_fov.sum()),
                    ratio_reflejo=cfg_m.ratio_reflejo)
    if cfg_datos.psf_aleatoria:
        meta.update({c: getattr(cfg_m, c) for c in CAMPOS_PUPILA})
    if cfg_datos.reflejos:
        meta["n_reflejos_objetivo"] = int(reflejos_objetivo(cfg_datos, gt).sum())
    if "fondo_celula" in extra:
        meta["fondo_celula"] = extra["fondo_celula"]
    if cfg_sim.usar_celula:
        meta.update(celula_diametro_um=cfg_m.diametro_celula_um, celula_altura_nm=cfg_m.altura_celula_nm,
                    celula_centro_x_px=cfg_m.celula_centro_px[0], celula_centro_y_px=cfg_m.celula_centro_px[1],
                    n_fuera_rango_z=int((gt.en_fov & ~gt.en_rango_z).sum()))
    return video, gt, meta                                       # video (T = 1, H, W) = (C = 1, H, W)
