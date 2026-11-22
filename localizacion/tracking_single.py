"""
Seguimiento de UNA particula (modo single) a partir de localizaciones por cuadro (A45, P3
fijo o cualquier fuente con x_px, y_px, z_nm, conf). No usa GT. El tracking de multiples
particulas (tracking_3d.rastrear) no cambia; este modulo es otro modo, para secuencias con
un unico emisor real (y su reflejo) entre muchas detecciones espurias (Yeast6_1).

Saber que N = 1 no resuelve la localizacion: hay que ELEGIR, en cada cuadro, cual de las
detecciones es el emisor (o ninguna). Aqui se elige la trayectoria completa de una vez, con
una asociacion temporal global (programacion dinamica exacta sobre un grafo aciclico),
no cuadro a cuadro ni quedandose con la pista mas larga o la deteccion mas confiable.

Modelo (un emisor siempre presente; cada deteccion es el emisor o es espuria):
    estado del cuadro t   una deteccion j del cuadro (el emisor detectado por j) o ninguna
                          (no detectado o descartado); la trayectoria puede saltar cuadros
    deteccion             P_D por cuadro; las demas detecciones son espurias, uniformes en el
                          volumen A x Z (A = area del FOV, Z = rango de z) con n_c por cuadro
    movimiento            browniano entre detecciones aceptadas separadas g cuadros: por eje
                          N(0, 2 sigma_e^2 + g paso^2) (como tracking_3d: dos errores de
                          localizacion independientes), compuerta lateral chi2_xy < r_chi_xy^2;
                          en z una mezcla robusta (1 - eps_z) N + eps_z / Z (eps_z = fraccion
                          de saltos de z incompatibles, estimada), o solo lateral (usar_z False)
    evidencia por deteccion  l_j = log razon de verosimilitud "emisor / espuria" de rasgos que
                          no son la posicion: brillo (conf) y espejo (abajo), sumados (Bayes
                          ingenuo), cada uno acotado a +-L_MAX
    puntaje de un camino  log P(datos | camino) - log P(datos | todo espurio):
                          por cuadro aceptado  log P_D - log lambda + log f(x_j | x_i, g) + l_j
                          por cuadro sin aceptar  log(1 - P_D)
                          (lambda = n_c / (A Z); el primer punto usa el prior f0: uniforme, o
                          gaussiano alrededor de la ROI, propagado con la difusion)
    Viterbi               el camino de puntaje maximo (exacto; el camino vacio compite)
    forward-backward      la probabilidad posterior de cada deteccion de ser el emisor
                          (suma sobre todos los caminos); en el cuadro t, P_loc = suma de las
                          posteriores de las detecciones a <= radio_ambiguedad_nm (lateral) de
                          la elegida por Viterbi (los duplicados de un mismo emisor no son
                          ambiguedad; ~ el FWHM de la PSF); si P_loc < umbral_posterior el
                          cuadro queda como hueco "ambiguo" (mejor un hueco que un emisor falso)

Dos pases (EM duro, todo con los datos de la propia secuencia, sin GT):
    pase 1  solo cinematica lateral (sin brillo, sin espejo, sin z), P_D y n_c iniciales
    pase 2  con lo estimado sobre el camino del pase 1 (S = sus detecciones, C = las demas):
            P_D = |S| / cuadros entre su primera y ultima deteccion, n_c = |C| / T, eps_z = fraccion
            de pasos consecutivos de S con |dz| > 3 sigma, y las razones de verosimilitud del
            brillo y del espejo (densidades de log conf de S y de C; frecuencias de los rasgos
            del espejo en S y en C). Si un rasgo no distingue S de C en la secuencia, su razon
            queda ~ 0 por si sola (p. ej. un reflejo debil o una conf saturada).
    reinicios  el pase 1 puede seguir a otra cosa (p. ej. una pista espuria persistente mas suave
            que el emisor); entonces lo estimado sobre el refuerza ese error (la evidencia del espejo
            queda en 0 por su restriccion de signo). Por eso el pase 2 se corre desde n_inicios
            caminos iniciales: el del pase 1 y los mejores que evitan a los anteriores (con la
            cinematica del pase 1), cada uno con lo suyo estimado, y se queda con el de mayor puntaje
            (EM duro con reinicios; margen_inicios = diferencia entre los dos mejores).
    margen  puntaje del mejor camino menos el del mejor camino que no pasa por las detecciones
            del elegido (a <= radio_ambiguedad_nm): un margen chico = inicializacion ambigua
            (dar una ROI). Se reporta, no se usa para decidir.

Evidencia del espejo (rasgos_espejo; opcional y modular). Con m = (cos phi, sin phi) (linea ->
muestra) y t la direccion de la linea (tracking/espejo.py), el reflejo de un emisor tiene la
misma t y una s menor (s' < s, siempre del lado del espejo), y nunca es mas brillante que el
(ratio_reflejo <= 1 y el recorte de pupila le quita luz). Sobre manchas clasicas
(tracking/reflejos.py, las mismas para A45 y P3), para cada deteccion j:
    a_j  hay una mancha k con |t_j - t_k| < k_t sigma_t y L_min < s_j - s_k < L_max  (su reflejo posible)
    b_j  hay una mancha k con |t_j - t_k| < k_t sigma_t, L_min < s_k - s_j < L_max y al menos tan
         brillante como la mancha propia de j (j parece el REFLEJO de otra cosa)
Solo usa diferencias de s y t, asi que depende de phi pero NO de la linea p0, de beta ni de la
z de la red (supuestos no validados en Yeast6_1; la z de la red es inconsistente alli). La
razon de a se estima (S frente a C) pero solo puede favorecer al emisor; b resta una cantidad
fija log(eps_reflejo) (fisica: el emisor no es el reflejo de otro mas brillante). Asi, si el
pase 1 siguio al reflejo, la evidencia del espejo no lo refuerza (razon_espejo).

Unidades y convenciones: las de tracking_3d (x_px, y_px en px con el pixel (fila i, col j)
centrado en (x = j, y = i), z_nm en nm, +z hacia el objetivo; distancias internas en nm).
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from tracking_3d import _modulo_tracking, coordenadas_nm

espejo = _modulo_tracking("espejo")

ESTADOS = ("aceptado", "ambiguo", "sin_asignar", "sin_detecciones")
L_MAX = 4.0                 # cota de cada log razon de verosimilitud de la evidencia (nats)
N_MIN_EM = 5                # detecciones minimas en S y en C para estimar un rasgo
COLUMNAS_CUADROS = ["secuencia", "frame", "estado", "det_id", "x_px", "y_px", "z_nm", "conf", "posterior",
                    "posterior_det", "n_detecciones"]


@dataclass
class ParametrosSingle:
    """Parametros del modo single (distancias en nm)."""
    sigma_loc_nm: tuple = (35.0, 35.0, 75.0)  # error de localizacion por eje x, y, z
    paso_nm: float = 200.0                    # rms por eje del paso entre cuadros consecutivos (sqrt(2 D dt))
    r_chi_xy: float = 4.29                    # compuerta lateral: sqrt(chi2_2(0.9999))
    max_gap: int = 30                         # cuadros seguidos sin aceptar entre dos detecciones del camino
    p_det: float = 0.9                        # P_D del pase 1 (el pase 2 la estima)
    n_c_min: float = 0.05                     # piso de espurias por cuadro
    z_rango_nm: tuple = (-2500.0, 2500.0)     # Z: densidad uniforme de z (rango axial de la red)
    umbral_posterior: float = 0.5             # P_loc minima para aceptar el cuadro
    radio_ambiguedad_nm: float = 250.0        # detecciones del mismo emisor (~ FWHM de la PSF)
    usar_z: bool = True                       # z en la asociacion (mezcla robusta con eps_z estimado)
    usar_brillo: bool = True
    usar_espejo: bool = True                  # solo si se dan los rasgos del espejo
    em: bool = True                           # pase 2 con lo estimado
    n_inicios: int = 4                        # reinicios del EM duro (caminos iniciales disjuntos del pase 1)
    roi_sigma_nm: float = None                # sd del prior de la ROI; None = el radio de la ROI
    # evidencia del espejo
    eps_reflejo: float = 0.05                 # P(b | emisor real)
    sigma_t_espejo_nm: float = 150.0          # tolerancia en t (incertidumbre de phi y de la PSF)
    k_t_espejo: float = 3.0
    L_min_espejo_nm: float = 200.0            # separacion minima real - reflejo (excluye la mancha propia)
    L_max_espejo_nm: float = 9000.0           # maxima: 2 d cos(beta) con d <= diametro de la celula
    r_propia_px: float = 1.5                  # mancha propia de una deteccion
    snr_min_manchas: float = 4.5              # corte de las manchas clasicas (el de la union de P3)

    def __post_init__(self):
        self.sigma_loc_nm = tuple(float(s) for s in self.sigma_loc_nm)
        self.z_rango_nm = tuple(float(z) for z in self.z_rango_nm)
        if len(self.sigma_loc_nm) != 3 or min(self.sigma_loc_nm) <= 0:
            raise ValueError("sigma_loc_nm: tres valores positivos (x, y, z)")
        if not self.paso_nm >= 0 or not self.r_chi_xy > 0 or self.max_gap < 0:
            raise ValueError("se requiere paso_nm >= 0, r_chi_xy > 0 y max_gap >= 0")
        if not 0 < self.p_det < 1 or not self.n_c_min > 0:
            raise ValueError("p_det en (0, 1) y n_c_min > 0")
        if not 0 <= self.umbral_posterior <= 1 or not self.radio_ambiguedad_nm >= 0:
            raise ValueError("umbral_posterior en [0, 1] y radio_ambiguedad_nm >= 0")
        if not self.z_rango_nm[1] > self.z_rango_nm[0]:
            raise ValueError("z_rango_nm: (min, max) con max > min")
        if not 0 < self.eps_reflejo < 1:
            raise ValueError("eps_reflejo en (0, 1)")
        if self.n_inicios < 1:
            raise ValueError("n_inicios >= 1")

    def a_dict(self):
        d = asdict(self)
        d["sigma_loc_nm"] = list(self.sigma_loc_nm)
        d["z_rango_nm"] = list(self.z_rango_nm)
        return d


# ----------------------------------------------------------------------------
# evidencia por deteccion (sin GT)
# ----------------------------------------------------------------------------

def rasgos_espejo(frames, x_px, y_px, manchas, phi_deg, pixel_nm, p=None):
    """(a, b, fotones_propios) por deteccion de UNA secuencia (ver el docstring del modulo).
    manchas: DataFrame con frame, x_px, y_px, fotones, snr (detector clasico, en la misma
    ventana). Solo depende de phi (diferencias de s y t)."""
    p = p or ParametrosSingle()
    frames = np.asarray(frames, int)
    n = len(frames)
    a, b, f_prop = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
    if n == 0 or manchas is None or len(manchas) == 0:
        return a, b, f_prop
    m = manchas[manchas.snr >= p.snr_min_manchas]
    sd, td = espejo.coordenadas_espejo(x_px, y_px, pixel_nm, phi_deg, (0.0, 0.0))
    sm, tm = espejo.coordenadas_espejo(m.x_px.to_numpy(float), m.y_px.to_numpy(float), pixel_nm, phi_deg, (0.0, 0.0))
    fm, fr_m = m.fotones.to_numpy(float), m.frame.to_numpy(int)
    xd, yd = np.asarray(x_px, float), np.asarray(y_px, float)
    xm, ym = m.x_px.to_numpy(float), m.y_px.to_numpy(float)
    tol = p.k_t_espejo * p.sigma_t_espejo_nm
    for t in np.unique(frames):
        i = np.flatnonzero(frames == t)
        k = np.flatnonzero(fr_m == t)
        if not len(k):
            continue
        d_lat = np.hypot(xd[i, None] - xm[None, k], yd[i, None] - ym[None, k])
        propia = d_lat <= p.r_propia_px
        f_prop[i] = np.where(propia, fm[None, k], 0.0).max(1)
        ds = sd[i, None] - sm[None, k]
        en_t = np.abs(td[i, None] - tm[None, k]) < tol
        a[i] = (en_t & (ds > p.L_min_espejo_nm) & (ds < p.L_max_espejo_nm)).any(1)
        b[i] = (en_t & (-ds > p.L_min_espejo_nm) & (-ds < p.L_max_espejo_nm) & (fm[None, k] >= f_prop[i, None])).any(1)
    return a, b, f_prop


def _kde_log(v, x, h):
    """log densidad KDE gaussiana de las muestras v evaluada en x."""
    u = (x[:, None] - v[None, :]) / h
    return np.log(np.exp(-0.5 * u ** 2).sum(1) / (len(v) * h * np.sqrt(2 * np.pi)) + 1e-300)


def razon_brillo(conf, S, C):
    """log razon de verosimilitud del brillo por deteccion: densidades (KDE de log conf, con un
    10 % uniforme en el rango observado como piso) de S (emisor) y de C (espurias). 0 si alguna
    tiene menos de N_MIN_EM detecciones."""
    y = np.log(np.maximum(np.asarray(conf, float), 1e-6))
    if S.sum() < N_MIN_EM or C.sum() < N_MIN_EM:
        return np.zeros(len(y))
    rango = max(y.max() - y.min(), 1e-3)
    out = []
    for g in (S, C):
        v = y[g]
        h = max(1.06 * v.std() * len(v) ** -0.2, 0.05 * rango)       # Silverman con piso
        out.append(np.logaddexp(np.log(0.9) + _kde_log(v, y, h), np.log(0.1 / rango)))
    return np.clip(out[0] - out[1], -L_MAX, L_MAX)


def _frac(k, n):
    return (k + 1.0) / (n + 2.0)                       # Laplace


def razon_espejo(a, b, S, C, eps_reflejo):
    """log razon de verosimilitud de los rasgos del espejo, con el signo que fija la fisica:
        a  frecuencias estimadas en S (emisor) y C (espurias), restringidas a favorecer al
           emisor (tener un reflejo posible no puede hacer menos probable ser el emisor); si la
           estimacion sale al reves (p. ej. el pase 1 siguio al reflejo) a no aporta (0)
        b  penalizacion fija log(eps_reflejo) a quien parece el reflejo de una mancha al menos
           tan brillante del lado opuesto al espejo (P(b | emisor) = eps_reflejo, P(b | otra) ~ 1,
           conservador); 0 si no lo parece
    0 en a sin datos suficientes (N_MIN_EM en S y en C)."""
    n = len(a)
    l = np.where(b, np.log(eps_reflejo), 0.0)
    if S.sum() >= N_MIN_EM and C.sum() >= N_MIN_EM:
        pa_s, pa_c = _frac(a[S].sum(), S.sum()), _frac(a[C].sum(), C.sum())
        if pa_s > pa_c:
            l = l + np.where(a, np.log(pa_s / pa_c), np.log((1 - pa_s) / (1 - pa_c)))
    return np.clip(l, -L_MAX, L_MAX) if n else l


# ----------------------------------------------------------------------------
# cadena: Viterbi y forward-backward sobre el grafo de detecciones
# ----------------------------------------------------------------------------

def _aristas(fr, pos, p, eps_z, p_det):
    """Aristas i -> j (fr_j - fr_i en 1 .. max_gap + 1, compuerta lateral) con su log peso
    (cuadros saltados + transicion). Nodos ordenados por cuadro."""
    n = len(fr)
    G = p.max_gap + 1
    lo = np.searchsorted(fr, fr, "right")
    hi = np.searchsorted(fr, fr + G, "right")
    cnt = hi - lo
    src = np.repeat(np.arange(n), cnt)
    off = np.repeat(np.cumsum(cnt) - cnt, cnt)
    dst = np.repeat(lo, cnt) + np.arange(cnt.sum()) - off
    g = (fr[dst] - fr[src]).astype(float)
    s2 = 2 * np.asarray(p.sigma_loc_nm) ** 2
    q = g * p.paso_nm ** 2
    d = pos[dst] - pos[src]
    s2x, s2y, s2z = s2[0] + q, s2[1] + q, s2[2] + q
    chi = d[:, 0] ** 2 / s2x + d[:, 1] ** 2 / s2y
    ok = chi < p.r_chi_xy ** 2
    src, dst, g, chi, s2x, s2y, s2z, dz = src[ok], dst[ok], g[ok], chi[ok], s2x[ok], s2y[ok], s2z[ok], d[ok, 2]
    w = -np.log(2 * np.pi) - 0.5 * np.log(s2x * s2y) - 0.5 * chi
    Z = p.z_rango_nm[1] - p.z_rango_nm[0]
    if eps_z < 1:
        lz = -0.5 * np.log(2 * np.pi * s2z) - 0.5 * dz ** 2 / s2z
        w += np.logaddexp(np.log1p(-eps_z) + lz, np.log(eps_z) - np.log(Z)) if eps_z > 0 else lz
    else:
        w += -np.log(Z)
    w += (g - 1) * np.log1p(-p_det)
    return src, dst, w


def _cadena(fr, pos, e, T, p, eps_z, p_det, log_f0, vetado=None):
    """Viterbi + forward-backward. e: (n,) emision (log P_D - log lambda + l_j); log_f0: (n,)
    prior del primer punto. vetado: (n,) bool, nodos excluidos. Devuelve dict con camino
    (indices de nodos), puntaje, logZ, posterior (n,)."""
    n = len(fr)
    l1m = np.log1p(-p_det)
    e = np.where(vetado, -np.inf, e) if vetado is not None else e
    src, dst, w = _aristas(fr, pos, p, eps_z, p_det)
    if vetado is not None:
        k = ~vetado[src] & ~vetado[dst]
        src, dst, w = src[k], dst[k], w[k]
    ini = fr * l1m + log_f0
    fin = (T - 1 - fr) * l1m
    nulo = T * l1m
    V = np.full(n, -np.inf)
    A = np.full(n, -np.inf)
    pred = -np.ones(n, int)
    o = np.argsort(dst, kind="stable")
    src_d, dst_d, w_d = src[o], dst[o], w[o]
    cortes = np.searchsorted(fr, np.unique(fr))
    limites = np.r_[cortes, n]
    for a, b in zip(limites[:-1], limites[1:]):              # cuadros en orden creciente
        i0, i1 = np.searchsorted(dst_d, a), np.searchsorted(dst_d, b)
        s_, d_, w_ = src_d[i0:i1], dst_d[i0:i1] - a, w_d[i0:i1]
        mv = ini[a:b].copy()
        ma = ini[a:b].copy()
        if len(s_):
            vv = V[s_] + w_
            o2 = np.lexsort((-vv, d_))                       # por destino, mejor primero
            d_o = d_[o2]
            prim = np.r_[True, d_o[1:] != d_o[:-1]]
            dd, mejor, fuente = d_o[prim], vv[o2][prim], s_[o2][prim]
            gana = mejor > mv[dd]                            # empate con el inicio: empieza aqui
            pred[a + dd[gana]] = fuente[gana]
            mv[dd] = np.maximum(mv[dd], mejor)
            np.logaddexp.at(ma, d_, A[s_] + w_)
        V[a:b] = e[a:b] + mv
        A[a:b] = e[a:b] + ma
    # hacia atras
    B = fin.copy()
    o = np.argsort(src, kind="stable")
    src_s, dst_s, w_s = src[o], dst[o], w[o]
    for a, b in zip(limites[:-1][::-1], limites[1:][::-1]):
        i0, i1 = np.searchsorted(src_s, a), np.searchsorted(src_s, b)
        if i1 > i0:
            np.logaddexp.at(B, src_s[i0:i1], w_s[i0:i1] + e[dst_s[i0:i1]] + B[dst_s[i0:i1]])
    tot = V + fin
    logZ = np.logaddexp(nulo, np.logaddexp.reduce(A + fin)) if n else nulo
    post = np.exp(np.clip(A + B - logZ, -700, 0)) if n else np.zeros(0)
    camino = []
    if n and np.max(tot) > nulo:
        j = int(np.argmax(tot))
        puntaje = float(tot[j])
        while j >= 0:
            camino.append(j)
            j = int(pred[j])
        camino = camino[::-1]
    else:
        puntaje = float(nulo)
    return dict(camino=np.array(camino, int), puntaje=puntaje, logZ=float(logZ), posterior=post, nulo=float(nulo))


# ----------------------------------------------------------------------------
# rastreo de una secuencia
# ----------------------------------------------------------------------------

def _prior(fr, pos, p, A, Z, roi):
    """log f0 del primer punto: uniforme en A x Z, o gaussiano lateral alrededor de la ROI
    (x_nm, y_nm, radio_nm, frame) propagado con la difusion hasta el cuadro del punto."""
    if roi is None:
        return np.full(len(fr), -np.log(A) - np.log(Z))
    x0, y0, r, f0 = roi
    s0 = p.roi_sigma_nm if p.roi_sigma_nm is not None else r
    v = s0 ** 2 + np.abs(fr - f0) * p.paso_nm ** 2
    d2 = (pos[:, 0] - x0) ** 2 + (pos[:, 1] - y0) ** 2
    return -np.log(2 * np.pi * v) - 0.5 * d2 / v - np.log(Z)


def rastrear_single(frames, pos_nm, T, area_nm2, params=None, conf=None, rasgos=None, roi=None):
    """Una trayectoria (como mucho una deteccion por cuadro) de UNA secuencia.

    frames : (n,) cuadro de cada deteccion, en 0 .. T - 1
    pos_nm : (n, 3) x, y, z [nm]
    T      : numero de cuadros de la secuencia; area_nm2: area del FOV [nm^2]
    conf   : (n,) confianza (rasgo de brillo); None = sin brillo
    rasgos : (a, b) de rasgos_espejo; None = sin espejo
    roi    : (x_nm, y_nm, radio_nm, frame) o None (inicializacion automatica)
    Devuelve dict: seleccion (n,) bool (aceptadas), posterior (n,), estado (T,) str,
    det (T,) indice de la deteccion del camino o -1, posterior_loc (T,), diag (dict)."""
    p = params or ParametrosSingle()
    frames = np.asarray(frames, int)
    pos = np.asarray(pos_nm, float).reshape(-1, 3)
    n = len(frames)
    if len(pos) != n:
        raise ValueError("frames y pos_nm deben tener el mismo largo")
    if n and (frames.min() < 0 or frames.max() >= T):
        raise ValueError("frames fuera de 0 .. T - 1")
    if not np.isfinite(pos).all():
        raise ValueError("posiciones no finitas")
    o = np.lexsort((np.arange(n), frames))                    # estable: no depende del orden de las filas
    fr, ps = frames[o], pos[o]
    cf = None if conf is None else np.asarray(conf, float)[o]
    ra = None if rasgos is None else (np.asarray(rasgos[0], bool)[o], np.asarray(rasgos[1], bool)[o])
    Z = p.z_rango_nm[1] - p.z_rango_nm[0]
    log_f0 = _prior(fr, ps, p, area_nm2, Z, roi)
    diag = dict(n=n, T=int(T), roi=roi is not None)

    def emision(p_det, n_c, l):
        return np.log(p_det) - (np.log(n_c) - np.log(area_nm2) - np.log(Z)) + l

    def vetar(cam):
        """Nodos del camino y sus duplicados (mismo cuadro, <= radio_ambiguedad_nm lateral)."""
        vet = np.zeros(n, bool)
        for j in cam:
            vet |= (fr == fr[j]) & (np.hypot(ps[:, 0] - ps[j, 0], ps[:, 1] - ps[j, 1]) <= p.radio_ambiguedad_nm)
        return vet

    def estimar(cam):
        """Lo que el pase 2 estima sobre el camino cam (S) y el resto (C)."""
        S = np.zeros(n, bool)
        S[cam] = True
        C = ~S
        e = dict(p_det=float(np.clip(len(cam) / (fr[cam[-1]] - fr[cam[0]] + 1), 0.3, 0.98)), n_c=max(C.sum() / T, p.n_c_min),
                 eps_z=1.0)
        if p.usar_z:
            g = np.diff(fr[cam])
            s2z = 2 * p.sigma_loc_nm[2] ** 2 + g * p.paso_nm ** 2
            salto = np.abs(np.diff(ps[cam, 2])) > 3 * np.sqrt(s2z)
            e["eps_z"] = float(np.clip(_frac(salto.sum(), len(salto)), 0.02, 0.98))
        lb = razon_brillo(cf, S, C) if (p.usar_brillo and cf is not None) else np.zeros(n)
        le = razon_espejo(ra[0], ra[1], S, C, p.eps_reflejo) if (p.usar_espejo and ra is not None) else np.zeros(n)
        e["l"] = lb + le
        e["diag"] = dict(l_brillo_rango=[float(lb.min()), float(lb.max())], l_espejo_rango=[float(le.min()), float(le.max())])
        if ra is not None:
            e["diag"].update(frac_a_S=float(ra[0][S].mean()), frac_a_C=float(ra[0][C].mean()) if C.any() else None,
                             frac_b_S=float(ra[1][S].mean()), frac_b_C=float(ra[1][C].mean()) if C.any() else None)
        return e

    # pase 1: solo cinematica lateral
    n_c = max(n / max(T, 1) - p.p_det, p.n_c_min)
    e1 = emision(p.p_det, n_c, np.zeros(n))
    r = _cadena(fr, ps, e1, T, p, 1.0, p.p_det, log_f0)
    diag.update(pase1_aceptadas=len(r["camino"]))
    est = dict(p_det=p.p_det, n_c=n_c, eps_z=1.0, l=np.zeros(n))
    if p.em and len(r["camino"]) >= N_MIN_EM:
        # reinicios del EM duro: el camino del pase 1 y los mejores caminos que evitan a los anteriores
        # (con la cinematica del pase 1); se queda con el de mayor puntaje del pase 2
        inicios, vet = [r["camino"]], vetar(r["camino"])
        while len(inicios) < p.n_inicios:
            ra_ = _cadena(fr, ps, e1, T, p, 1.0, p.p_det, log_f0, vetado=vet)
            if len(ra_["camino"]) < N_MIN_EM:
                break
            inicios.append(ra_["camino"])
            vet |= vetar(ra_["camino"])
        mejor = None
        puntajes = []
        for cam in inicios:
            e = estimar(cam)
            r2 = _cadena(fr, ps, emision(e["p_det"], e["n_c"], e["l"]), T, p, e["eps_z"], e["p_det"], log_f0)
            puntajes.append(r2["puntaje"])
            if mejor is None or r2["puntaje"] > mejor[1]["puntaje"]:
                mejor = (e, r2)
        est, r = mejor
        diag.update(est["diag"])
        diag.update(inicios=len(inicios), inicio_elegido=int(np.argmax(puntajes)),
                    margen_inicios=float(np.sort(puntajes)[-1] - np.sort(puntajes)[-2]) if len(puntajes) > 1 else None)
    elif p.em:
        diag["aviso"] = f"pase 1 con menos de {N_MIN_EM} detecciones: sin pase 2"
    p_det, n_c, eps_z, l = est["p_det"], est["n_c"], est["eps_z"], est["l"]
    diag.update(p_det=p_det, n_c=float(n_c), eps_z=eps_z if p.usar_z else None, puntaje=r["puntaje"], logZ=r["logZ"])
    post = r["posterior"]
    cam = r["camino"]
    # margen: mejor camino que evita las detecciones del elegido (y sus duplicados), con lo estimado
    if len(cam):
        r2 = _cadena(fr, ps, emision(p_det, n_c, l), T, p, eps_z, p_det, log_f0, vetado=vetar(cam))
        diag.update(margen=float(r["puntaje"] - r2["puntaje"]), alternativa_puntos=len(r2["camino"]))
    # estados por cuadro
    estado = np.full(T, "sin_detecciones", dtype=object)
    estado[np.unique(fr)] = "sin_asignar"
    det_t = -np.ones(T, int)
    ploc = np.full(T, np.nan)
    sel = np.zeros(n, bool)
    for j in cam:
        t = fr[j]
        mismo = np.flatnonzero(fr == t)
        cerca = np.hypot(ps[mismo, 0] - ps[j, 0], ps[mismo, 1] - ps[j, 1]) <= p.radio_ambiguedad_nm
        ploc[t] = min(float(post[mismo[cerca]].sum()), 1.0)
        det_t[t] = o[j]
        if ploc[t] >= p.umbral_posterior:
            estado[t] = "aceptado"
            sel[j] = True
        else:
            estado[t] = "ambiguo"
    seleccion = np.zeros(n, bool)
    seleccion[o] = sel
    posterior = np.zeros(n)
    posterior[o] = post
    diag.update({f"cuadros_{e}": int((estado == e).sum()) for e in ESTADOS})
    return dict(seleccion=seleccion, posterior=posterior, estado=estado.astype(str), det=det_t, posterior_loc=ploc, diag=diag)


def rastrear_single_tabla(det, params, pixel_nm, n_cuadros, dims, manchas=None, phi=None, roi=None, secuencia="secuencia"):
    """Modo single en todas las secuencias de det (cada una por separado).

    det       : detecciones (secuencia, frame, x_px, y_px, z_nm, conf[, det_id])
    n_cuadros : {secuencia: T}; dims: {secuencia: (H, W)}
    manchas   : manchas clasicas con columna secuencia (o None); phi: {secuencia: phi_deg}
    roi       : {secuencia: (x_px, y_px, radio_px)} o una tupla para todas, en el cuadro 0
    Devuelve (det con track_id (id unico por secuencia, -1 = no aceptada), posterior,
    estado_cuadro; cuadros: una fila por cuadro (COLUMNAS_CUADROS); diag: {secuencia: dict})."""
    p = params or ParametrosSingle()
    out = det.copy()
    out["track_id"] = -1
    out["posterior"] = 0.0
    filas, diags = [], {}
    for k, sec in enumerate(sorted(n_cuadros, key=str)):
        g = out[out[secuencia] == sec] if len(out) else out
        T = int(n_cuadros[sec])
        H, W = dims[sec]
        pos = coordenadas_nm(g, pixel_nm) if len(g) else np.zeros((0, 3))
        conf = g.conf.to_numpy(float) if "conf" in g and len(g) else None
        ras = None
        if p.usar_espejo and manchas is not None and phi is not None and sec in phi:
            ms = manchas[manchas[secuencia] == sec]
            a, b, _ = rasgos_espejo(g.frame.to_numpy(), g.x_px.to_numpy(float), g.y_px.to_numpy(float), ms, phi[sec], pixel_nm, p)
            ras = (a, b)
            out.loc[g.index, "espejo_a"] = a
            out.loc[g.index, "espejo_b"] = b
        ro = roi.get(sec) if isinstance(roi, dict) else roi
        ro_nm = None if ro is None else (ro[0] * pixel_nm, ro[1] * pixel_nm, ro[2] * pixel_nm, 0)
        r = rastrear_single(g.frame.to_numpy(), pos, T, H * W * pixel_nm ** 2, p, conf, ras, ro_nm)
        out.loc[g.index, "track_id"] = np.where(r["seleccion"], k, -1)
        out.loc[g.index, "posterior"] = r["posterior"]
        diags[sec] = r["diag"]
        n_t = np.bincount(g.frame.to_numpy(int), minlength=T) if len(g) else np.zeros(T, int)
        for t in range(T):
            j = r["det"][t]
            fila = dict(secuencia=sec, frame=t, estado=r["estado"][t], posterior=r["posterior_loc"][t], n_detecciones=int(n_t[t]))
            if j >= 0:
                d = g.iloc[j]
                fila.update(det_id=int(d.det_id) if "det_id" in g else int(g.index[j]), x_px=float(d.x_px), y_px=float(d.y_px),
                            z_nm=float(d.z_nm), conf=float(d.conf) if "conf" in g else np.nan, posterior_det=float(r["posterior"][j]))
            filas.append(fila)
    cuadros = pd.DataFrame(filas).reindex(columns=COLUMNAS_CUADROS)
    if "espejo_a" in out:
        out["espejo_a"] = out.espejo_a.fillna(False).astype(bool)
        out["espejo_b"] = out.espejo_b.fillna(False).astype(bool)
    out["track_id"] = out.track_id.astype(int)
    return out, cuadros, diags
