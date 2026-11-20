"""
Tracking 3D de multiples particulas a partir de localizaciones por cuadro
(P3 fijo, A45 o cualquier otra fuente con x_px, y_px, z_nm). No usa GT.

Algoritmo (en linea, cuadro a cuadro, por secuencia):

1. Prediccion de cada pista activa en el cuadro t:
     browniano            la ultima posicion detectada (el valor esperado de un
                          paso browniano es 0)
     velocidad_constante  ultima posicion + v (t - t_ultima), con v la pendiente
                          del ajuste lineal de las ultimas n_velocidad
                          detecciones de la pista (con 1 sola, como browniano)
2. Costo entre la pista k (vista por ultima vez hace g cuadros) y la deteccion j:
     chi2 = sum_e (r_e)^2 / (2 sigma_e^2 + g paso^2),   e = x, y, z [nm]
   con r = deteccion - prediccion. Es tracking/enlace.CostoNormalizado con
   D dt = paso^2 / 2 y c_loc = 2 (dos errores de localizacion independientes):
   el chi2 del residuo si el error de localizacion y el paso son gaussianos e
   independientes por eje. Las unidades son fisicas (nm en los tres ejes); z
   pesa por su propio sigma_e, no se reescala.
3. Compuertas: chi2 < r_chi^2 y, opcionalmente, desplazamiento desde la ultima
   deteccion <= max_desp_xy_nm g (lateral) y <= max_desp_z_nm g (axial), es
   decir, una velocidad maxima.
4. Asignacion hungara aumentada de Jaqaman (tracking/enlace.asignacion_lap):
   una deteccion se asigna a lo sumo a una pista y viceversa, y cada una puede
   quedar sin pareja (nacimiento / pista no detectada) con costo r_chi^2. Las
   asociaciones fuera de compuerta estan prohibidas: en un cruce no se fuerza
   un enlace incompatible, se corta la pista y empieza otra.
5. Cascada por antiguedad: primero se asignan las pistas vistas en el cuadro
   anterior (g = 1), con las detecciones que sobran las de g = 2, y asi hasta
   g = max_gap + 1. Sin esto, una pista perdida (varianza g paso^2 mayor y por
   eso chi2 menor) le robaria la deteccion a una pista recien vista.
6. Las detecciones sin pista empiezan una pista nueva. Una pista que pasa mas
   de max_gap cuadros seguidos sin deteccion termina.
7. Al final se descartan (track_id = -1) las pistas con menos de largo_min
   detecciones y, antes de enlazar, las detecciones con conf < conf_min.

Con max_gap = 0 y movimiento browniano, el enlace es exactamente el de cuadro
a cuadro de tracking/enlace.enlazar(..., max_hueco=0, costo=CostoNormalizado)
(test_tracking_3d.test_equivale_a_enlace_lap).

Limitacion: las predicciones de P3 y A45 no traen incertidumbre por
deteccion, asi que sigma_loc es global por eje (calibrarlo en datos que no
sean los de evaluacion). Los huecos no se interpolan: una pista solo tiene
puntos en los cuadros con deteccion.

Unidades: x_px, y_px en pixeles (el pixel (fila i, columna j) centrado en
x = j, y = i), z_nm en nm con +z hacia el objetivo; las salidas en um
(x_um = x_px pixel_nm / 1000, z_um = z_nm / 1000) y time_s = frame dt_s.
"""
import importlib.util
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
MOVIMIENTOS = ("browniano", "velocidad_constante")
COLUMNAS_TRACKS = ["track_id", "frame", "time_s", "x_um", "y_um", "z_um", "conf", "modelo"]


def _modulo_tracking(nombre):
    """tracking/<nombre>.py con nombre de modulo propio (localizacion/ tiene su propio metricas.py)."""
    clave = f"tracking_{nombre}_mod"
    if clave not in sys.modules:
        spec = importlib.util.spec_from_file_location(clave, RAIZ / "tracking" / f"{nombre}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[clave] = mod
    return sys.modules[clave]


enlace = _modulo_tracking("enlace")


@dataclass
class ParametrosTracking:
    """Parametros del tracker (todas las distancias en nm)."""
    sigma_loc_nm: tuple = (35.0, 35.0, 75.0)  # error de localizacion por eje x, y, z
    paso_nm: float = 200.0                    # rms por eje del desplazamiento entre cuadros consecutivos (= sqrt(2 D dt))
    r_chi: float = 4.59                       # compuerta en sigmas: sqrt(chi2_3(0.9999)), como tracking_base.py
    max_desp_xy_nm: float = None              # velocidad maxima lateral [nm por cuadro]; None = sin compuerta dura
    max_desp_z_nm: float = None               # idem axial
    max_gap: int = 5                          # cuadros seguidos sin deteccion que una pista puede tener
    movimiento: str = "browniano"             # "browniano" | "velocidad_constante"
    n_velocidad: int = 3                      # detecciones para estimar la velocidad
    conf_min: float = 0.0                     # detecciones con menos confianza no se enlazan
    largo_min: int = 1                        # pistas con menos detecciones se descartan (track_id = -1)

    def __post_init__(self):
        self.sigma_loc_nm = tuple(float(s) for s in self.sigma_loc_nm)
        if len(self.sigma_loc_nm) != 3 or min(self.sigma_loc_nm) <= 0:
            raise ValueError("sigma_loc_nm: tres valores positivos (x, y, z)")
        if not self.paso_nm >= 0:
            raise ValueError("paso_nm debe ser >= 0")
        if not self.r_chi > 0:
            raise ValueError("r_chi debe ser > 0")
        if self.max_gap < 0 or self.largo_min < 1 or self.n_velocidad < 2:
            raise ValueError("se requiere max_gap >= 0, largo_min >= 1 y n_velocidad >= 2")
        if self.movimiento not in MOVIMIENTOS:
            raise ValueError(f"movimiento debe ser uno de {MOVIMIENTOS}")
        for c in ("max_desp_xy_nm", "max_desp_z_nm"):
            v = getattr(self, c)
            if v is not None and not v > 0:
                raise ValueError(f"{c} debe ser > 0 o None")

    def a_dict(self):
        d = asdict(self)
        d["sigma_loc_nm"] = list(self.sigma_loc_nm)
        return d

    def costo(self):
        return enlace.CostoNormalizado(self.sigma_loc_nm, D=self.paso_nm ** 2 / 2, dt=1.0, r_chi=self.r_chi, c_loc=2.0)


def paso_desde_D(D_um2_s, dt_s):
    """rms por eje del paso browniano entre cuadros [nm]: sqrt(2 D dt)."""
    return float(np.sqrt(2.0 * D_um2_s * dt_s) * 1000.0)


@dataclass
class _Pista:
    id: int
    frames: list = field(default_factory=list)
    pos: list = field(default_factory=list)

    def prediccion(self, t, p):
        ultima = self.pos[-1]
        if p.movimiento == "browniano" or len(self.frames) < 2:
            return ultima
        f = np.asarray(self.frames[-p.n_velocidad:], float)
        x = np.asarray(self.pos[-p.n_velocidad:])
        fc = f - f.mean()
        v = (fc[:, None] * (x - x.mean(0))).sum(0) / (fc ** 2).sum()
        return ultima + v * (t - self.frames[-1])


def rastrear(frames, pos_nm, params=None, conf=None):
    """Enlaza las detecciones de UNA secuencia.

    frames : (n,) int, cuadro de cada deteccion (los cuadros sin detecciones cuentan como huecos)
    pos_nm : (n, 3) x, y, z en nm
    conf   : (n,) confianza (solo para conf_min); None = todas validas
    Devuelve (n,) int: id de pista (0, 1, ... en orden de aparicion) o -1 (descartada)."""
    p = params or ParametrosTracking()
    frames = np.asarray(frames, int)
    pos = np.asarray(pos_nm, float).reshape(-1, 3)
    n = len(frames)
    if len(pos) != n:
        raise ValueError("frames y pos_nm deben tener el mismo largo")
    pista = -np.ones(n, int)
    if n == 0:
        return pista
    if not np.isfinite(pos).all():
        raise ValueError("posiciones no finitas")
    usar = np.ones(n, bool) if conf is None or p.conf_min <= 0 else np.asarray(conf, float) >= p.conf_min
    costo, b = p.costo(), p.costo().b
    activas, sig = [], 0
    orden = np.lexsort((np.arange(n), frames))                  # estable: mismo resultado con cualquier orden de filas
    cortes = np.flatnonzero(np.diff(frames[orden])) + 1
    for idx in np.split(orden, cortes):
        idx = idx[usar[idx]]
        t = int(frames[idx[0]]) if len(idx) else None
        if t is None:
            continue
        activas = [k for k in activas if t - k.frames[-1] <= p.max_gap + 1]
        libres = np.ones(len(idx), bool)
        edades = sorted({t - k.frames[-1] for k in activas})
        for g in edades:                                        # cascada: primero las pistas mas recientes
            filas = [k for k in activas if t - k.frames[-1] == g]
            cols = np.flatnonzero(libres)
            if not len(cols):
                break
            pred = np.array([k.prediccion(t, p) for k in filas])
            ultima = np.array([k.pos[-1] for k in filas])
            c = pos[idx[cols]]
            C = costo(pred, c, float(g))
            ok = C < b
            if p.max_desp_xy_nm is not None:
                dl = np.hypot(c[None, :, 0] - ultima[:, None, 0], c[None, :, 1] - ultima[:, None, 1])
                ok &= dl <= p.max_desp_xy_nm * g
            if p.max_desp_z_nm is not None:
                ok &= np.abs(c[None, :, 2] - ultima[:, None, 2]) <= p.max_desp_z_nm * g
            for i, j in enlace.asignacion_lap(np.where(ok, C, np.inf), b):
                k, d = filas[i], idx[cols[j]]
                k.frames.append(t)
                k.pos.append(pos[d])
                pista[d] = k.id
                libres[cols[j]] = False
        for j in np.flatnonzero(libres):
            d = idx[j]
            activas.append(_Pista(sig, [t], [pos[d]]))
            pista[d] = sig
            sig += 1
    if p.largo_min > 1:
        ok = pista >= 0
        cortas = ok.copy()
        cortas[ok] = ~enlace.filtrar_cortas(pista[ok], p.largo_min)
        pista[cortas] = -1
        _, inv = np.unique(pista[pista >= 0], return_inverse=True)     # ids consecutivos, en orden de aparicion
        pista[pista >= 0] = inv
    return pista


def coordenadas_nm(det, pixel_nm):
    """(n, 3) x, y, z en nm de un DataFrame con x_px, y_px, z_nm."""
    return np.c_[det.x_px.to_numpy(float) * pixel_nm, det.y_px.to_numpy(float) * pixel_nm, det.z_nm.to_numpy(float)]


def rastrear_tabla(det, params, pixel_nm, secuencia="secuencia"):
    """track_id (Serie alineada con det) de todas las secuencias de det, enlazadas por separado:
    ids unicos en la tabla, consecutivos por secuencia en el orden de la columna secuencia."""
    p = params or ParametrosTracking()
    out = pd.Series(-1, index=det.index, dtype=int)
    if len(det) == 0:
        return out
    base = 0
    for _, g in det.groupby(secuencia, sort=True):
        conf = g.conf.to_numpy() if "conf" in g else None
        k = rastrear(g.frame.to_numpy(), coordenadas_nm(g, pixel_nm), p, conf)
        out.loc[g.index] = np.where(k >= 0, k + base, -1)
        base += int(k.max()) + 1 if (k >= 0).any() else 0
    return out


def tabla_tracks(det, pixel_nm, dt_s, modelo):
    """tracks_<modelo>.csv: las detecciones enlazadas (track_id >= 0) con COLUMNAS_TRACKS primero,
    y luego secuencia, det_id, x_px, y_px, z_nm."""
    t = det[det.track_id >= 0].copy()
    t["time_s"] = t.frame * dt_s if dt_s is not None else np.nan
    t["x_um"] = t.x_px * pixel_nm / 1000.0
    t["y_um"] = t.y_px * pixel_nm / 1000.0
    t["z_um"] = t.z_nm / 1000.0
    t["modelo"] = modelo
    extra = [c for c in ("secuencia", "det_id", "x_px", "y_px", "z_nm") if c in t]
    return t.sort_values(["track_id", "frame"], kind="stable")[COLUMNAS_TRACKS + extra].reset_index(drop=True)


def resumen_tracks(tracks):
    """Una fila por pista: secuencia, n_puntos, frame_ini, frame_fin, huecos, conf_media."""
    if len(tracks) == 0:
        return pd.DataFrame(columns=["track_id", "secuencia", "n_puntos", "frame_ini", "frame_fin", "huecos", "conf_media"])
    g = tracks.groupby("track_id")
    r = g.agg(n_puntos=("frame", "size"), frame_ini=("frame", "min"), frame_fin=("frame", "max"), conf_media=("conf", "mean"))
    r["huecos"] = r.frame_fin - r.frame_ini + 1 - r.n_puntos
    if "secuencia" in tracks:
        r.insert(0, "secuencia", g.secuencia.first())
    return r.reset_index()
