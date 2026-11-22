"""
Modo single-object: seguir UNA estructura luminosa (un "objeto") que puede producir varias detecciones
cercanas de A45 / P3, sin confundir su centro con una de esas detecciones. Es un modo separado: no
cambia el modo single (tracking_single.py, emisor puntual) ni el multi (tracking_3d.py).

Reutiliza, sin reimplementar:
    asociacion   tracking_single.rastrear_single_tabla (Viterbi + forward-backward, huecos ambiguos),
                 con radio_ambiguedad = r_grupo: las detecciones a <= r_grupo de la elegida son el mismo
                 objeto (no cuentan como ambiguedad), igual que en single cuentan los duplicados de un emisor
    centro       tracking/seguimiento_clasico.centroide (centroide iterativo de la imagen en e-, radio
                 r_luz, fondo = mediana del anillo [r_luz + 3, r_luz + 8]): el CENTRO DE LUZ de la region,
                 sembrado cada cuadro en el centro de las detecciones del grupo (no en el cuadro anterior)
    reflejo      tracking/seguimiento_clasico.seguir_reflejo (mancha clasica en la linea epipolar) y
                 z_triangulada (PROVISIONAL; depende de beta y de la linea del espejo supuestas)

Por cuadro aceptado por la asociacion:
    grupo        detecciones del cuadro a <= r_grupo de la elegida; semilla = su centro ponderado por conf
    centro       centroide(r_luz) desde la semilla; si no converge o se aleja > r_grupo de la semilla (la
                 region contiene otra estructura), el cuadro queda como hueco "imagen_ambigua"
    reflejo      si una mancha clasica que puede ser el reflejo del objeto (en su linea epipolar, del lado del
                 espejo: |dt| < k_t sigma_t, ds > 200 nm; solo depende de phi) cae dentro de la region (a <
                 r_luz + margen_reflejo del centro) y no es una de las detecciones del grupo (a > 1.5 px de
                 todas), la region incluiria el reflejo: hueco "solapa_reflejo" (no se mezcla con el objeto).
                 Tambien si el reflejo asociado por seguir_reflejo cae ahi. Compuerta geometrica: la
                 separacion real - reflejo es L = 2 cos(beta) (s cos(beta) + z sin(beta)) (s = distancia del
                 centro a la linea del espejo); si aun con z en el borde inferior del rango axial (z_lo_nm) L
                 supera el radio de la region, el reflejo no puede estar dentro y no se busca (si no, las
                 manchas del propio objeto o de su anillo en la linea epipolar darian huecos falsos)
    salida       x, y del centro de luz (una ESTIMACION del centro de luz, no la posicion fisica del emisor),
                 n_grupo y los det_id del grupo (las detecciones originales no se tocan), y la z solo como
                 diagnostico: la de la detección elegida y el rango (min, max) de las del grupo, sin promediar

Escalas (no arbitrarias; resultados/resultados_single_objeto.md):
    r_grupo_px = 5   el minimo entre las dos poblaciones de distancias de las detecciones de A45 al centro de
                     luz en Yeast6_1 (manchas del objeto a 0-4 px; halo y celula desde 6 px)
    r_luz_px   = 6   el de la variante clasica existente: manchas a <= 4 px del centro mas 2 sigma de cada
                     mancha (sigma ~1.3 px)
"""
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import tracking_single as ts
from tracking_3d import _modulo_tracking

_TRACKING = str(Path(__file__).resolve().parents[1] / "tracking")
if _TRACKING not in sys.path:
    sys.path.append(_TRACKING)        # al final: seguimiento_clasico importa espejo; no tapa localizacion/metricas.py
sc = _modulo_tracking("seguimiento_clasico")

ESTADOS_OBJETO = ("aceptado", "ambiguo", "sin_asignar", "sin_detecciones", "imagen_ambigua", "solapa_reflejo")
COLUMNAS_OBJETO = ["secuencia", "frame", "estado", "x_px", "y_px", "flujo_e", "n_grupo", "det_ids", "x_ancla_px", "y_ancla_px",
                   "z_ancla_nm", "z_grupo_min_nm", "z_grupo_max_nm", "posterior", "x_reflejo_px", "y_reflejo_px",
                   "z_triangulada_provisional_nm"]


@dataclass
class ParametrosObjeto:
    r_grupo_px: float = 5.0
    r_luz_px: float = 6.0
    margen_reflejo_px: float = 3.0
    z_lo_nm: float = -2500.0              # borde inferior del rango axial (el de la red) para la compuerta geometrica
    iters: int = 50


def _reflejo_en_region(manchas, geo, t, x, y, grupo, p, pixel_nm, k_t=3.0, sigma_t_nm=150.0, ds_min_nm=200.0):
    """Hay una mancha clasica en la linea epipolar del centro, del lado del espejo, dentro de la region y que
    no es una deteccion del grupo (posible reflejo del objeto dentro de la region)."""
    if manchas is None or geo is None or not len(manchas):
        return False
    b = np.radians(geo["beta"])
    s_linea, _ = sc.coordenadas_espejo(x, y, pixel_nm, geo["phi"], geo["p0"])
    L_min = 2 * np.cos(b) * max(0.0, float(s_linea) * np.cos(b) + p.z_lo_nm * np.sin(b))
    if L_min > (p.r_luz_px + p.margen_reflejo_px) * pixel_nm:
        return False                                  # la geometria no permite el reflejo dentro de la region
    m = manchas[(manchas.frame == t) & (manchas.snr >= sc.ParametrosClasico().snr_min_manchas)]
    if not len(m):
        return False
    s0, t0 = sc.coordenadas_espejo(x, y, pixel_nm, geo["phi"], (0.0, 0.0))
    sm, tm = sc.coordenadas_espejo(m.x_px.to_numpy(float), m.y_px.to_numpy(float), pixel_nm, geo["phi"], (0.0, 0.0))
    cand = (np.abs(tm - t0) < k_t * sigma_t_nm) & (s0 - sm > ds_min_nm) & \
           (np.hypot(m.x_px - x, m.y_px - y).to_numpy() < p.r_luz_px + p.margen_reflejo_px)
    for xm, ym in zip(m.x_px.to_numpy()[cand], m.y_px.to_numpy()[cand]):
        if not (np.hypot(grupo.x_px - xm, grupo.y_px - ym) <= 1.5).any():
            return True
    return False


def objeto_secuencia(det, cuadros, imgs_e, p, pixel_nm, manchas=None, geo=None):
    """Objeto por cuadro a partir de las detecciones de UNA secuencia (det con track_id del single) y su
    tabla de cuadros (rastrear_single_tabla). imgs_e (T, H, W) en e-. geo: dict beta, phi, p0 o None."""
    T = len(imgs_e)
    filas = []
    real = {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "aceptado": np.zeros(T, bool)}
    for _, c in cuadros.iterrows():
        t = int(c.frame)
        f = dict(frame=t, estado=c.estado, posterior=c.posterior)
        if c.estado == "aceptado":
            d = det[det.frame == t]
            a = d[d.det_id == c.det_id].iloc[0]
            g = d[np.hypot(d.x_px - a.x_px, d.y_px - a.y_px) <= p.r_grupo_px]
            w = g.conf.to_numpy(float)
            sx, sy = float((w * g.x_px).sum() / w.sum()), float((w * g.y_px).sum() / w.sum())
            x, y, flujo, _, _, ok = sc.centroide(imgs_e[t], sx, sy, p.r_luz_px, p.iters)
            f.update(x_ancla_px=float(a.x_px), y_ancla_px=float(a.y_px), z_ancla_nm=float(a.z_nm))
            if not ok or np.hypot(x - sx, y - sy) > p.r_grupo_px:
                f["estado"] = "imagen_ambigua"
            elif _reflejo_en_region(manchas, geo, t, x, y, g, p, pixel_nm):
                f["estado"] = "solapa_reflejo"
            else:
                g = d[np.hypot(d.x_px - x, d.y_px - y) <= p.r_grupo_px]           # grupo final, alrededor del centro
                f.update(x_px=x, y_px=y, flujo_e=flujo, n_grupo=len(g), det_ids=" ".join(map(str, g.det_id.astype(int))),
                         z_grupo_min_nm=float(g.z_nm.min()), z_grupo_max_nm=float(g.z_nm.max()))
                real["x"][t], real["y"][t], real["aceptado"][t] = x, y, True
        filas.append(f)
    out = pd.DataFrame(filas)
    if geo is not None and manchas is not None and real["aceptado"].any():
        pc = sc.ParametrosClasico(r_px=p.r_luz_px)
        rf = sc.seguir_reflejo(imgs_e, real, manchas, geo["phi"], pixel_nm, pc)
        z = sc.z_triangulada(real, rf, geo["beta"], geo["phi"], geo["p0"], pixel_nm)
        out["x_reflejo_px"] = rf["x"][out.frame]
        out["y_reflejo_px"] = rf["y"][out.frame]
        out["z_triangulada_provisional_nm"] = z[out.frame]
        solapa = (out.estado == "aceptado") & (np.hypot(out.x_px - out.x_reflejo_px, out.y_px - out.y_reflejo_px)
                                               < p.r_luz_px + p.margen_reflejo_px)
        out.loc[solapa, "estado"] = "solapa_reflejo"
    no = out.estado != "aceptado"
    out.loc[no, ["x_px", "y_px", "flujo_e", "z_triangulada_provisional_nm"]] = np.nan
    return out.reindex(columns=[c for c in COLUMNAS_OBJETO if c != "secuencia"])


def rastrear_objeto_tabla(det, params_single, p_obj, pixel_nm, n_cuadros, dims, imagenes_e, manchas=None, geometria=None,
                          roi=None, secuencia="secuencia"):
    """single-object en todas las secuencias de det. imagenes_e: {secuencia: (T, H, W) e-}; geometria:
    {secuencia: dict(beta, phi, p0)}. Devuelve (det con track_id del single y grupo_objeto (bool), cuadros
    del objeto (COLUMNAS_OBJETO), diag del single)."""
    ps = replace(params_single, radio_ambiguedad_nm=p_obj.r_grupo_px * pixel_nm)
    phi = {s: g["phi"] for s, g in (geometria or {}).items()}
    d2, cuadros, diag = ts.rastrear_single_tabla(det, ps, pixel_nm, n_cuadros, dims, manchas, phi or None, roi, secuencia)
    partes = []
    d2["grupo_objeto"] = False
    for sec, cu in cuadros.groupby("secuencia", sort=False):
        ds = d2[d2[secuencia] == sec]
        ms = manchas[manchas[secuencia] == sec] if manchas is not None else None
        o = objeto_secuencia(ds, cu, imagenes_e[sec], p_obj, pixel_nm, ms, (geometria or {}).get(sec))
        o.insert(0, "secuencia", sec)
        partes.append(o)
        ids = {int(i) for s in o.det_ids.dropna() for i in str(s).split()}
        d2.loc[ds.index[ds.det_id.isin(ids)], "grupo_objeto"] = True
    return d2, pd.concat(partes, ignore_index=True)[COLUMNAS_OBJETO], diag
