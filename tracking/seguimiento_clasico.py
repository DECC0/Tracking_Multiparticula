"""
Variante EXPERIMENTAL y separada (no reemplaza a A45, P3 ni al modo single): seguimiento clasico
de UNA particula y su reflejo directamente sobre la imagen, sin red.

    lateral   centroide iterativo de TODO el nucleo de la PSF (radio r_px, fondo = mediana del
              anillo [r + 3, r + 8] px, como analisis_datos_reales.centroide), sembrado en la ROI
              del cuadro 0 y despues en la posicion del cuadro anterior. Es el "centro de luz" del
              patron: no salta entre lobulos o fragmentos del nucleo (lo que si hace una red
              entrenada con una PSF de un solo nucleo), pero NO es una posicion validada: con una
              PSF real no simetrica puede estar sesgado (no hay modelo de la PSF real).
    cuadro    aceptado si el flujo del disco supera snr_min veces su ruido (Poisson del fondo
              + senal; ruido de lectura despreciado) y el paso desde la ultima posicion aceptada
              es <= paso_max_px sqrt(g); si no, hueco (la semilla queda en la ultima aceptada).
    reflejo   manchas clasicas (tracking/reflejos.detectar_manchas) en la linea epipolar del real
              (|t_R - t_F| < k_t sigma_t, max(L_min, r) < s_R - s_F < L_max: solo depende de phi; una
              mancha dentro del disco que integra el centroide del real es parte del real, no su
              reflejo); entre ellas, la mas cercana a la prediccion (reflejo del cuadro anterior + el
              paso del real a lo largo de t), con la misma compuerta temporal que el real (si la mas
              cercana esta a mas de paso_max_px sqrt(g), ese cuadro queda sin reflejo), o, sin reflejo
              previo, la de mas fotones; luego el mismo centroide.
    z         triangulacion geometrica PROVISIONAL (tracking/espejo.triangular_z): depende de beta
              y de la linea del espejo p0 (supuestas en Yeast6_1). Solo cuando hay real y reflejo.

Unidades: x_px, y_px con el pixel (fila i, col j) centrado en (x = j, y = i); imagenes en e-;
z en nm con +z hacia el objetivo (convencion del repositorio).
"""
from dataclasses import dataclass

import numpy as np

from espejo import coordenadas_espejo, triangular_z


@dataclass
class ParametrosClasico:
    r_px: float = 6.0             # radio del centroide: todo el nucleo de la PSF (lobulos incluidos)
    snr_min: float = 5.0          # flujo / ruido minimo para aceptar el cuadro
    paso_max_px: float = 5.0      # paso maximo (por cuadro, x sqrt(g)) desde la ultima aceptada
    iters: int = 50
    sigma_t_nm: float = 150.0     # tolerancia epipolar en t (la de tracking_single)
    k_t: float = 3.0
    L_min_nm: float = 200.0
    L_max_nm: float = 9000.0
    snr_min_manchas: float = 4.5


def centroide(img, x, y, r, iters=50):
    """Centroide iterativo (x, y, flujo, fondo, n_px, convergio) con fondo = mediana del anillo [r+3, r+8]."""
    H, W = img.shape
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    fondo, s, n = np.nan, 0.0, 0
    for _ in range(iters):
        d2 = (X - x) ** 2 + (Y - y) ** 2
        anillo = (d2 > (r + 3) ** 2) & (d2 <= (r + 8) ** 2)
        if not anillo.any():
            return x, y, 0.0, np.nan, 0, False
        fondo = float(np.median(img[anillo]))
        disco = d2 <= r * r
        w = np.clip(img - fondo, 0, None) * disco
        s, n = float(w.sum()), int(disco.sum())
        if s <= 0:
            return x, y, 0.0, fondo, n, False
        xn, yn = float((w * X).sum() / s), float((w * Y).sum() / s)
        if np.hypot(xn - x, yn - y) < 1e-4:
            return xn, yn, s, fondo, n, True
        x, y = xn, yn
    return x, y, s, fondo, n, False


def snr_disco(flujo, fondo, n):
    return flujo / np.sqrt(max(flujo + max(fondo, 0.0) * n, 1e-9))


def seguir_real(imgs, x0, y0, p=None):
    """Seguimiento del real desde la ROI (x0, y0) del cuadro 0. imgs (T, H, W) en e-.
    Devuelve dict de arreglos (T,): x, y, flujo, snr, aceptado."""
    p = p or ParametrosClasico()
    T = len(imgs)
    out = {k: np.full(T, np.nan) for k in ("x", "y", "flujo", "snr")}
    out["aceptado"] = np.zeros(T, bool)
    sx, sy, t_ult = float(x0), float(y0), None
    for t in range(T):
        x, y, f, b, n, ok = centroide(imgs[t], sx, sy, p.r_px, p.iters)
        snr = snr_disco(f, b, n) if ok else 0.0
        g = 1 if t_ult is None else t - t_ult
        salto = np.hypot(x - sx, y - sy) > p.paso_max_px * np.sqrt(g) if t_ult is not None else False
        out["x"][t], out["y"][t], out["flujo"][t], out["snr"][t] = x, y, f, snr
        if ok and snr >= p.snr_min and not salto:
            out["aceptado"][t] = True
            sx, sy, t_ult = x, y, t
    return out


def seguir_reflejo(imgs, real, manchas, phi_deg, pixel_nm, p=None):
    """Reflejo de cada cuadro con real aceptado. manchas: DataFrame (frame, x_px, y_px, fotones, snr).
    Devuelve dict de arreglos (T,): x, y, aceptado."""
    p = p or ParametrosClasico()
    T = len(imgs)
    out = {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "aceptado": np.zeros(T, bool)}
    m = manchas[manchas.snr >= p.snr_min_manchas] if manchas is not None and len(manchas) else None
    prev = None                                     # (s, t) del reflejo anterior y t del real
    for t in range(T):
        if m is None or not real["aceptado"][t]:
            continue
        c = m[m.frame == t]
        if not len(c):
            continue
        sR, tR = coordenadas_espejo(real["x"][t], real["y"][t], pixel_nm, phi_deg, (0.0, 0.0))
        sF, tF = coordenadas_espejo(c.x_px.to_numpy(float), c.y_px.to_numpy(float), pixel_nm, phi_deg, (0.0, 0.0))
        L_min = max(p.L_min_nm, p.r_px * pixel_nm)
        ok = (np.abs(tR - tF) < p.k_t * p.sigma_t_nm) & (sR - sF > L_min) & (sR - sF < p.L_max_nm)
        if not ok.any():
            continue
        i = np.flatnonzero(ok)
        if prev is None:
            j = i[np.argmax(c.fotones.to_numpy()[i])]
        else:
            ps, pt, ptR, t_prev = prev
            dist = np.hypot(sF[i] - ps, tF[i] - (pt + (tR - ptR)))
            if dist.min() > p.paso_max_px * pixel_nm * np.sqrt(t - t_prev):
                continue
            j = i[np.argmin(dist)]
        x, y, f, b, n, conv = centroide(imgs[t], float(c.x_px.iloc[j]), float(c.y_px.iloc[j]), p.r_px, p.iters)
        if not conv or np.hypot(x - c.x_px.iloc[j], y - c.y_px.iloc[j]) > p.r_px:
            x, y = float(c.x_px.iloc[j]), float(c.y_px.iloc[j])
        out["x"][t], out["y"][t], out["aceptado"][t] = x, y, True
        s2, t2 = coordenadas_espejo(x, y, pixel_nm, phi_deg, (0.0, 0.0))
        prev = (float(s2), float(t2), float(tR), t)
    return out


def z_triangulada(real, refl, beta_deg, phi_deg, p0_px, pixel_nm):
    """z [nm] PROVISIONAL por triangulacion (nan sin par). Depende de beta y de la linea p0."""
    z = np.full(len(real["x"]), np.nan)
    ok = real["aceptado"] & refl["aceptado"]
    if ok.any():
        sR, _ = coordenadas_espejo(real["x"][ok], real["y"][ok], pixel_nm, phi_deg, p0_px)
        sF, _ = coordenadas_espejo(refl["x"][ok], refl["y"][ok], pixel_nm, phi_deg, p0_px)
        z[ok] = triangular_z(sR, sF, beta_deg)
    return z
