"""
Diagnostico (sin redes nuevas, sin GT): por que, en Yeast6_1, el modo single con A45 / P3
sigue desde el cuadro ~68 un lobulo de la PSF y no el "centro" de la particula
(resultados/resultados_tracking_single.md). Solo mide; no cambia ningun tracker ni resultado.

Por cuadro (canal derecho, ventana de 96 px de tracking_p3_yeast6_1, en e-):
    camara        ADU maximo (saturacion: 65535), pico y fotones en el disco de 10 px sobre el
                  fondo local (mediana del anillo de 13-18 px, como analisis_datos_reales.centroide)
    centros       (1) centroide iterativo r = 10 px (= el "real" del par clasico; se comprueba),
                  (2) centroide del nucleo r = 4 px, (3) ajuste de 1 gaussiana (tracking/reflejos),
                  (4) ajuste de 2 gaussianas isotropas con sigma comun (lobulos L1 mas brillante,
                  L2): separacion, cociente de flujos L2/L1, eje (de +x hacia +y), y su punto medio
                  ponderado por flujo (= el centro de luz del nucleo)
    redes         detecciones de A45 y P3 fijo (las de localizacion/datos/yeast6_1_p3/salida) a <= 6 px
                  y la elegida por el modo single (localizacion/datos/yeast6_1_single/auto)
    reflejo       el reflejo del par clasico y su ajuste de 1 gaussiana
Perfil de la PSF: imagen media del nucleo (cuadros 60-67 y 68-80, alineados en el centro del
ajuste de 1 gaussiana) frente a la PSF simulada (config de A45, banco sin recorte) en las z de la
red (~ -1.7 um) y de la triangulacion clasica (~ -0.6 a -1 um), en las dos variantes de
anillos_hacia_objetivo, SIN el recorte de pupila del espejo. Solo para comparar formas. OJO: A45 se
entreno con anillos_hacia_objetivo = True y con recorte (no False, como decia una version anterior de
este docstring); la comparacion exacta con el modelo de A45 esta en figuras/psf_esferica_yeast6_1.py.

    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/diagnostico_lobulo_yeast6_1.py      # ~1 min -> figuras/diagnostico_lobulo_yeast6_1/
"""
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))

import tracking_p3_yeast6_1 as tpy  # noqa: E402

SALIDA = AQUI / "diagnostico_lobulo_yeast6_1"
DY = tpy.DATOS
DS = RAIZ / "localizacion" / "datos" / "yeast6_1_single" / "auto"
CUADROS_MONTAJE = list(range(60, 81, 2))
R_REC = 12                      # medio lado del recorte [px]


def _refl():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tracking_reflejos_mod", RAIZ / "tracking" / "reflejos.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def imagenes_e():
    import tifffile
    from data.simulacion import sim
    im = tifffile.imread(DY / "yeast6_1_ventana.tif")
    return im, sim.adu_a_electrones(im.astype(float), sim.cargar_config(DY / "config.json"))


def centroide(img, x, y, r, iters=50):
    """Centroide iterativo con fondo = mediana del anillo [r+3, r+8] (analisis_datos_reales.centroide)."""
    H, W = img.shape
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    for _ in range(iters):
        d2 = (X - x) ** 2 + (Y - y) ** 2
        fondo = np.median(img[(d2 > (r + 3) ** 2) & (d2 <= (r + 8) ** 2)])
        w = np.clip(img - fondo, 0, None) * (d2 <= r * r)
        s = w.sum()
        xn, yn = (w * X).sum() / s, (w * Y).sum() / s
        if np.hypot(xn - x, yn - y) < 1e-4:
            return xn, yn, s, fondo
        x, y = xn, yn
    return x, y, s, fondo


def dos_gaussianas(img, x0, y0, r=7):
    """Constante + 2 gaussianas isotropas (sigma comun) en el disco de r px. Devuelve dict o None."""
    H, W = img.shape
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    m = (X - x0) ** 2 + (Y - y0) ** 2 <= r * r
    xs, ys, v = X[m], Y[m], img[m]
    B0 = np.percentile(v, 10)

    def mod(p):
        a1, x1, y1, a2, x2, y2, s, b = p
        return (a1 * np.exp(-((xs - x1) ** 2 + (ys - y1) ** 2) / (2 * s * s))
                + a2 * np.exp(-((xs - x2) ** 2 + (ys - y2) ** 2) / (2 * s * s)) + b)

    mejor = None
    pico = v.max() - B0
    for ang in np.radians(np.arange(0, 180, 22.5)):          # arranques con el eje en varias direcciones
        dx, dy = 1.7 * np.cos(ang), 1.7 * np.sin(ang)
        p0 = [pico, x0 + dx, y0 + dy, pico * 0.5, x0 - dx, y0 - dy, 1.3, B0]
        lo = [0, x0 - r, y0 - r, 0, x0 - r, y0 - r, 0.5, -np.inf]
        hi = [np.inf, x0 + r, y0 + r, np.inf, x0 + r, y0 + r, 4.0, np.inf]
        try:
            q = least_squares(lambda p: mod(p) - v, np.clip(p0, lo, hi), bounds=(lo, hi), max_nfev=400)
        except ValueError:
            continue
        if mejor is None or q.cost < mejor.cost:
            mejor = q
    if mejor is None:
        return None
    a1, x1, y1, a2, x2, y2, s, b = mejor.x
    if a2 > a1:
        a1, x1, y1, a2, x2, y2 = a2, x2, y2, a1, x1, y1
    sep = np.hypot(x2 - x1, y2 - y1)
    return dict(L1x=x1, L1y=y1, L2x=x2, L2y=y2, sigma=s, sep_px=sep, flujo_21=a2 / a1 if a1 > 0 else np.nan,
                eje_deg=float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180),
                medio_x=(a1 * x1 + a2 * x2) / (a1 + a2), medio_y=(a1 * y1 + a2 * y2) / (a1 + a2), fondo_2g=b)


def medir():
    refl = _refl()
    adu, e = imagenes_e()
    ref = tpy.referencia()
    det = {m: pd.read_csv(DY / "salida" / f"detecciones_{m}.csv") for m in ("a45", "p3")}
    cu = {m: pd.read_csv(DS / f"cuadros_single_{m}.csv") for m in ("a45", "p3")}
    filas = []
    for t in range(len(e)):
        r = ref[ref.frame == t].iloc[0]
        img = e[t]
        xc, yc, s10, fondo = centroide(img, r.x_real, r.y_real, 10)
        x4, y4, s4, _ = centroide(img, xc, yc, 4)
        A, x1g, y1g, s1g, B, ok = refl.ajustar_gaussiana(img, xc, yc, w=5)
        g2 = dos_gaussianas(img, xc, yc) or {}
        Ar, xr, yr, sr, Br, okr = refl.ajustar_gaussiana(img, r.x_refl, r.y_refl, w=5)
        ii, jj = int(round(yc)), int(round(xc))
        rec = adu[t, max(ii - R_REC, 0):ii + R_REC + 1, max(jj - R_REC, 0):jj + R_REC + 1]
        f = dict(frame=t, adu_max=int(rec.max()), fondo_local_e=fondo, pico_e=float(img[ii, jj] - fondo), fotones_r10=s10,
                 x_clasico=r.x_real, y_clasico=r.y_real, x_c10=xc, y_c10=yc, x_c4=x4, y_c4=y4, x_1g=x1g, y_1g=y1g, sigma_1g=s1g,
                 x_refl=r.x_refl, y_refl=r.y_refl, x_refl_1g=xr, y_refl_1g=yr, z_clasico_nm=r.z_clasico_nm, **g2)
        for m in ("a45", "p3"):
            d = det[m][det[m].frame == t]
            dd = np.hypot(d.x_px - xc, d.y_px - yc)
            f[f"n_{m}_6px"] = int((dd <= 6).sum())
            c = cu[m][cu[m].frame == t].iloc[0]
            f[f"single_{m}_estado"] = c.estado
            f[f"single_{m}_x"], f[f"single_{m}_y"], f[f"single_{m}_z"] = c.x_px, c.y_px, c.z_nm
        filas.append(f)
    M = pd.DataFrame(filas)
    for k in ("c4", "1g", "clasico"):
        M[f"d_{k}_c10_px"] = np.hypot(M[f"x_{k}"] - M.x_c10, M[f"y_{k}"] - M.y_c10)
    M["d_medio_c10_px"] = np.hypot(M.medio_x - M.x_c10, M.medio_y - M.y_c10)
    for m in ("a45", "p3"):
        sx, sy = M[f"single_{m}_x"], M[f"single_{m}_y"]
        for k, (cx, cy) in {"c10": ("x_c10", "y_c10"), "1g": ("x_1g", "y_1g"), "L1": ("L1x", "L1y"), "L2": ("L2x", "L2y"),
                            "medio": ("medio_x", "medio_y")}.items():
            M[f"d_single_{m}_{k}_px"] = np.hypot(sx - M[cx], sy - M[cy])
    return M, e, det, cu, ref


def psf_simulada(zs, anillos):
    from config import cargar_config
    from data.simulacion import sim, config_simulador
    corrida = Path(sorted(glob.glob(str(RAIZ / "localizacion" / "corridas" / tpy.CORRIDA_A45)))[0])
    cfg = cargar_config(corrida / "config.yaml")
    cs = replace(config_simulador(cfg.datos, cfg.datos.seed_train), anillos_hacia_objetivo=anillos, usar_espejo=False,
                 usar_celula=False, recorte_pupila_real=False, recorte_pupila_reflejo=False)
    out = {}
    for z in zs:
        p = sim.psf_directa(cs, z)
        c = p.shape[0] // 2
        out[z] = p[c - R_REC:c + R_REC + 1, c - R_REC:c + R_REC + 1]
    return out


def recorte(img, x, y, r=R_REC):
    """Recorte (2r+1)^2 centrado en (x, y) con desplazamiento subpixel de Fourier."""
    from scipy.ndimage import shift
    ii, jj = int(round(y)), int(round(x))
    big = img[ii - r - 3:ii + r + 4, jj - r - 3:jj + r + 4]
    s = shift(big, (ii - y, jj - x), order=3, mode="nearest")
    return s[3:-3, 3:-3]


def figuras(M, e, det, cu, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SALIDA.mkdir(parents=True, exist_ok=True)
    # 1. montaje de cuadros 60-80: real (arriba) y reflejo (abajo)
    n = len(CUADROS_MONTAJE)
    fig, axs = plt.subplots(2, n, figsize=(2.15 * n, 4.9))
    for k, t in enumerate(CUADROS_MONTAJE):
        f = M[M.frame == t].iloc[0]
        for fila, (cx, cy) in enumerate(((f.x_c10, f.y_c10), (f.x_refl, f.y_refl))):
            ax = axs[fila, k]
            ii, jj = int(round(cy)), int(round(cx))
            r = 7
            sub = e[t, ii - r:ii + r + 1, jj - r:jj + r + 1]
            ax.imshow(sub, cmap="magma", extent=(jj - r - 0.5, jj + r + 0.5, ii + r + 0.5, ii - r - 0.5))
            if fila == 0:
                for m, mk, col in (("a45", "o", "#4ea1ff"), ("p3", "+", "#5ad15a")):
                    d = det[m][(det[m].frame == t) & (np.hypot(det[m].x_px - cx, det[m].y_px - cy) <= r)]
                    ax.plot(d.x_px, d.y_px, mk, mfc="none", color=col, ms=7, mew=1.3)
                if f.single_a45_estado == "aceptado":
                    ax.plot(f.single_a45_x, f.single_a45_y, "s", mfc="none", color="red", ms=11, mew=1.5)
                ax.plot(f.x_c10, f.y_c10, "x", color="w", ms=8, mew=2)
                ax.plot(f.x_1g, f.y_1g, "x", color="cyan", ms=7, mew=1.5)
                if np.isfinite(f.get("L1x", np.nan)):
                    ax.plot([f.L1x, f.L2x], [f.L1y, f.L2y], "-", color="yellow", lw=0.8)
                    ax.plot(f.L1x, f.L1y, ".", color="yellow", ms=7)
                    ax.plot(f.L2x, f.L2y, ".", color="yellow", ms=4)
                ax.set_title(f"t = {t}" + (" ←" if t == 68 else ""), fontsize=9)
            else:
                ax.plot(f.x_refl, f.y_refl, "x", color="w", ms=8, mew=2)
                ax.plot(f.x_refl_1g, f.y_refl_1g, "x", color="cyan", ms=7, mew=1.5)
            ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_ylabel("real (15 × 15 px)", fontsize=9)
    axs[1, 0].set_ylabel("reflejo", fontsize=9)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc="none", color="#4ea1ff", label="detecciones A45"),
         Line2D([], [], marker="+", ls="", color="#5ad15a", label="detecciones P3 fijo"),
         Line2D([], [], marker="s", ls="", mfc="none", color="red", label="elegida por single (A45)"),
         Line2D([], [], marker="x", ls="", color="w", mec="k", label="centroide r = 10 px (= par clásico)"),
         Line2D([], [], marker="x", ls="", color="cyan", label="ajuste de 1 gaussiana"),
         Line2D([], [], marker=".", ls="-", color="yellow", label="2 gaussianas: lóbulo 1 (grande) y 2")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=8, facecolor="0.85")
    fig.suptitle("Yeast6_1, canal derecho, cuadros 60–80 (e⁻): núcleo del real y reflejo", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(SALIDA / "fig_lobulo_montaje.png", dpi=220)
    plt.close(fig)
    # 2. series temporales
    t = M.frame
    fig, axs = plt.subplots(5, 1, figsize=(12, 13), sharex=True)
    ax = axs[0]
    ax.plot(t, M.fotones_r10 / 1000, "-k", label="fotones en r = 10 px (e⁻, miles)")
    ax.plot(t, M.pico_e / 100, "-", color="#d62728", label="pico sobre el fondo (e⁻ / 100)")
    ax.plot(t, M.fondo_local_e, "-", color="#7f7f7f", label="fondo local (e⁻/px)")
    ax.set_ylabel("señal"); ax.legend(fontsize=8)
    ax = axs[1]
    ax.plot(t, M.sep_px, "-o", ms=3, color="#9467bd", label="separación de los lóbulos [px]")
    ax.plot(t, M.flujo_21 * 4, "-o", ms=3, color="#ff7f0e", label="flujo L2/L1 × 4")
    ax.plot(t, M.sigma * 2, "-", color="#2ca02c", label="σ de cada lóbulo × 2 [px]")
    ax.set_ylabel("núcleo (2 gaussianas)"); ax.legend(fontsize=8)
    ax = axs[2]
    ax.plot(t, M.eje_deg, "o", ms=3, color="#9467bd", label="eje de los lóbulos [°]")
    ax.axhline(54.7, color="#9467bd", ls=":", lw=1, label="eje medio de resultados_psf_real (cuadros 0–29)")
    ax.set_ylabel("eje [°]"); ax.legend(fontsize=8)
    ax = axs[3]
    ax.plot(t, M.n_a45_6px, "o", ms=3, color="#1f77b4", label="detecciones de A45 a ≤ 6 px")
    ax.plot(t, M.n_p3_6px + 0.1, "+", ms=4, color="#2ca02c", label="ídem P3 fijo (+0.1)")
    ax.set_ylabel("n"); ax.legend(fontsize=8)
    ax = axs[4]
    for k, col, et in (("c10", "k", "centroide r = 10 (par clásico)"), ("1g", "c", "1 gaussiana"), ("L1", "#bcbd22", "lóbulo 1"),
                       ("L2", "#8c564b", "lóbulo 2")):
        ax.plot(t, M[f"d_single_a45_{k}_px"], "o", ms=3, color=col, label=f"single (A45) a {et}")
    ax.axvline(68, color="r", lw=0.8, ls=":")
    ax.set_ylabel("distancia [px]"); ax.set_xlabel("cuadro"); ax.legend(fontsize=8, ncol=2)
    for a in axs:
        a.axvspan(60, 80, color="0.9", zorder=0)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_lobulo_series.png", dpi=200)
    plt.close(fig)
    # 3. perfil: nucleo medio experimental frente a la PSF simulada
    med = {}
    for nom, (a, b) in {"cuadros 60–67": (60, 67), "cuadros 68–80": (68, 80)}.items():
        sel = M[(M.frame >= a) & (M.frame <= b)]
        rec = [recorte(e[int(r.frame)] - r.fondo_local_e, r.x_1g, r.y_1g) for _, r in sel.iterrows()]
        med[nom] = np.mean(rec, 0)
    sims = {(an, z): p for an in (False, True) for z, p in psf_simulada([-1700.0, -800.0], an).items()}
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.3))
    paneles = list(med.items()) + [(f"simulada z = {z / 1000:.1f} µm, anillos_hacia_objetivo = {an}", p) for (an, z), p in sims.items()]
    for ax, (nom, img) in zip(axs.flat[:6], paneles):
        ax.imshow(img / img.max(), cmap="magma", vmin=0, vmax=1)
        ax.set_title(nom, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    ax = axs.flat[6]
    r_ = np.hypot(*np.meshgrid(np.arange(-R_REC, R_REC + 1), np.arange(-R_REC, R_REC + 1)))
    for nom, img in paneles:
        rb = np.bincount(np.round(r_).astype(int).ravel(), (img / img.sum()).ravel()) / np.bincount(np.round(r_).astype(int).ravel())
        ax.plot(rb[:R_REC + 1], "-" if "cuadros" in nom else "--", label=nom.replace("anillos_hacia_objetivo", "anillos"))
    ax.set_yscale("log"); ax.set_xlabel("r [px]"); ax.set_ylabel("perfil radial (normalizado a suma 1)")
    ax.legend(fontsize=6)
    ax = axs.flat[7]
    eje = np.radians(np.nanmedian(M[(M.frame >= 60) & (M.frame <= 80)].eje_deg))
    u = np.arange(-R_REC, R_REC + 1)
    from scipy.ndimage import map_coordinates
    for nom, img in paneles:
        pr = map_coordinates(img / img.sum(), [R_REC + u * np.sin(eje), R_REC + u * np.cos(eje)], order=1)
        ax.plot(u, pr, "-" if "cuadros" in nom else "--", label=nom.replace("anillos_hacia_objetivo", "anillos"))
    ax.set_xlabel("posición a lo largo del eje de los lóbulos [px]"); ax.set_title("perfil por el eje de los lóbulos", fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_lobulo_psf.png", dpi=200)
    plt.close(fig)
    print(f"-> {SALIDA}/fig_lobulo_*.png")


def resumen(M):
    rng = {"0-59": (0, 59), "60-67": (60, 67), "68-80": (68, 80), "81-99": (81, 99)}
    filas = []
    for k, (a, b) in rng.items():
        s = M[(M.frame >= a) & (M.frame <= b)]
        filas.append(dict(cuadros=k, adu_max=int(s.adu_max.max()), fotones_r10=s.fotones_r10.median(), pico_e=s.pico_e.median(),
                          fondo_local_e=s.fondo_local_e.median(), sep_lobulos_px=s.sep_px.median(), flujo_L2_L1=s.flujo_21.median(),
                          eje_deg=s.eje_deg.median(), sigma_lobulo_px=s.sigma.median(), sigma_1g_px=s.sigma_1g.median(),
                          n_a45_6px=s.n_a45_6px.mean(), n_p3_6px=s.n_p3_6px.mean(),
                          c10_menos_clasico_px=s.d_clasico_c10_px.median(), c4_a_c10_px=s.d_c4_c10_px.median(),
                          g1_a_c10_px=s.d_1g_c10_px.median(), medio_a_c10_px=s.d_medio_c10_px.median(),
                          single_a45_a_c10=s.d_single_a45_c10_px.median(), single_a45_a_1g=s.d_single_a45_1g_px.median(),
                          single_a45_a_L1=s.d_single_a45_L1_px.median(), single_a45_a_L2=s.d_single_a45_L2_px.median(),
                          single_a45_en_L2=float((s.d_single_a45_L2_px < s.d_single_a45_L1_px).mean())))
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "diagnostico_lobulo_resumen.csv", index=False)
    print(R.T.to_string(header=False, float_format=lambda v: f"{v:.3g}"))


def main():
    M, e, det, cu, ref = medir()
    SALIDA.mkdir(parents=True, exist_ok=True)
    M.to_csv(SALIDA / "diagnostico_lobulo_por_cuadro.csv", index=False)
    resumen(M)
    figuras(M, e, det, cu, ref)


if __name__ == "__main__":
    main()
