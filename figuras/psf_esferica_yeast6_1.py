"""
Diagnostico (sin entrenar, sin PSF nueva): ¿puede el MISMO modelo de pupila esferica del simulador
(simulador_nuevo: fase a40 Z4^0, desenfoque q = signo_q z, recorte de pupila del real por el espejo,
blur e integracion sobre el pixel), con parametros fisicos adecuados, explicar el nucleo de la PSF de
Yeast6_1 (canal derecho), en particular en los cuadros 60-80?

Solo usa implementaciones existentes: sim.PSFRecortada (la del real con recorte_pupila_real, como
generar_video), sim.Config y la geometria de la ventana de tracking_p3_yeast6_1. Juegos de parametros
(todos ya existentes, ninguno nuevo):
    A45          el de entrenamiento de A45 (config.yaml de hypatia_celula45fijo_b45_cerca_s0):
                 amp_esferica 1.5 pi, anillos_hacia_objetivo True (cerca), beta 45, recorte del real
    cal_cerca    resultados_calibracion_pupila.md seccion 7, minimo 9: a40 = -4.113 (cerca), beta 50
    cal_cerca2   ídem, minimos 11-14: a40 = -6.42 (cerca), beta 47.9
    cal_lejos    ídem, minimo 0: a40 = +3.586 (lejos, anillos False), beta 50
(phi = el de la ventana, -169.9; a40 < 0 = cerca = anillos_hacia_objetivo True con amp = |a40|).

Partes (en un solo paso, ~2 min):
    convencion   psf(z, anillos True) = psf(-z, anillos False) con la imagen invertida r -> -r (sin
                 recorte; con recorte, la mascara se toma en -f y el recorte cae del mismo lado fisico)
    galeria      nucleo de la PSF del real con cada juego en z = -2.5 ... +2.5 um, y radio del
                 primer anillo / fraccion de energia en el nucleo frente a z
    ajuste       por cuadro (todos los cuadros; 60-80 destacados), en un disco de r = 10 px alrededor
                 del centroide del par clasico: modelo N psf(z, x, y) + fondo con N, fondo, x, y libres
                 en una rejilla de z (paso 100 nm, -3 a +3 um) y cada juego -> residuo relativo
                 R = |d - m| / |d - fondo| y la mejor z
    simetria     cota inferior independiente del modelo para cualquier PSF con simetria de rotacion
                 (toda pupila esferica sin recorte, cualquier a40, z o convencion): residuo de la propia
                 media azimutal del dato (centro optimizado), y la fraccion no axisimetrica de la senal,
                 corregida por el ruido (Poisson + lectura). La misma fraccion en las PSF simuladas del
                 juego A45 (con recorte) en todas las z dice cuanta asimetria puede dar el modelo actual.

    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/psf_esferica_yeast6_1.py      -> figuras/psf_esferica_yeast6_1/
"""
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))

import tracking_p3_yeast6_1 as tpy  # noqa: E402

SALIDA = AQUI / "psf_esferica_yeast6_1"
R_DISCO = 10
K = 41                                    # recorte de la PSF simulada [px]
Z_REJILLA = np.arange(-3000.0, 3001.0, 100.0)
JUEGOS = {"A45": dict(amp=1.5 * np.pi, anillos=True, beta=45.0),
          "cal_cerca": dict(amp=4.113, anillos=True, beta=50.0),
          "cal_cerca2": dict(amp=6.42, anillos=True, beta=47.9),
          "cal_lejos": dict(amp=3.586, anillos=False, beta=50.0)}


def cfg_base():
    from config import cargar_config
    from data.simulacion import sim, config_simulador
    corrida = Path(sorted(glob.glob(str(RAIZ / "localizacion" / "corridas" / tpy.CORRIDA_A45)))[0])
    cfg = cargar_config(corrida / "config.yaml")
    g = json.loads((tpy.DATOS / "config.json").read_text())["config"]
    cs = config_simulador(cfg.datos, cfg.datos.seed_train)
    cs = replace(cs, orientacion_espejo_deg=float(g["orientacion_espejo_deg"]), espejo_punto_px=tuple(g["espejo_punto_px"]),
                 usar_celula=False)
    return sim, cs, cfg


def psfs(sim, cs, juego, zs):
    """{z: PSF del real (K x K, centrada en K // 2), suma = fraccion de pupila} como generar_video con
    recorte_pupila_real."""
    j = JUEGOS[juego]
    c = replace(cs, amp_esferica=j["amp"], anillos_hacia_objetivo=j["anillos"], angulo_espejo_eje_deg=j["beta"])
    P = sim.PSFRecortada(c, K, recortar=True)
    return {z: P.psf(z) for z in zs}, P.fraccion


def disco(img, x, y, r=R_DISCO):
    H, W = img.shape
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    m = (X - x) ** 2 + (Y - y) ** 2 <= r * r
    return m, X[m], Y[m], img[m]


def ajustar(d, xs, ys, psf, x0, y0, var_lectura):
    """N psf(x - xc, y - yc) + B por minimos cuadrados ponderados (var ~ modelo + lectura). Devuelve
    (R, xc, yc, N, B, chi2)."""
    c = K // 2

    def modelo(p):
        xc, yc, N, B = p
        v = map_coordinates(psf, [ys - yc + c, xs - xc + c], order=3, mode="constant")
        return N * v + B

    w = 1 / np.sqrt(np.clip(d, 1, None) + var_lectura)
    p0 = [x0, y0, max(d.sum() - np.median(d) * len(d), 100), np.percentile(d, 20)]
    q = least_squares(lambda p: (modelo(p) - d) * w, p0, bounds=([x0 - 3, y0 - 3, 0, -50], [x0 + 3, y0 + 3, np.inf, np.inf]),
                      x_scale=[1, 1, p0[2], 5], max_nfev=200)
    m = modelo(q.x)
    R = np.linalg.norm(d - m) / np.linalg.norm(d - q.x[3])
    return R, q.x[0], q.x[1], q.x[2], q.x[3], float((q.fun ** 2).sum())


def media_azimutal(d, xs, ys, xc, yc):
    r = np.hypot(xs - xc, ys - yc)
    b = np.floor(r * 2).astype(int)                     # anillos de 0.5 px
    s = np.bincount(b, d) / np.maximum(np.bincount(b), 1)
    return s[b]


def simetria(d, xs, ys, x0, y0, var_lectura):
    """Residuo de la media azimutal del propio dato (centro optimizado) y fraccion no axisimetrica de la
    senal corregida por ruido: (|d - sim|^2 - sum var) / |d - fondo|^2."""
    def f(c):
        return ((d - media_azimutal(d, xs, ys, *c)) ** 2).sum()
    q = minimize(f, [x0, y0], method="Nelder-Mead", options=dict(xatol=0.01, fatol=1e-3))
    s = media_azimutal(d, xs, ys, *q.x)
    fondo = np.median(d[np.hypot(xs - q.x[0], ys - q.x[1]) > R_DISCO - 2])
    res2 = ((d - s) ** 2).sum()
    ruido = (np.clip(d, 0, None) + var_lectura).sum() * (1 - 1 / 8)          # la media azimutal absorbe ~1/8 del ruido
    senal2 = ((d - fondo) ** 2).sum()
    return dict(R_sim=np.sqrt(res2) / np.sqrt(senal2), frac_no_axisim=(res2 - ruido) / senal2, xc_sim=q.x[0], yc_sim=q.x[1])


def frac_no_axisim_modelo(psf, N, B, var_lectura):
    """La misma fraccion para una PSF simulada sin ruido (N fotones, fondo B), centrada en su centroide."""
    img = N * psf + B
    H = img.shape[0]
    Y, X = np.mgrid[0:H, 0:H].astype(float)
    c = K // 2
    m = (X - c) ** 2 + (Y - c) ** 2 <= R_DISCO ** 2
    d, xs, ys = img[m], X[m], Y[m]
    w = np.clip(d - B, 0, None)
    x0, y0 = (w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()
    q = minimize(lambda cc: ((d - media_azimutal(d, xs, ys, *cc)) ** 2).sum(), [x0, y0], method="Nelder-Mead",
                 options=dict(xatol=0.01, fatol=1e-6))
    s = media_azimutal(d, xs, ys, *q.x)
    return ((d - s) ** 2).sum() / ((d - B) ** 2).sum()


def _invertir(p):
    """Imagen invertida r -> -r alrededor del pixel central K // 2 del recorte de PSFRecortada (lado par)."""
    return np.roll(p[::-1, ::-1], 1, axis=(0, 1))


def convencion(sim, cs):
    """anillos_hacia_objetivo True en z frente a False en -z: sin recorte, iguales (PSF axisimetrica); con
    recorte, iguales con la imagen invertida r -> -r o sin invertir (dice de que lado cae el recorte)."""
    out = []
    for z in (-1500.0, -500.0, 800.0, 2000.0):
        a = sim.PSFRecortada(replace(cs, anillos_hacia_objetivo=True), K, recortar=False).psf(z)
        b = sim.PSFRecortada(replace(cs, anillos_hacia_objetivo=False), K, recortar=False).psf(-z)
        ar = sim.PSFRecortada(replace(cs, anillos_hacia_objetivo=True), K, recortar=True)
        br = sim.PSFRecortada(replace(cs, anillos_hacia_objetivo=False), K, recortar=True)
        pa, pb = ar.psf(z), br.psf(-z)
        out.append(dict(z_nm=z, sin_recorte_dif=float(np.abs(a - b).max() / a.max()),
                        sin_recorte_dif_invertida=float(np.abs(a - _invertir(b)).max() / a.max()),
                        con_recorte_dif=float(np.abs(pa - pb).max() / pa.max()),
                        con_recorte_dif_invertida=float(np.abs(pa - _invertir(pb)).max() / pa.max()),
                        fraccion_true=ar.fraccion, fraccion_false=br.fraccion))
    return pd.DataFrame(out)


def validar_asimetria(P, N, B, vl, n_rep=20, seed=0):
    """El estimador de la fraccion no axisimetrica sobre imagenes simuladas CON ruido (Poisson + lectura)
    del modelo A45 frente a su valor sin ruido: comprueba la correccion por ruido."""
    rng = np.random.default_rng(seed)
    filas = []
    for z in (-2000.0, -1000.0, 0.0, 1000.0, 2000.0):
        psf = P["A45"][z]
        H = psf.shape[0]
        Y, X = np.mgrid[0:H, 0:H].astype(float)
        c = K // 2
        m = (X - c) ** 2 + (Y - c) ** 2 <= R_DISCO ** 2
        v = [simetria(rng.poisson(N * psf + B)[m] + rng.normal(0, np.sqrt(vl), m.sum()), X[m], Y[m], c + 0.3, c - 0.2, vl)["frac_no_axisim"]
             for _ in range(n_rep)]
        filas.append(dict(z_nm=z, sin_ruido=frac_no_axisim_modelo(psf, N, B, vl), con_ruido_mediana=float(np.median(v)),
                          con_ruido_p90=float(np.percentile(v, 90))))
    return pd.DataFrame(filas)


def main():
    import tifffile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SALIDA.mkdir(parents=True, exist_ok=True)
    sim, cs, cfg = cfg_base()
    print(f"A45 (config de entrenamiento): mascara {cs.mascara}, amp_esferica {cs.amp_esferica:.4f} rad (= {cs.amp_esferica / np.pi:.3f} pi), "
          f"anillos_hacia_objetivo {cs.anillos_hacia_objetivo}, signo_q {cs.signo_q:+.0f}, NA {cs.NA}, n {cs.n_medio}, "
          f"lambda {cs.lambda_nm} nm, pixel {cs.pixel_nm:.2f} nm, blur_extra {cs.blur_extra_px} px, integrar_pixel {cs.integrar_pixel}, "
          f"recorte real/reflejo {cs.recorte_pupila_real}/{cs.recorte_pupila_reflejo}, beta {cs.angulo_espejo_eje_deg}, "
          f"z_rango {cs.z_rango_nm}")
    CV = convencion(sim, cs)
    CV.to_csv(SALIDA / "convencion.csv", index=False)
    print(CV.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    # PSF por juego en la rejilla de z
    P, frac = {}, {}
    for jg in JUEGOS:
        P[jg], frac[jg] = psfs(sim, cs, jg, Z_REJILLA)
    # datos
    e = sim.adu_a_electrones(tifffile.imread(tpy.DATOS / "yeast6_1_ventana.tif").astype(float), sim.cargar_config(tpy.DATOS / "config.json"))
    vl = float(sim._var_lectura_e2(sim.cargar_config(tpy.DATOS / "config.json")))
    ref = tpy.referencia()
    filas = []
    for t in range(len(e)):
        r = ref[ref.frame == t].iloc[0]
        m, xs, ys, d = disco(e[t], r.x_real, r.y_real)
        f = dict(frame=t, z_clasico_nm=r.z_clasico_nm, **simetria(d, xs, ys, r.x_real, r.y_real, vl))
        for jg in JUEGOS:
            res = [ajustar(d, xs, ys, P[jg][z], r.x_real, r.y_real, vl) for z in Z_REJILLA]
            Rs = np.array([q[0] for q in res])
            k = int(np.argmin(Rs))
            f.update({f"R_{jg}": Rs[k], f"z_{jg}": Z_REJILLA[k], f"N_{jg}": res[k][3], f"B_{jg}": res[k][4],
                      f"x_{jg}": res[k][1], f"y_{jg}": res[k][2]})
            f[f"Rz_{jg}"] = Rs
        filas.append(f)
        if t % 10 == 0:
            print(f"cuadro {t}: R_sim {f['R_sim']:.3f} no-axisim {f['frac_no_axisim']:.3f} | " +
                  ", ".join(f"{jg} R {f[f'R_{jg}']:.3f} z {f[f'z_{jg}']:+.0f}" for jg in JUEGOS), flush=True)
    M = pd.DataFrame([{k: v for k, v in f.items() if not k.startswith("Rz_")} for f in filas])
    M.to_csv(SALIDA / "ajuste_por_cuadro.csv", index=False)
    Rz = {jg: np.array([f[f"Rz_{jg}"] for f in filas]) for jg in JUEGOS}
    # asimetria que puede dar el modelo (A45, con recorte) en todas las z, con N y fondo tipicos de los cuadros 60-80
    s = M[(M.frame >= 60) & (M.frame <= 80)]
    N_t, B_t = float(s.N_A45.median()), float(s.B_A45.median())
    asim = pd.DataFrame([dict(juego=jg, z_nm=z, frac_no_axisim=frac_no_axisim_modelo(P[jg][z], N_t, B_t, vl))
                         for jg in JUEGOS for z in Z_REJILLA[::5]])
    asim.to_csv(SALIDA / "asimetria_modelo.csv", index=False)
    VA = validar_asimetria(P, N_t, B_t, vl)
    VA.to_csv(SALIDA / "validacion_asimetria.csv", index=False)
    print(f"validacion del estimador (N = {N_t:.0f}, fondo = {B_t:.1f} e-/px):")
    print(VA.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # resumen por tramo
    tramos = {"0-59": (0, 59), "60-67": (60, 67), "68-80": (68, 80), "81-99": (81, 99)}
    res = []
    for nom, (a, b) in tramos.items():
        q = M[(M.frame >= a) & (M.frame <= b)]
        fila = dict(cuadros=nom, R_mejor_axisimetrica=q.R_sim.median(), frac_no_axisim_dato=q.frac_no_axisim.median(),
                    frac_no_axisim_modelo_max=float(asim.frac_no_axisim.max()), z_clasico=q.z_clasico_nm.median())
        for jg in JUEGOS:
            fila[f"R_{jg}"] = q[f"R_{jg}"].median()
            fila[f"z_{jg}"] = q[f"z_{jg}"].median()
            fila[f"corr_z_{jg}_clasico"] = float(np.corrcoef(M[f"z_{jg}"], M.z_clasico_nm)[0, 1]) if nom == "0-59" else np.nan
        res.append(fila)
    RS = pd.DataFrame(res)
    RS.to_csv(SALIDA / "resumen.csv", index=False)
    print(RS.T.to_string(header=False, float_format=lambda v: f"{v:.3g}"))
    print("correlacion z ajustada (todos los cuadros) con la z triangulada clasica:",
          {jg: round(float(np.corrcoef(M[f"z_{jg}"], M.z_clasico_nm)[0, 1]), 3) for jg in JUEGOS})
    figuras(e, M, P, Rz, asim, ref)


def figuras(e, M, P, Rz, asim, ref):
    import matplotlib.pyplot as plt
    zs_gal = np.arange(-2500.0, 2501.0, 500.0)
    # 1. galeria
    fig, axs = plt.subplots(len(JUEGOS), len(zs_gal), figsize=(1.5 * len(zs_gal), 1.6 * len(JUEGOS)))
    c, r = K // 2, 8
    for i, jg in enumerate(JUEGOS):
        for k, z in enumerate(zs_gal):
            ax = axs[i, k]
            p = P[jg][z][c - r:c + r + 1, c - r:c + r + 1]
            ax.imshow(p ** 0.6, cmap="magma")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"z = {z / 1000:+.1f} µm", fontsize=8)
        j = JUEGOS[jg]
        axs[i, 0].set_ylabel(f"{jg}\na40 = {'-' if j['anillos'] else '+'}{j['amp']:.2f}\nβ = {j['beta']:g}°", fontsize=7)
    fig.suptitle("PSF del real (modelo del simulador, con recorte del espejo; intensidad^0.6), 17 × 17 px", fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_galeria_psf.png", dpi=200)
    plt.close(fig)
    # 2. mejores ajustes en cuadros 60-80
    cuadros = [60, 64, 66, 68, 70, 74, 78]
    fig, axs = plt.subplots(1 + len(JUEGOS), len(cuadros), figsize=(1.9 * len(cuadros), 1.9 * (1 + len(JUEGOS))))
    for k, t in enumerate(cuadros):
        f = M[M.frame == t].iloc[0]
        xc, yc = ref.x_real[t], ref.y_real[t]
        ii, jj = int(round(yc)), int(round(xc))
        sub = e[t, ii - 8:ii + 9, jj - 8:jj + 9]
        vmax = sub.max()
        axs[0, k].imshow(sub, cmap="magma", vmax=vmax)
        axs[0, k].set_title(f"dato t = {t}\nno axisim. {f.frac_no_axisim:.2f}", fontsize=7)
        for i, jg in enumerate(JUEGOS, 1):
            Y, X = np.mgrid[ii - 8:ii + 9, jj - 8:jj + 9].astype(float)
            psf = P[jg][f[f"z_{jg}"]]
            v = map_coordinates(psf, [Y - f[f"y_{jg}"] + K // 2, X - f[f"x_{jg}"] + K // 2], order=3, mode="constant")
            axs[i, k].imshow(f[f"N_{jg}"] * v + f[f"B_{jg}"], cmap="magma", vmax=vmax)
            axs[i, k].set_title(f"{jg}: z {f[f'z_{jg}'] / 1000:+.1f} µm, R {f[f'R_{jg}']:.2f}", fontsize=7)
    for a in axs.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Yeast6_1 (canal derecho, e⁻) y el mejor ajuste de cada juego de parámetros (misma escala de color)", fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_ajustes_60_80.png", dpi=200)
    plt.close(fig)
    # 3. series y asimetria
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    t = M.frame
    ax = axs[0]
    ax.plot(t, M.R_sim, "-k", lw=1.5, label="cota: mejor PSF axisimétrica posible (media azimutal del propio dato)")
    for jg, col in zip(JUEGOS, ("#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e")):
        ax.plot(t, M[f"R_{jg}"], "-", color=col, lw=1, label=f"modelo {jg} (mejor z)")
    ax.axvspan(60, 80, color="0.92", zorder=0)
    ax.set_ylabel("residuo relativo R"); ax.set_xlabel("cuadro"); ax.legend(fontsize=7)
    ax = axs[1]
    ax.plot(t, M.z_clasico_nm / 1000, "-k", lw=1.5, label="z triangulada clásica (β = 45°, línea supuesta; no es GT)")
    for jg, col in zip(JUEGOS, ("#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e")):
        ax.plot(t, M[f"z_{jg}"] / 1000, ".", color=col, ms=4, label=f"z del mejor ajuste, {jg}")
    ax.axvspan(60, 80, color="0.92", zorder=0)
    ax.set_ylabel("z [µm]"); ax.set_xlabel("cuadro"); ax.legend(fontsize=7, ncol=2)
    ax = axs[2]
    for jg, col in zip(JUEGOS, ("#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e")):
        a = asim[asim.juego == jg]
        ax.plot(a.z_nm / 1000, a.frac_no_axisim, "-o", ms=3, color=col, label=f"modelo {jg} (sin ruido, con recorte)")
    q = M[(M.frame >= 60) & (M.frame <= 80)].frac_no_axisim
    ax.axhspan(q.quantile(0.25), q.quantile(0.75), color="r", alpha=0.2, label="dato, cuadros 60–80 (cuartiles; corregida por ruido)")
    q = M[M.frame < 60].frac_no_axisim
    ax.axhspan(q.quantile(0.25), q.quantile(0.75), color="k", alpha=0.12, label="dato, cuadros 0–59")
    ax.set_xlabel("z del modelo [µm]"); ax.set_ylabel("fracción no axisimétrica de la señal"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_residuo_z_asimetria.png", dpi=200)
    plt.close(fig)
    print(f"-> {SALIDA}/fig_*.png")


if __name__ == "__main__":
    main()
