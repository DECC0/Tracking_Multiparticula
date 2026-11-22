"""
Diagnostico (solo inferencia; sin entrenar, sin cambiar la PSF, P3 ni checkpoints): por que A45
da varias detecciones alrededor de la unica particula de Yeast6_1 (cuadros 60-80, sobre todo 68).

Partes:
    volumen     la salida de A45 (volumen V antes del postproc) en los cuadros 60-80 de la ventana de
                Yeast6_1: proyeccion maxima en z, maximos locales de V por umbral, y para cada par de
                detecciones cercanas el "valle" de V entre ellas (V minimo en el segmento / pico menor):
                valle ~1 = una sola mancha partida por el postproc; valle ~0 = la red ya da manchas separadas
    gemelo      un emisor + su reflejo renderizados EXACTAMENTE como generar_video (Espejo.reflejar,
                PSFRecortada.colocar con el recorte del real y del reflejo, fondo uniforme,
                aplicar_camara), con la config de datos de A45 (misma PSF esferica: 1.5 pi, anillos True)
                y la camara y la geometria de la ventana de Yeast6_1, en la posicion de la particula
                (24, 44) px; rejilla de fotones (5k, 15k, 40k) x fondo (2.3, 7, 15 e-/px) x z (-2 ... +2 um)
                x anillos_hacia_objetivo (True = el de A45; False = el otro signo, misma familia);
                10 realizaciones -> detecciones de A45 a <= 6 px del emisor
    entrada     la entrada normalizada de la red (robusta: (e - mediana) / 1.4826 MAD) en Yeast6_1 y en
                el gemelo: pico normalizado del emisor y MAD
    sensibilidad en Yeast6_1, cambios que no tocan la PSF: radio de supresion del postproc (3 -> 8 -> 12
                voxeles = 0.75 -> 2 -> 3 px), la linea del espejo supuesta (canal de distancia de A45)
                corrida +-15 px a lo largo de m, y el recorte (64 / 96 / 128 px, cambia la mediana y el MAD)
    hibrido     el emisor del gemelo (misma PSF de A45, N = 15000, sin reflejo propio) sumado en fotones a los
                cuadros 60-80 REALES de Yeast6_1 (fondo, autofluorescencia y ruido reales), en 3 puntos de la
                celula a 12-16 px de la particula: detecciones de A45 a <= 3 px del emisor insertado

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    LD_PRELOAD=$LD $PY figuras/diagnostico_multideteccion_yeast6_1.py    # ~3 min GPU -> figuras/diagnostico_multideteccion_yeast6_1/
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))

import tracking_p3_yeast6_1 as tpy  # noqa: E402

SALIDA = AQUI / "diagnostico_multideteccion_yeast6_1"
R_EMISOR_PX = 6.0
POS = (24.0, 44.0)                       # posicion tipica de la particula en la ventana (par clasico)
FOTONES = (5000.0, 15000.0, 40000.0)
FONDOS = (2.3, 7.0, 15.0)
ZS = (-2000.0, -1000.0, 0.0, 1000.0, 2000.0)
N_REP = 10
RATIO = 0.7


def sistema():
    import infer_p3 as ip3
    from utils import elegir_dispositivo
    dev = elegir_dispositivo("auto")
    S = ip3.cargar_sistema(0, "a45", dev)
    return S, dev


def geo_df(n, phi, p0, beta=45.0):
    return pd.DataFrame([[beta, phi, p0[0], p0[1]]] * n, columns=["espejo_angulo_eje_deg", "espejo_orientacion_deg",
                                                                 "espejo_punto_x_px", "espejo_punto_y_px"])


def correr(S, dev, imgs_adu, cs_cam, geo, postproc=None):
    """(V, detecciones) de A45 sobre imagenes (B, H, W) ADU."""
    from infer import predecir
    from postproc import detectar
    from utils import rejilla_de
    cfa = S["cfg_a45"]
    pp = postproc or cfa.postproc
    V = predecir(S["a45"], np.asarray(imgs_adu), cfa, cs_cam, dev, "fp16", geo)
    rej = rejilla_de(cfa, imgs_adu.shape[1], imgs_adu.shape[2])
    return V, detectar(V, rej, pp), rej


def valle(V2, rej, a, b, n=40):
    """V proyectado (max en z) a lo largo del segmento entre dos detecciones: min / min(picos)."""
    s = rej.s
    def vox(x):
        return (x + 0.5) * s - 0.5
    ts = np.linspace(0, 1, n)
    xs, ys = vox(a[0] + ts * (b[0] - a[0])), vox(a[1] + ts * (b[1] - a[1]))
    from scipy.ndimage import map_coordinates
    v = map_coordinates(V2, [ys, xs], order=1)
    return float(v.min() / max(min(v[0], v[-1]), 1e-9)), v


# ----------------------------------------------------------------------------

def parte_yeast(S, dev):
    import tifffile
    from data.simulacion import sim
    cs = sim.cargar_config(tpy.DATOS / "config.json")
    g = json.loads((tpy.DATOS / "config.json").read_text())["config"]
    phi, p0 = float(g["orientacion_espejo_deg"]), tuple(g["espejo_punto_px"])
    adu = tifffile.imread(tpy.DATOS / "yeast6_1_ventana.tif")
    ref = tpy.referencia()
    cuadros = np.arange(60, 81)
    V, det, rej = correr(S, dev, adu[cuadros].astype(np.float64), cs, geo_df(len(cuadros), phi, p0))
    V = V.cpu().numpy()
    filas, pares = [], []
    for i, t in enumerate(cuadros):
        r = ref[ref.frame == t].iloc[0]
        d = det[det.b == i]
        cerca = d[np.hypot(d.x_px - r.x_real, d.y_px - r.y_real) <= R_EMISOR_PX].sort_values("conf", ascending=False)
        V2 = V[i].max(0)
        filas.append(dict(frame=int(t), n_cerca=len(cerca), conf=list(cerca.conf.round(2)), z=list(cerca.z_nm.round(0))))
        c = cerca[["x_px", "y_px", "z_nm", "conf"]].to_numpy()
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                vv, _ = valle(V2, rej, c[a], c[b])
                pares.append(dict(frame=int(t), sep_px=float(np.hypot(*(c[a, :2] - c[b, :2]))), dz_nm=float(c[a, 2] - c[b, 2]),
                                  valle=vv))
    F, P = pd.DataFrame(filas), pd.DataFrame(pares)
    return dict(V=V, det=det, rej=rej, F=F, P=P, adu=adu, cuadros=cuadros, cs=cs, phi=phi, p0=p0, ref=ref)


def gemelo(S, dev, Y):
    """Emisor + reflejo renderizados como generar_video, misma config de A45, camara/geometria de Yeast6_1."""
    from data.simulacion import sim
    import psf_esferica_yeast6_1 as pe
    _, cs_a45, _ = pe.cfg_base()                          # config de datos de A45 (+ phi y p0 de la ventana)
    cam = Y["cs"]
    filas, entradas = [], []
    rng = np.random.default_rng(20261124)
    for anillos in (True, False):
        c = replace(cs_a45, anillos_hacia_objetivo=anillos, gain=cam.gain, offset=cam.offset, read_noise=cam.read_noise,
                    angulo_espejo_eje_deg=45.0, ratio_reflejo=RATIO)
        K = 208 if anillos else 128                        # K automatico del banco (CLAUDE.md: 208 con anillos True)
        psf = sim.PSFRecortada(c, K)
        esp = sim.Espejo(c)
        for N in FOTONES:
            for b in FONDOS:
                for z in ZS:
                    imgs = []
                    for _ in range(N_REP):
                        img = np.zeros((c.H, c.W))
                        x, y = POS[0] + rng.uniform(-0.5, 0.5), POS[1] + rng.uniform(-0.5, 0.5)
                        psf.colocar(img, x, y, z, N)
                        xr, yr, zr = esp.reflejar(np.array([[x, y, z]]))[0]
                        psf.colocar(img, xr, yr, zr, RATIO * N)
                        img += b
                        imgs.append((sim.aplicar_camara(img, c, rng), x, y, xr, yr))
                    adu = np.stack([q[0] for q in imgs]).astype(np.float64)
                    _, det, _ = correr(S, dev, adu, cam, geo_df(N_REP, Y["phi"], Y["p0"]))
                    for k, (_, x, y, xr, yr) in enumerate(imgs):
                        d = det[det.b == k]
                        dr = np.hypot(d.x_px - x, d.y_px - y)
                        cerca = d[dr <= R_EMISOR_PX]
                        filas.append(dict(anillos=anillos, N=N, fondo=b, z_nm=z, n_cerca=len(cerca),
                                          n_lejos=int(((dr > R_EMISOR_PX) & (np.hypot(d.x_px - xr, d.y_px - yr) > R_EMISOR_PX)).sum()),
                                          n_en_reflejo=int((np.hypot(d.x_px - xr, d.y_px - yr) <= R_EMISOR_PX).sum()),
                                          z_mejor=float(cerca.sort_values("conf").z_nm.iloc[-1]) if len(cerca) else np.nan))
                    entradas.append(dict(anillos=anillos, N=N, fondo=b, z_nm=z, **norm_stats(adu[0], cam, (x, y))))
    return pd.DataFrame(filas), pd.DataFrame(entradas)


def norm_stats(adu, cam, pos):
    from data.simulacion import sim
    e = sim.adu_a_electrones(adu, cam)
    med = np.median(e)
    mad = 1.4826 * np.median(np.abs(e - med))
    ii, jj = int(round(pos[1])), int(round(pos[0]))
    pico = (e[ii - 3:ii + 4, jj - 3:jj + 4].max() - med) / mad
    return dict(mediana_e=float(med), sigma_robusta_e=float(mad), pico_normalizado=float(pico))


def sensibilidad(S, dev, Y):
    cfa = S["cfg_a45"]
    cuadros, ref = Y["cuadros"], Y["ref"]
    adu = Y["adu"][cuadros].astype(np.float64)
    out = []

    def cuenta(det, dx=0.0, dy=0.0):
        n = []
        for i, t in enumerate(cuadros):
            r = ref[ref.frame == t].iloc[0]
            d = det[det.b == i]
            n.append(int((np.hypot(d.x_px + dx - r.x_real, d.y_px + dy - r.y_real) <= R_EMISOR_PX).sum()))
        return np.array(n)

    for rxy in (3, 8, 12):
        pp = replace(cfa.postproc, radio_xy_vox=rxy)
        _, det, _ = correr(S, dev, adu, Y["cs"], geo_df(len(cuadros), Y["phi"], Y["p0"]), pp)
        n = cuenta(det)
        out.append(dict(cambio=f"postproc radio_xy_vox = {rxy} ({rxy / 4:g} px)", media=n.mean(), frac_mas_de_1=(n > 1).mean()))
    m = np.array([np.cos(np.radians(Y["phi"])), np.sin(np.radians(Y["phi"]))])
    for dl in (-15.0, 15.0):
        p0 = (Y["p0"][0] + dl * m[0], Y["p0"][1] + dl * m[1])
        _, det, _ = correr(S, dev, adu, Y["cs"], geo_df(len(cuadros), Y["phi"], p0))
        n = cuenta(det)
        out.append(dict(cambio=f"linea del espejo corrida {dl:+g} px a lo largo de m", media=n.mean(), frac_mas_de_1=(n > 1).mean()))
    # recorte: 64 px alrededor de la particula (desde la ventana) y 128 px (desde el TIFF original)
    x0 = 0
    sub = adu[:, 12:76, 0:64]
    _, det, _ = correr(S, dev, sub, Y["cs"], geo_df(len(cuadros), Y["phi"], (Y["p0"][0] - x0, Y["p0"][1] - 12)))
    n = cuenta(det, 0.0, 12.0)
    out.append(dict(cambio="recorte de 64 px (filas 12-75, columnas 0-63)", media=n.mean(), frac_mas_de_1=(n > 1).mean()))
    g = json.loads((RAIZ / "localizacion" / "datos" / "yeast6_1" / "geometria.json").read_text())
    import analisis_datos_reales as adr
    video, _ = adr.cargar(tpy.TIF_DEF)
    X0, Y0 = g["ventana_x0"] - 16, g["ventana_y0"] - 16
    big = np.ascontiguousarray(video[:, :, g["corte"]:][cuadros][:, Y0:Y0 + 128, X0:X0 + 128]).astype(np.float64)
    del video
    _, det, _ = correr(S, dev, big, Y["cs"], geo_df(len(cuadros), Y["phi"], (Y["p0"][0] + 16, Y["p0"][1] + 16)))
    n = cuenta(det, -16.0, -16.0)
    out.append(dict(cambio="recorte de 128 px (16 px mas por lado)", media=n.mean(), frac_mas_de_1=(n > 1).mean()))
    return pd.DataFrame(out)


def hibrido(S, dev, Y, N=15000.0):
    """Emisor simulado (PSF de A45, z en -1 / 0 / +1 um) sumado a cuadros reales: el fondo, la autofluorescencia,
    el ruido y la camara son los de Yeast6_1; solo el emisor viene del modelo."""
    from data.simulacion import sim
    import psf_esferica_yeast6_1 as pe
    _, cs_a45, _ = pe.cfg_base()
    psf = sim.PSFRecortada(replace(cs_a45, angulo_espejo_eje_deg=45.0), 208)
    rng = np.random.default_rng(7)
    cam = Y["cs"]
    filas = []
    for (dx, dy) in ((12.0, 0.0), (0.0, 14.0), (10.0, 10.0)):
        for z in (-1000.0, 0.0, 1000.0):
            imgs, pos = [], []
            for t in Y["cuadros"]:
                r = Y["ref"][Y["ref"].frame == t].iloc[0]
                x, y = r.x_real + dx, r.y_real + dy
                extra = np.zeros(Y["adu"].shape[1:])
                psf.colocar(extra, x, y, z, N)
                e = rng.poisson(extra) / cam.gain                    # fotones del emisor -> ADU (el ruido real ya esta)
                imgs.append(Y["adu"][t].astype(np.float64) + e)
                pos.append((x, y))
            _, det, _ = correr(S, dev, np.stack(imgs), cam, geo_df(len(imgs), Y["phi"], Y["p0"]))
            for i, (x, y) in enumerate(pos):
                d = det[det.b == i]
                cerca = d[np.hypot(d.x_px - x, d.y_px - y) <= 3.0]
                filas.append(dict(dx=dx, dy=dy, z_nm=z, frame=int(Y["cuadros"][i]), n_cerca=len(cerca),
                                  z_mejor=float(cerca.sort_values("conf").z_nm.iloc[-1]) if len(cerca) else np.nan))
    return pd.DataFrame(filas)


def figura(Y, G):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cuadros = [64, 66, 68, 70, 74]
    fig, axs = plt.subplots(2, len(cuadros), figsize=(3.1 * len(cuadros), 6.2))
    from data.simulacion import sim
    e = sim.adu_a_electrones(Y["adu"].astype(float), Y["cs"])
    s = Y["rej"].s
    for k, t in enumerate(cuadros):
        i = int(np.flatnonzero(Y["cuadros"] == t)[0])
        r = Y["ref"][Y["ref"].frame == t].iloc[0]
        x0, y0 = int(round(r.x_real)) - 8, int(round(r.y_real)) - 8
        axs[0, k].imshow(e[t, y0:y0 + 17, x0:x0 + 17], cmap="magma", extent=(x0 - 0.5, x0 + 16.5, y0 + 16.5, y0 - 0.5))
        V2 = Y["V"][i].max(0)
        axs[1, k].imshow(V2[y0 * s:(y0 + 17) * s, x0 * s:(x0 + 17) * s], cmap="viridis",
                         extent=(x0 - 0.5, x0 + 16.5, y0 + 16.5, y0 - 0.5))
        d = Y["det"][Y["det"].b == i]
        for ax in axs[:, k]:
            ax.plot(d.x_px, d.y_px, "o", mfc="none", color="w", ms=9, mew=1.3)
            ax.set_xlim(x0 - 0.5, x0 + 16.5); ax.set_ylim(y0 + 16.5, y0 - 0.5)
            ax.set_xticks([]); ax.set_yticks([])
        axs[0, k].set_title(f"t = {t}: imagen (e⁻)", fontsize=9)
        axs[1, k].set_title(f"salida de A45 (máx. en z), {len(d[np.hypot(d.x_px - r.x_real, d.y_px - r.y_real) <= R_EMISOR_PX])} det.",
                            fontsize=9)
    fig.suptitle("Yeast6_1: imagen y volumen de A45 ANTES del postproc (círculos: detecciones después del postproc)", fontsize=10)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_volumen_60_80.png", dpi=200)
    plt.close(fig)
    # gemelo: detecciones por emisor
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, an in zip(axs, (True, False)):
        q = G[G.anillos == an].groupby(["N", "fondo", "z_nm"]).n_cerca.mean().reset_index()
        for (N, b), gg in q.groupby(["N", "fondo"]):
            ax.plot(gg.z_nm / 1000, gg.n_cerca, "-o", ms=3, label=f"N = {N / 1000:g}k, fondo = {b:g}")
        ax.axhline(1, color="k", lw=0.8)
        ax.set_title(f"gemelo simulado, anillos_hacia_objetivo = {an}" + (" (el de A45)" if an else " (otro signo)"), fontsize=9)
        ax.set_xlabel("z del emisor [µm]")
    axs[0].set_ylabel("detecciones de A45 a ≤ 6 px del emisor (media)")
    axs[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_gemelo.png", dpi=200)
    plt.close(fig)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    S, dev = sistema()
    Y = parte_yeast(S, dev)
    Y["F"].to_csv(SALIDA / "yeast_detecciones_60_80.csv", index=False)
    Y["P"].to_csv(SALIDA / "yeast_pares_valle.csv", index=False)
    print("Yeast6_1 cuadros 60-80: detecciones a <= 6 px de la particula:", Y["F"].n_cerca.value_counts().sort_index().to_dict())
    if len(Y["P"]):
        print("pares de detecciones cercanas: separacion px", Y["P"].sep_px.describe().round(2).to_dict())
        print("  valle de V entre ellas (min/pico menor):", Y["P"].valle.describe().round(3).to_dict())
        print("  |dz| entre ellas nm:", Y["P"].dz_nm.abs().describe().round(0).to_dict())
    G, E = gemelo(S, dev, Y)
    G.to_csv(SALIDA / "gemelo_detecciones.csv", index=False)
    print("\ngemelo simulado (misma PSF de A45 + camara/geometria de Yeast6_1): detecciones por emisor")
    print(G.groupby(["anillos", "N", "fondo"]).agg(n_cerca=("n_cerca", "mean"), frac_mas_de_1=("n_cerca", lambda v: (v > 1).mean()),
                                                   frac_0=("n_cerca", lambda v: (v == 0).mean()), n_lejos=("n_lejos", "mean"),
                                                   en_reflejo=("n_en_reflejo", "mean")).round(3).to_string())
    print(G.groupby(["anillos", "z_nm"]).agg(n_cerca=("n_cerca", "mean"), frac_mas_de_1=("n_cerca", lambda v: (v > 1).mean()),
                                             z_mejor=("z_mejor", "median")).round(2).to_string())
    ye = pd.DataFrame([norm_stats(Y["adu"][t].astype(float), Y["cs"], (Y["ref"].x_real[t], Y["ref"].y_real[t])) for t in Y["cuadros"]])
    E.to_csv(SALIDA / "gemelo_entrada.csv", index=False)
    ye.to_csv(SALIDA / "yeast_entrada.csv", index=False)
    print("\nentrada normalizada Yeast6_1 60-80:", ye.median().round(2).to_dict())
    print("gemelo (mediana por N y fondo):")
    print(E.groupby(["N", "fondo"])[["mediana_e", "sigma_robusta_e", "pico_normalizado"]].median().round(2).to_string())
    H = hibrido(S, dev, Y)
    H.to_csv(SALIDA / "hibrido_detecciones.csv", index=False)
    print("\nhibrido (emisor del modelo de A45 sumado a cuadros reales 60-80): detecciones a <= 3 px del insertado")
    print(H.groupby(["dx", "dy", "z_nm"]).agg(n_cerca=("n_cerca", "mean"), frac_mas_de_1=("n_cerca", lambda v: (v > 1).mean()),
                                              frac_0=("n_cerca", lambda v: (v == 0).mean()), z_mejor=("z_mejor", "median")).round(2).to_string())
    SE = sensibilidad(S, dev, Y)
    SE.to_csv(SALIDA / "yeast_sensibilidad.csv", index=False)
    print("\nsensibilidad en Yeast6_1 (cuadros 60-80): detecciones a <= 6 px de la particula")
    print(SE.round(3).to_string(index=False))
    figura(Y, G)
    print(f"-> {SALIDA}")


if __name__ == "__main__":
    main()
