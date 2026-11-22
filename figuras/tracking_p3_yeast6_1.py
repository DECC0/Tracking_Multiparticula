"""
Comprobacion externa CUALITATIVA del tracking 3D (A45 y P3 fijo, el mismo enlace de
localizacion/tracking_3d.py) en Yeast6_1, canal derecho. Yeast6_1 NO tiene GT: aqui no
hay metricas de exactitud, solo estadisticas descriptivas y comparaciones con la
referencia del par clasico (otra estimacion, no GT). Ver resultados/resultados_tracking_p3_yeast6_1.md.

Distinto de figuras/tracking_yeast6_1.py (red v2 s1, pipeline real <-> reflejo propio); de
ese analisis se reusan, sin cambios, la ventana y la geometria (cache
localizacion/datos/yeast6_1/geometria.json) y el par clasico (clasico.csv, y la z
triangulada con beta = 45 de notebooks/datos/yeast6_1_trayectoria.csv).

Partes:
    preparar   del TIFF original: canal derecho (x >= corte) y la ventana de 96 px de
               tracking_yeast6_1.py (comprobado contra su media_ventana.npy), como TIFF
               ImageJ (100 cuadros, finterval 0.1 s) + config.json del simulador con la config
               de datos de A45 y: camara medida (0.45 e-/ADU, offset 97.75 ADU, ruido de
               lectura 2.9 ADU; resultados_psf_real.md), beta = 45 (el de A45; medido 38-45 en
               resultados_datos_reales.md), phi = -169.9 (par clasico) y la linea del espejo en el
               borde de la franja (SUPUESTO de tracking_yeast6_1.py) -> DATOS/
    localizar  localizacion/infer_tracking_p3.py sobre ese TIFF (geometria, camara y dt de su
               config.json), --modelos p3 a45, enlace con los parametros elegidos en simulacion
               (browniano, max_gap 10, largo_min 8, r_chi 4.59, sigma (15.4, 15.7, 72.0) nm) y
               D = 0.08 um^2/s (D 3D del par clasico, tracking_yeast6_1). Sensibilidad (solo
               re-enlace con --detecciones-de): D 0.02 / 0.2 y sigma_xy = 100 nm (ruido lateral de
               la red en estos datos). Mismo tracker y parametros para A45 y P3.
    analisis   por modelo: pistas (numero, largo, duracion, rango axial), la pista principal
               (la mas larga): cobertura, cercania al real y al reflejo clasicos, suavidad (rms
               de dz y de la segunda diferencia), saltos (|dz| > 3 sigma robusta), D por MSD
               (tracking/metricas.d_msd, lags 1-4 con ordenada); z frente a la z triangulada del
               par clasico (NO independiente para P3, que tambien usa el reflejo); cuadros donde P3
               cambia z respecto de A45. HTML interactivos con figuras/tracking_interactivo.py
               -> figuras/tracking_p3_yeast6_1/, figuras/tracking_interactivo/yeast6_1_*

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    $PY figuras/tracking_p3_yeast6_1.py preparar [--tif RUTA]          # ~10 s (lee el TIFF de 306 MB)
    LD_PRELOAD=$LD $PY figuras/tracking_p3_yeast6_1.py localizar       # ~15 s GPU
    $PY figuras/tracking_p3_yeast6_1.py analisis
"""
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))       # primero: figuras/tracking_3d.py (otro script) no debe tapar al modulo

CACHE_V2 = RAIZ / "localizacion" / "datos" / "yeast6_1"            # de tracking_yeast6_1.py localizar (no se modifica)
DATOS = RAIZ / "localizacion" / "datos" / "yeast6_1_p3"
SALIDA = AQUI / "tracking_p3_yeast6_1"
TRAY_CLASICA = RAIZ / "notebooks" / "datos" / "yeast6_1_trayectoria.csv"
TIF_DEF = "/home/decar/Datos Alex/Yeast6_1_MMStack_Pos0.ome.tif"
CORRIDA_A45 = "hypatia_celula45fijo_b45_cerca_s0_*"
CAMARA = dict(gain=0.45, offset=97.75, read_noise=2.9)             # resultados_psf_real.md (medida)
BETA = 45.0
DT = 0.1
D_PRINCIPAL = 0.08                                                  # um^2/s, D 3D del par clasico (resultados_tracking_yeast6_1.md)
ENLACE = ["--movimiento", "browniano", "--max-gap", "10", "--largo-min", "8", "--r-chi", "4.59"]
SIGMA_SIM = ["15.449543872919822", "15.713179415394443", "71.98851187751418"]    # figuras/tracking_p3/tracking_p3_parametros.yaml
SENSIBILIDAD = {"D002": dict(D="0.02", sigma=SIGMA_SIM), "D02": dict(D="0.2", sigma=SIGMA_SIM),
                "sigma100": dict(D=str(D_PRINCIPAL), sigma=["100", "100", "71.98851187751418"])}
R_REF_PX = 3.0                    # "en el real / en el reflejo clasico": a <= 3 px (como tracking_yeast6_1.py)
K_SALTO = 3.0
UMBRAL_CAMBIO_NM = 100.0          # "P3 cambia z de forma relevante": |z_P3 - z_A45| > 100 nm


def _sha256(r):
    h = hashlib.sha256()
    with open(r, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# preparar
# ----------------------------------------------------------------------------

def preparar(tif):
    import glob
    import tifffile
    import analisis_datos_reales as adr
    from config import cargar_config
    from data.simulacion import sim, config_simulador
    g = json.loads((CACHE_V2 / "geometria.json").read_text())
    video, info = adr.cargar(tif)
    x0, y0, n = g["ventana_x0"], g["ventana_y0"], g["ventana"]
    ims = np.ascontiguousarray(video[:, :, g["corte"]:][:, y0:y0 + n, x0:x0 + n])
    del video
    ref = np.load(CACHE_V2 / "media_ventana.npy")
    assert np.allclose(ims[:10].mean(0), ref), "la ventana no coincide con la de tracking_yeast6_1.py"
    corrida = Path(sorted(glob.glob(str(RAIZ / "localizacion" / "corridas" / CORRIDA_A45)))[0])
    cfg = cargar_config(corrida / "config.yaml")
    q = np.array(g["q_px"]) - [x0, y0]                     # punto de la linea espejo / plano focal en la ventana
    cs = replace(config_simulador(cfg.datos, cfg.datos.seed_train), H=n, W=n, n_frames=len(ims), dt_s=DT, **CAMARA,
                 angulo_espejo_eje_deg=BETA, orientacion_espejo_deg=float(g["phi_deg"]), espejo_punto_px=(float(q[0]), float(q[1])))
    DATOS.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(DATOS / "yeast6_1_ventana.tif", ims, imagej=True, metadata={"axes": "TYX", "finterval": DT})
    sim.guardar_config(cs, DATOS / "config.json")
    origen = dict(tif=str(tif), tif_sha256=_sha256(tif), metadatos=info, canal="derecho", corte=g["corte"],
                  ventana=dict(x0=x0, y0=y0, lado=n), geometria=dict(beta_deg=BETA, phi_deg=g["phi_deg"], p0_ventana_px=q.tolist(),
                                                                     nota="beta = el de A45 (medido 38-45); phi del par clasico; "
                                                                          "linea en el borde de la franja: SUPUESTO"),
                  camara=CAMARA, dt_s=DT, config_datos=str(corrida / "config.yaml"),
                  verificacion="media de los cuadros 0-9 = localizacion/datos/yeast6_1/media_ventana.npy")
    (DATOS / "origen.yaml").write_text(yaml.safe_dump(origen, sort_keys=False, allow_unicode=True))
    print(f"Yeast6_1: {len(ims)} cuadros {n}x{n} (ventana ({x0}, {y0}) del canal derecho) -> {DATOS / 'yeast6_1_ventana.tif'}; "
          f"phi {g['phi_deg']:.1f}, p0 ({q[0]:.1f}, {q[1]:.1f}) px, beta {BETA}")


# ----------------------------------------------------------------------------
# localizar (infer_tracking_p3.py, sin cambios) y sensibilidad del enlace
# ----------------------------------------------------------------------------

def localizar():
    import infer_tracking_p3 as itp
    tif = DATOS / "yeast6_1_ventana.tif"
    itp.main([str(tif), "--modelos", "p3", "a45", "--D-um2-s", str(D_PRINCIPAL), "--sigma-loc-nm", *SIGMA_SIM, *ENLACE,
              "--procesos", "8", "--salida", str(DATOS / "salida")])
    for k, s in SENSIBILIDAD.items():                          # solo re-enlace de las mismas detecciones
        itp.main(["--detecciones-de", str(DATOS / "salida"), "--modelos", "p3", "a45", "--D-um2-s", s["D"],
                  "--sigma-loc-nm", *s["sigma"], *ENLACE, "--salida", str(DATOS / f"sens_{k}")])


# ----------------------------------------------------------------------------
# analisis (descriptivo; sin GT)
# ----------------------------------------------------------------------------

def referencia():
    """Par clasico en coordenadas de la ventana: real, reflejo y z triangulada (beta = 45). No es GT."""
    g = json.loads((CACHE_V2 / "geometria.json").read_text())
    c = pd.read_csv(CACHE_V2 / "clasico.csv")
    t = pd.read_csv(TRAY_CLASICA)[["frame", "z_clasico_nm"]]
    c = c.merge(t, on="frame")
    for e in ("real", "refl"):
        c[f"x_{e}"] -= g["ventana_x0"]
        c[f"y_{e}"] -= g["ventana_y0"]
    return c


def _robusta(v):
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def describir(tr, de, ref, px, T, d_msd):
    """Estadisticas descriptivas de las pistas de un modelo y de su pista principal."""
    res = dict(detecciones=len(de), enlazadas=int((de.track_id >= 0).sum()), pistas=int(tr.track_id.nunique()))
    dm = de.merge(ref, on="frame")
    en_real = np.hypot(dm.x_px - dm.x_real, dm.y_px - dm.y_real) <= R_REF_PX
    en_refl = np.hypot(dm.x_px - dm.x_refl, dm.y_px - dm.y_refl) <= R_REF_PX
    res.update(det_por_cuadro=len(de) / T, det_frac_en_real=float(en_real.mean()), det_frac_en_reflejo=float(en_refl.mean()),
               det_frac_otras=float((~en_real & ~en_refl).mean()), cuadros_con_real=float(dm[en_real].frame.nunique() / T))
    if not len(tr):
        return res, None
    lar = tr.groupby("track_id").frame.agg(["size", "min", "max"])
    rz = tr.groupby("track_id").z_um.agg(lambda z: z.max() - z.min()) * 1000
    res.update(largo_medio=float(lar["size"].mean()), largo_mediano=float(lar["size"].median()), largo_max=int(lar["size"].max()),
               duracion_media_s=float(((lar["max"] - lar["min"]) * DT).mean()), rango_z_medio_nm=float(rz.mean()))
    k = int(lar["size"].idxmax())
    p = tr[tr.track_id == k].sort_values("frame").merge(ref, on="frame", how="left")
    d_real = np.hypot(p.x_px - p.x_real, p.y_px - p.y_real)
    d_refl = np.hypot(p.x_px - p.x_refl, p.y_px - p.y_refl)
    # pistas sobre el reflejo clasico (el reflejo detectado como emisor real)
    m = tr.merge(ref, on="frame")
    sobre_refl = m.assign(r=np.hypot(m.x_px - m.x_refl, m.y_px - m.y_refl) <= R_REF_PX).groupby("track_id").r.mean()
    consec = np.diff(p.frame.to_numpy()) == 1
    dz = np.diff(p.z_nm.to_numpy())[consec]
    dxy = np.hypot(np.diff(p.x_px.to_numpy()), np.diff(p.y_px.to_numpy()))[consec] * px
    d2z = (p.z_nm.to_numpy()[2:] - 2 * p.z_nm.to_numpy()[1:-1] + p.z_nm.to_numpy()[:-2])[
        (np.diff(p.frame.to_numpy())[1:] == 1) & consec[:-1]] if len(p) > 2 else np.zeros(0)
    sz, sxy = _robusta(dz), _robusta(dxy)
    r = np.full((T, 3), np.nan)
    r[p.frame.to_numpy()] = np.c_[p.x_px * px, p.y_px * px, p.z_nm]
    sobre = (d_real <= R_REF_PX).to_numpy()                 # solo los puntos de la pista que estan sobre el real clasico
    ez = (p.z_nm - p.z_clasico_nm).to_numpy()[sobre]
    res.update(principal=k, principal_puntos=len(p), principal_cobertura=len(p) / T,
               principal_frac_en_real=float((d_real <= R_REF_PX).mean()), principal_frac_en_reflejo=float((d_refl <= R_REF_PX).mean()),
               pistas_sobre_reflejo=int((sobre_refl > 0.5).sum()),
               principal_rango_z_nm=float(p.z_nm.max() - p.z_nm.min()), principal_z_medio_nm=float(p.z_nm.mean()),
               rms_dz_nm=float(np.sqrt(np.mean(dz ** 2))), rms_d2z_nm=float(np.sqrt(np.mean(d2z ** 2))) if len(d2z) else np.nan,
               rms_dxy_nm=float(np.sqrt(np.mean(dxy ** 2))),
               saltos_z=int((np.abs(dz - np.median(dz)) > K_SALTO * sz).sum()), saltos_xy=int((dxy - np.median(dxy) > K_SALTO * sxy).sum()),
               D3_um2_s=d_msd(r, DT) / 1e6, Dxy_um2_s=d_msd(r[:, :2], DT) / 1e6, Dz_um2_s=d_msd(r[:, 2:], DT) / 1e6,
               n_sobre_real=int(sobre.sum()), z_menos_clasico_media_nm=float(np.nanmean(ez)),
               z_menos_clasico_sd_nm=float(np.nanstd(ez, ddof=1)),
               corr_z_clasico=float(pd.Series(p.z_nm.to_numpy()[sobre]).corr(pd.Series(p.z_clasico_nm.to_numpy()[sobre]))))
    return res, p


def analisis():
    from tracking_3d import _modulo_tracking
    import tracking_interactivo as ti
    d_msd = _modulo_tracking("metricas").d_msd
    SALIDA.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((DATOS / "salida" / "tracking.yaml").read_text())
    px, T = float(meta["pixel_nm"]), int(meta["secuencias"][0]["n_cuadros"])
    ref = referencia()
    filas, principal = [], {}
    for conf, carpeta in [("principal", DATOS / "salida")] + [(k, DATOS / f"sens_{k}") for k in SENSIBILIDAD]:
        for m in ("a45", "p3"):
            tr, de = pd.read_csv(carpeta / f"tracks_{m}.csv"), pd.read_csv(carpeta / f"detecciones_{m}.csv")
            r, p = describir(tr, de, ref, px, T, d_msd)
            prm = yaml.safe_load((carpeta / "tracking.yaml").read_text())["tracking"]
            filas.append(dict(configuracion=conf, modelo=m, paso_nm=prm["paso_nm"], sigma_loc_nm=str([round(s, 1) for s in prm["sigma_loc_nm"]]), **r))
            if conf == "principal":
                principal[m] = p
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "tracking_p3_yeast6_1_descriptivo.csv", index=False)
    cols = ["configuracion", "modelo", "det_por_cuadro", "det_frac_en_real", "det_frac_en_reflejo", "cuadros_con_real", "pistas",
            "largo_medio", "largo_max", "principal_cobertura", "principal_frac_en_real", "pistas_sobre_reflejo", "principal_rango_z_nm",
            "rms_dz_nm", "rms_d2z_nm", "saltos_z", "saltos_xy", "D3_um2_s", "Dxy_um2_s", "Dz_um2_s", "n_sobre_real",
            "z_menos_clasico_media_nm", "z_menos_clasico_sd_nm", "corr_z_clasico"]
    print(R[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # P3 frente a A45 cuadro a cuadro en las pistas principales (mismas detecciones laterales)
    a, p = principal["a45"], principal["p3"]
    c = a[["frame", "x_px", "y_px", "z_nm", "z_clasico_nm"]].merge(p[["frame", "x_px", "y_px", "z_nm"]], on="frame", suffixes=("_a45", "_p3"))
    c["dxy_px"] = np.hypot(c.x_px_a45 - c.x_px_p3, c.y_px_a45 - c.y_px_p3)
    c["dz_nm"] = c.z_nm_p3 - c.z_nm_a45
    c["cambia"] = c.dz_nm.abs() > UMBRAL_CAMBIO_NM
    c["mas_cerca_del_clasico"] = (c.z_nm_p3 - c.z_clasico_nm).abs() < (c.z_nm_a45 - c.z_clasico_nm).abs()
    c.to_csv(SALIDA / "tracking_p3_yeast6_1_cambios_z.csv", index=False)
    resumen_c = dict(pistas_principales=dict(cuadros_comunes=len(c), mismo_lateral=int((c.dxy_px < 0.05).sum()),
                                             dz_rms_nm=float(np.sqrt((c.dz_nm ** 2).mean())), cambia_mas_de_100nm=int(c.cambia.sum()),
                                             de_esos_mas_cerca_del_clasico=int((c.cambia & c.mas_cerca_del_clasico).sum())))
    # deteccion a deteccion (mismo cuadro y misma posicion lateral: P3 solo mueve z), sin pasar por el enlace
    da = pd.read_csv(DATOS / "salida" / "detecciones_a45.csv")
    dp = pd.read_csv(DATOS / "salida" / "detecciones_p3.csv")
    dd = da.merge(dp, on="frame", suffixes=("_a45", "_p3"))
    dd = dd[np.hypot(dd.x_px_a45 - dd.x_px_p3, dd.y_px_a45 - dd.y_px_p3) <= 0.05].merge(ref, on="frame")
    dd["dz_nm"] = dd.z_nm_p3 - dd.z_nm_a45
    dd["en_real"] = np.hypot(dd.x_px_a45 - dd.x_real, dd.y_px_a45 - dd.y_real) <= R_REF_PX
    dd["cambia"] = dd.dz_nm.abs() > UMBRAL_CAMBIO_NM
    dd["mas_cerca_del_clasico"] = (dd.z_nm_p3 - dd.z_clasico_nm).abs() < (dd.z_nm_a45 - dd.z_clasico_nm).abs()
    dd.to_csv(SALIDA / "tracking_p3_yeast6_1_cambios_por_deteccion.csv", index=False)
    for et, g in (("todas", dd), ("sobre_el_real", dd[dd.en_real])):
        resumen_c[f"detecciones_{et}"] = dict(
            pares=len(g), frac_de_las_a45=float(len(g) / len(da)) if et == "todas" else None, dz_igual_0=int((g.dz_nm == 0).sum()),
            dz_rms_nm=float(np.sqrt((g.dz_nm ** 2).mean())), dz_p95_abs_nm=float(g.dz_nm.abs().quantile(0.95)),
            cambia_mas_de_100nm=int(g.cambia.sum()), de_esos_mas_cerca_del_clasico=int((g.cambia & g.mas_cerca_del_clasico).sum()))
    (SALIDA / "tracking_p3_yeast6_1_cambios_resumen.yaml").write_text(yaml.safe_dump(resumen_c, sort_keys=False))
    print(resumen_c)
    figura(principal, ref, c, px)
    rutas = ti.exportar(DATOS / "salida", DATOS / "yeast6_1_ventana.tif", "yeast6_1", dt_s=DT)
    for k, r in rutas.items():
        print(f"{k}: {r}")


def figura(principal, ref, c, px):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tifffile
    from data.simulacion import sim
    imgs = tifffile.imread(DATOS / "yeast6_1_ventana.tif").astype(float)
    e = sim.adu_a_electrones(imgs, sim.cargar_config(DATOS / "config.json"))
    tr = pd.read_csv(DATOS / "salida" / "tracks_p3.csv")
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1.35, 1.35]))
    ax = axs[0]
    ax.imshow(e[:10].mean(0), cmap="gray")
    de = pd.read_csv(DATOS / "salida" / "detecciones_p3.csv")
    ax.plot(de.x_px, de.y_px, ".", ms=1.5, color="#8ecae6", alpha=0.6, label="todas las detecciones de P3")
    cm = plt.get_cmap("tab20")
    for i, (k, s) in enumerate(tr.groupby("track_id")):
        ax.plot(s.x_px, s.y_px, "-", lw=0.7, color=cm(i % 20), alpha=0.9)
    ax.plot(ref.x_real, ref.y_real, "-", color="w", lw=2.0, label="real (par clásico)")
    ax.plot(ref.x_refl, ref.y_refl, "-", color="#eda100", lw=2.0, label="reflejo (par clásico)")
    ax.set_title(f"Yeast6_1, ventana de 96 px: {tr.track_id.nunique()} pistas de P3 fijo", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
    ax = axs[1]
    for m, col, mk in (("a45", "#1f77b4", "x"), ("p3", "#2ca02c", "+")):
        p = principal[m]
        sobre = np.hypot(p.x_px - p.x_real, p.y_px - p.y_real) <= R_REF_PX
        et = "A45" if m == "a45" else "P3 fijo"
        ax.plot(p.frame[sobre] * DT, p.z_nm[sobre] / 1000, mk, ms=5, color=col, label=f"{et}, pista principal sobre el real")
        ax.plot(p.frame[~sobre] * DT, p.z_nm[~sobre] / 1000, mk, ms=4, color=col, alpha=0.3,
                label=f"{et}, pista principal fuera del real (> {R_REF_PX:.0f} px)")
    ax.plot(ref.frame * DT, ref.z_clasico_nm / 1000, "-", color="k", lw=1, label="z triangulada del par clásico (β = 45°; no es GT)")
    ax.set_xlabel("t [s]"); ax.set_ylabel("z [µm]"); ax.set_title("z(t) de la pista principal")
    ax.legend(fontsize=7)
    ax = axs[2]
    ax.axhline(0, color="k", lw=0.6)
    ax.bar(c.frame * DT, c.dz_nm, width=0.08, color=np.where(c.cambia, "#d62728", "0.6"))
    for v in (-UMBRAL_CAMBIO_NM, UMBRAL_CAMBIO_NM):
        ax.axhline(v, color="#d62728", ls=":", lw=0.8)
    ax.set_xlabel("t [s]"); ax.set_ylabel("z_P3 − z_A45 [nm]")
    ax.set_title(f"cambio de z por P3 (rojo: |Δz| > {UMBRAL_CAMBIO_NM:.0f} nm)")
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_p3_yeast6_1.png", dpi=300, bbox_inches="tight")
    print(f"-> {SALIDA / 'fig_tracking_p3_yeast6_1.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("preparar", "localizar", "analisis"))
    p.add_argument("--tif", default=TIF_DEF)
    a = p.parse_args()
    for parte in a.partes:
        {"preparar": lambda: preparar(a.tif), "localizar": localizar, "analisis": analisis}[parte]()


if __name__ == "__main__":
    main()
