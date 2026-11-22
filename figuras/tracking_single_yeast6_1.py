"""
Modo single (localizacion/tracking_single.py) en Yeast6_1, canal derecho: comprobacion
CUALITATIVA y descriptiva (Yeast6_1 no tiene GT). Las detecciones de A45 y P3 fijo son las
mismas de figuras/tracking_p3_yeast6_1.py (localizacion/datos/yeast6_1_p3/salida, sin volver a
correr las redes); aqui solo cambia el tracking: una unica trayectoria en vez de multiples pistas.
El par clasico (real, reflejo y z triangulada con beta = 45) es otra estimacion, NO GT: solo se usa
para describir, nunca en el tracker. Ver resultados/resultados_tracking_single.md (seccion Yeast6_1).

Partes:
    manchas   detector clasico (infer_p3.manchas_clasicas: DoG + gaussiana, k = 3, r = 2; el corte
              snr >= 4.5 lo aplica tracking_single) sobre la ventana, con la camara de su config.json
              -> localizacion/datos/yeast6_1_single/manchas.csv
    single    infer_tracking_p3.py --detecciones-de .../yeast6_1_p3/salida --modo-tracking single con los
              parametros elegidos en simulacion (figuras/tracking_single/tracking_single_parametros.yaml:
              umbral_posterior; sigma_loc de tracking_p3) y D = 0.08 um^2/s (el de tracking_p3_yeast6_1,
              del par clasico), inicializacion automatica (principal). Variantes (re-enlaces de las mismas
              detecciones; ninguna se elige por su parecido con el par clasico):
                roi        ROI de 5 px en el cuadro 0 alrededor de (x, y) redondeados al pixel de la
                           mancha mas brillante del cuadro 0 (indica que particula seguir; no usa el par clasico)
                sin_espejo sin la evidencia del espejo
                D002, D02  D = 0.02 y 0.2 um^2/s
                sigma100   sigma_xy = 100 nm (ruido lateral de la red en estos datos)
              -> localizacion/datos/yeast6_1_single/<variante>/
    analisis  por modelo y variante: cuadros aceptados / ambiguos / sin asignar / sin detecciones;
              aceptadas sobre el real clasico (<= 3 px), sobre el reflejo clasico, en otro lugar;
              descartadas por clase; suavidad, saltos y D por MSD de la trayectoria; z frente a la z
              triangulada clasica (NO independiente para P3); A45 frente a P3 cuadro a cuadro; figura
              estatica y HTML interactivos -> figuras/tracking_single_yeast6_1/, figuras/tracking_interactivo/yeast6_1_single_*

    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/tracking_single_yeast6_1.py manchas single analisis      # ~20 s, sin GPU
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))       # primero: figuras/tracking_3d.py (otro script) no debe tapar al modulo

import tracking_p3_yeast6_1 as tpy  # noqa: E402  (ventana, referencia clasica, constantes)

DATOS_P3 = tpy.DATOS                                  # detecciones de A45 y P3 (no se modifican)
DATOS = RAIZ / "localizacion" / "datos" / "yeast6_1_single"
SALIDA = AQUI / "tracking_single_yeast6_1"
PARAMS_SIM = AQUI / "tracking_single" / "tracking_single_parametros.yaml"
SEC = "yeast6_1_ventana.tif"
R_REF_PX = tpy.R_REF_PX
DT = tpy.DT
VARIANTES = {"auto": dict(D=tpy.D_PRINCIPAL, sigma=tpy.SIGMA_SIM, extra=[]),
             "roi": dict(D=tpy.D_PRINCIPAL, sigma=tpy.SIGMA_SIM, extra=["roi"]),
             "sin_espejo": dict(D=tpy.D_PRINCIPAL, sigma=tpy.SIGMA_SIM, extra=["--sin-espejo"]),
             "D002": dict(D=0.02, sigma=tpy.SIGMA_SIM, extra=[]),
             "D02": dict(D=0.2, sigma=tpy.SIGMA_SIM, extra=[]),
             "sigma100": dict(D=tpy.D_PRINCIPAL, sigma=["100", "100", tpy.SIGMA_SIM[2]], extra=[])}
ETQ = {"a45": "A45", "p3": "P3 fijo"}


def manchas():
    import tifffile
    import infer_p3 as ip3
    from data.simulacion import sim
    imgs = tifffile.imread(DATOS_P3 / SEC)
    cs = sim.cargar_config(DATOS_P3 / "config.json")
    m = ip3.manchas_clasicas(imgs, cs, 8)
    m.insert(0, "frame", m.pop("video_id").astype(int))
    m.insert(0, "secuencia", SEC)
    DATOS.mkdir(parents=True, exist_ok=True)
    m.to_csv(DATOS / "manchas.csv", index=False)
    print(f"{len(m)} manchas ({(m.snr >= 4.5).sum()} con snr >= 4.5) en {len(imgs)} cuadros -> {DATOS / 'manchas.csv'}")


def roi_automatica():
    """(x, y) [px] redondeados de la mancha clasica mas brillante (fotones) del cuadro 0: una indicacion
    de que particula seguir tomada de la imagen, no del par clasico."""
    m = pd.read_csv(DATOS / "manchas.csv")
    m = m[(m.frame == 0) & (m.snr >= 4.5)]
    f = m.loc[m.fotones.idxmax()]
    return float(round(f.x_px)), float(round(f.y_px))


def single():
    import infer_tracking_p3 as itp
    u = yaml.safe_load(PARAMS_SIM.read_text())["umbral_posterior"]
    for nombre, v in VARIANTES.items():
        extra = list(v["extra"])
        if "roi" in extra:
            x, y = roi_automatica()
            extra = ["--roi", str(x), str(y), "5"]
        itp.main(["--detecciones-de", str(DATOS_P3 / "salida"), "--modelos", "p3", "a45", "--modo-tracking", "single",
                  "--D-um2-s", str(v["D"]), "--sigma-loc-nm", *v["sigma"], "--umbral-posterior", str(u),
                  "--manchas", str(DATOS / "manchas.csv"), *extra, "--salida", str(DATOS / nombre)])


# ----------------------------------------------------------------------------
# analisis (descriptivo; sin GT)
# ----------------------------------------------------------------------------

def _robusta(v):
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def describir(carpeta, m, ref, px, d_msd):
    cu = pd.read_csv(carpeta / f"cuadros_single_{m}.csv")
    de = pd.read_csv(carpeta / f"detecciones_{m}.csv")
    y = yaml.safe_load((carpeta / "tracking.yaml").read_text())
    dg = y["single"]["diagnostico"][m][SEC]
    e = cu.estado.value_counts()
    r = dict(cuadros_aceptados=int(e.get("aceptado", 0)), cuadros_ambiguos=int(e.get("ambiguo", 0)),
             cuadros_sin_asignar=int(e.get("sin_asignar", 0)), cuadros_sin_detecciones=int(e.get("sin_detecciones", 0)),
             margen_nats=dg.get("margen"), p_det_estimada=dg.get("p_det"), espurias_por_cuadro=dg.get("n_c"),
             eps_z_estimada=dg.get("eps_z"), frac_a_S=dg.get("frac_a_S"), frac_a_C=dg.get("frac_a_C"),
             frac_b_S=dg.get("frac_b_S"), frac_b_C=dg.get("frac_b_C"))
    a = cu[cu.estado == "aceptado"].merge(ref, on="frame", how="left")
    dr = np.hypot(a.x_px - a.x_real, a.y_px - a.y_real)
    df = np.hypot(a.x_px - a.x_refl, a.y_px - a.y_refl)
    en_r, en_f = dr <= R_REF_PX, df <= R_REF_PX
    r.update(acept_en_real=int(en_r.sum()), acept_en_reflejo=int(en_f.sum()), acept_otro=int((~en_r & ~en_f).sum()),
             dist_real_mediana_px=float(dr.median()), dist_real_p90_px=float(dr.quantile(0.9)), dist_real_max_px=float(dr.max()),
             posterior_min=float(a.posterior.min()), posterior_mediana=float(a.posterior.median()))
    # descartadas
    dd = de[de.track_id < 0].merge(ref, on="frame", how="left")
    ddr = np.hypot(dd.x_px - dd.x_real, dd.y_px - dd.y_real)
    ddf = np.hypot(dd.x_px - dd.x_refl, dd.y_px - dd.y_refl)
    r.update(descartadas=len(dd), descartadas_en_real=int((ddr <= R_REF_PX).sum()), descartadas_en_reflejo=int((ddf <= R_REF_PX).sum()),
             descartadas_otro=int(((ddr > R_REF_PX) & (ddf > R_REF_PX)).sum()))
    # trayectoria
    T = len(cu)
    pos = np.full((T, 3), np.nan)
    pos[a.frame.to_numpy()] = np.c_[a.x_px * px, a.y_px * px, a.z_nm]
    consec = np.isfinite(pos[1:, 0]) & np.isfinite(pos[:-1, 0])
    dxy = np.hypot(*(pos[1:, :2] - pos[:-1, :2]).T)[consec]
    dz = (pos[1:, 2] - pos[:-1, 2])[consec]
    sxy, sz = _robusta(dxy), _robusta(dz)
    r.update(rms_dxy_nm=float(np.sqrt(np.mean(dxy ** 2))), rms_dz_nm=float(np.sqrt(np.mean(dz ** 2))),
             saltos_xy=int((dxy - np.median(dxy) > tpy.K_SALTO * sxy).sum()), saltos_z=int((np.abs(dz - np.median(dz)) > tpy.K_SALTO * sz).sum()),
             Dxy_um2_s=d_msd(pos[:, :2], DT) / 1e6, Dz_um2_s=d_msd(pos[:, 2:], DT) / 1e6,
             z_media_nm=float(a.z_nm.mean()), z_sd_nm=float(a.z_nm.std()), z_rango_nm=float(a.z_nm.max() - a.z_nm.min()))
    ez = (a.z_nm - a.z_clasico_nm)[en_r]
    r.update(n_sobre_real=int(en_r.sum()), z_menos_clasico_media_nm=float(ez.mean()), z_menos_clasico_sd_nm=float(ez.std()),
             corr_z_clasico=float(pd.Series(a.z_nm[en_r].to_numpy()).corr(pd.Series(a.z_clasico_nm[en_r].to_numpy()))))
    return r, cu, de, a


def analisis():
    from tracking_3d import _modulo_tracking
    import tracking_interactivo as ti
    d_msd = _modulo_tracking("metricas").d_msd
    SALIDA.mkdir(parents=True, exist_ok=True)
    px = float(yaml.safe_load((DATOS_P3 / "salida" / "tracking.yaml").read_text())["pixel_nm"])
    ref = tpy.referencia()
    filas, prin = [], {}
    for nombre in VARIANTES:
        for m in ("a45", "p3"):
            r, cu, de, a = describir(DATOS / nombre, m, ref, px, d_msd)
            filas.append(dict(variante=nombre, modelo=m, **r))
            if nombre == "auto":
                prin[m] = (cu, de, a)
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "tracking_single_yeast6_1_descriptivo.csv", index=False)
    print(R.T.to_string(header=False, float_format=lambda v: f"{v:.3g}"))
    # multi (la referencia del mismo tracking multiparticula, tracking_p3_yeast6_1): numero de pistas
    mul = pd.read_csv(tpy.SALIDA / "tracking_p3_yeast6_1_descriptivo.csv")
    mul = mul[mul.configuracion == "principal"][["modelo", "pistas", "largo_max", "principal_cobertura", "principal_frac_en_real"]]
    # A45 frente a P3 cuadro a cuadro (principal)
    ca, cp = prin["a45"][0], prin["p3"][0]
    c = ca.merge(cp, on="frame", suffixes=("_a45", "_p3"))
    ambos = (c.estado_a45 == "aceptado") & (c.estado_p3 == "aceptado")
    mismo = ambos & (np.hypot(c.x_px_a45 - c.x_px_p3, c.y_px_a45 - c.y_px_p3) <= 0.05)
    dz = (c.z_nm_p3 - c.z_nm_a45)[mismo]
    comp = dict(cuadros_ambos_aceptados=int(ambos.sum()), misma_deteccion_lateral=int(mismo.sum()),
                distinta_deteccion=int((ambos & ~mismo).sum()), solo_a45=int(((c.estado_a45 == "aceptado") & (c.estado_p3 != "aceptado")).sum()),
                solo_p3=int(((c.estado_p3 == "aceptado") & (c.estado_a45 != "aceptado")).sum()),
                dz_p3_menos_a45_rms_nm=float(np.sqrt((dz ** 2).mean())), dz_igual_0=int((dz == 0).sum()),
                dz_mayor_100nm=int((dz.abs() > 100).sum()),
                multi_referencia=mul.to_dict("records"))
    (SALIDA / "tracking_single_yeast6_1_a45_p3.yaml").write_text(yaml.safe_dump(comp, sort_keys=False, allow_unicode=True))
    print(comp)
    figura(prin, ref, px)
    # interactivos
    trs = {m: pd.read_csv(DATOS / "auto" / f"tracks_{m}.csv").merge(prin[m][1][["det_id", "posterior"]], on="det_id", how="left")
           for m in ("a45", "p3")}
    rc = ref.assign(x_um=ref.x_real * px / 1000, y_um=ref.y_real * px / 1000, z_um=ref.z_clasico_nm / 1000)
    f3 = ti.single_3d(trs, rc, "Yeast6_1, modo single: trayectoria única de A45 y P3 fijo (sin GT)",
                      nombre_ref="par clásico: real con z triangulada (β = 45°; no es GT)")
    rutas = [ti.guardar_html(f3, ti.SALIDA / "yeast6_1_single_3d.html")]
    imgs, unidad = ti.imagenes_e(DATOS_P3 / SEC)
    for m in ("a45", "p3"):
        de = prin[m][1]
        rutas.append(ti.guardar_html(ti.visor_temporal(imgs, trs[m], de, f"Yeast6_1, modo single, {ETQ[m]}: aceptada (color) y "
                                                       f"descartadas (x gris), imagen en {unidad}", dt_s=DT),
                                     ti.SALIDA / f"yeast6_1_single_visor_{m}.html"))
    for r_ in rutas:
        print(f"-> {r_}")


def figura(prin, ref, px):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tifffile
    from data.simulacion import sim
    imgs = tifffile.imread(DATOS_P3 / SEC).astype(float)
    e = sim.adu_a_electrones(imgs, sim.cargar_config(DATOS_P3 / "config.json"))
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.15, 1, 1])
    cols = {"a45": "#1f77b4", "p3": "#2ca02c"}
    ax = fig.add_subplot(gs[0:3, 0])
    cu, de, a = prin["p3"]
    ax.imshow(e[:10].mean(0), cmap="gray")
    dd = de[de.track_id < 0]
    ax.plot(dd.x_px, dd.y_px, "x", ms=3, color="#ff9896", alpha=0.7, label=f"descartadas por single ({len(dd)})")
    sc = ax.scatter(a.x_px, a.y_px, c=a.frame * DT, s=10, cmap="viridis", zorder=3, label=f"aceptadas ({len(a)} cuadros)")
    ax.plot(ref.x_real, ref.y_real, "-", color="w", lw=1.2, label="real (par clásico; no es GT)")
    ax.plot(ref.x_refl, ref.y_refl, "-", color="#eda100", lw=1.2, label="reflejo (par clásico)")
    fig.colorbar(sc, ax=ax, fraction=0.04, label="t [s]")
    ax.set_title("Yeast6_1, P3 fijo + modo single: detecciones aceptadas y descartadas", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    t = ref.frame * DT
    for i, (c, cr, et, esc) in enumerate((("x_px", "x_real", "x [µm]", px / 1000), ("y_px", "y_real", "y [µm]", px / 1000),
                                         ("z_nm", "z_clasico_nm", "z [µm]", 1 / 1000))):
        ax = fig.add_subplot(gs[i, 1:])
        ax.plot(t, ref[cr] * esc, "-", color="k", lw=1, label="par clásico (z triangulada con β = 45°; no es GT)" if i == 2 else "par clásico")
        for m in ("a45", "p3"):
            cu, de, a = prin[m]
            ax.plot(a.frame * DT, a[c] * esc, "o" if m == "a45" else "+", ms=4, mfc="none", color=cols[m], label=f"{ETQ[m]} + single")
            hue = cu[cu.estado != "aceptado"].frame.to_numpy()
            for f in hue:
                ax.axvspan(f * DT - 0.05, f * DT + 0.05, ymin=0 if m == "a45" else 0.5, ymax=0.5 if m == "a45" else 1,
                           color=cols[m], alpha=0.15, lw=0)
        ax.set_ylabel(et)
        if i == 0:
            ax.set_title("x(t), y(t), z(t) de la trayectoria única (franjas: cuadros sin posición aceptada; abajo A45, arriba P3)",
                         fontsize=9)
        if i == 2:
            ax.set_xlabel("t [s]")
            ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_single_yeast6_1.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {SALIDA / 'fig_tracking_single_yeast6_1.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("manchas", "single", "analisis"))
    a = p.parse_args()
    for parte in a.partes:
        {"manchas": manchas, "single": single, "analisis": analisis}[parte]()


if __name__ == "__main__":
    main()
