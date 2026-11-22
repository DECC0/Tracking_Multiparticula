"""
Variante EXPERIMENTAL separada (tracking/seguimiento_clasico.py): seguimiento clasico de una particula
sobre la imagen (centroide de todo el nucleo de la PSF con ROI y siembra temporal), su reflejo en la
linea epipolar y z por triangulacion geometrica PROVISIONAL. A45 + single y P3 fijo + single quedan
como referencias; nada de esto se atribuye al modelo physics-informed. Ver
resultados/resultados_diagnostico_lobulo_yeast6_1.md.

Parametros fijados de antemano (no se eligen en ningun conjunto de evaluacion): r = 6 px (encierra el
nucleo medido en Yeast6_1: lobulos a <= 4.4 px con sigma ~1.3 px; figuras/diagnostico_lobulo_yeast6_1.py),
snr_min 5, paso maximo 5 px por cuadro, tolerancias del espejo de tracking_single. Sensibilidad: r = 4 y 10
(r = 10 reproduce el centroide del par clasico).

Partes:
    sim    conjunto INDEPENDIENTE (semilla 11, nunca usado: figuras/tracking_single_sim.py --conjuntos
           independiente; 32 secuencias de una particula, D 0.02 / 0.2 x reflejo visible / debil, sin
           espurias inyectadas: la variante trabaja sobre la imagen). Metodos: A45 + single, P3 + single
           (umbral de tracking_single_parametros.yaml), clasico r = 4 / 6 / 10 (ROI = GT del cuadro 0
           desplazado <= 2 px, la misma de single_roi) y el oraculo de A45. Metricas por cuadro evaluable:
           cobertura (salida a <= 150 nm lateral del real), precision de identidad, RMSE lateral y sesgo
           de los correctos, y z: RMSE de los correctos con z, fraccion |e_z| > 300 nm y cobertura de z.
           IC 95 % por bootstrap pareado de secuencias. -> figuras/seguimiento_clasico_single/sim_*
    yeast  la variante en Yeast6_1 (ROI = mancha mas brillante del cuadro 0, como single roi) frente a
           A45 / P3 + single y al par clasico (otra estimacion, NO GT): cuadros aceptados, distancia al
           par clasico (consistencia, no exactitud), ruido de localizacion por la ordenada del MSD
           (sin GT, con el sesgo del desenfoque de movimiento igual para todos), z triangulada con beta
           40 / 45 / 50 frente a la z de las redes. -> figuras/seguimiento_clasico_single/yeast_*

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    $PY figuras/tracking_single_sim.py datos --conjuntos independiente
    LD_PRELOAD=$LD $PY figuras/tracking_single_sim.py localizar --conjuntos independiente   # ~8 min GPU
    $PY figuras/seguimiento_clasico_single.py sim yeast
"""
import argparse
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
sys.path.insert(0, str(RAIZ / "localizacion"))
sys.path.insert(0, str(RAIZ / "tracking"))

import seguimiento_clasico as sc  # noqa: E402  (tracking/seguimiento_clasico.py)

SALIDA = AQUI / "seguimiento_clasico_single"
RADIOS = (4.0, 6.0, 10.0)
R_PRINCIPAL = 6.0
R_ID_NM = 150.0
N_BOOT, SEMILLA_BOOT = 2000, 20261123


def _metodos_clasicos():
    return {f"clasico_r{int(r)}": replace(sc.ParametrosClasico(), r_px=r) for r in RADIOS}


# ----------------------------------------------------------------------------
# simulacion (conjunto independiente, semilla 11)
# ----------------------------------------------------------------------------

def _clasico_secuencia(args):
    vid, imgs_e, man, gt, geo, px, H, W = args
    import tracking_single_sim as tss
    R = tss._gt_real(gt)
    rng = np.random.default_rng(np.random.SeedSequence(tss.SEMILLA_PERT + 1, spawn_key=(int(vid),)))
    off = rng.uniform(0, 2) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])   # = ROI de single_roi
    x0 = float(np.nan_to_num(R["x"][0], nan=W / 2) + off[0])
    y0 = float(np.nan_to_num(R["y"][0], nan=H / 2) + off[1])
    filas = []
    for nom, p in _metodos_clasicos().items():
        re = sc.seguir_real(imgs_e, x0, y0, p)
        rf = sc.seguir_reflejo(imgs_e, re, man, geo["phi"], px, p)
        z = sc.z_triangulada(re, rf, geo["beta"], geo["phi"], geo["p0"], px)
        a = re["aceptado"]
        filas.append(pd.DataFrame(dict(video_id=vid, frame=np.flatnonzero(a), x_px=re["x"][a], y_px=re["y"][a], z_nm=z[a],
                                       metodo=nom)))
    return pd.concat(filas, ignore_index=True)


def salidas_sim(procesos=14):
    from multiprocessing import get_context
    import tracking_single_sim as tss
    from data.simulacion import sim
    C = tss.cargar("independiente")
    u = float(yaml.safe_load((tss.SALIDA / "tracking_single_parametros.yaml").read_text())["umbral_posterior"])
    sal = []
    for mod in ("a45", "p3"):
        s, _, _ = tss.correr_conjunto(C, "natural", mod, procesos)
        s = s[s.metodo.isin(["single", "oraculo"])]
        s = s[(s.metodo != "single") | (s.posterior >= u)]
        sal.append(s.assign(metodo=s.metodo + "_" + mod)[["video_id", "frame", "x_px", "y_px", "z_nm", "metodo"]])
    cs = sim.cargar_config(tss.DATOS / "independiente" / "config_simulador.json")
    secs = np.load(tss.DATOS / "independiente" / "secuencias.npy", mmap_mode="r")
    trabajos = []
    for vid, g in C["gt"].groupby("video_id"):
        m = C["m"].loc[vid]
        geo = dict(beta=float(m.espejo_angulo_eje_deg), phi=float(m.espejo_orientacion_deg),
                   p0=(float(m.espejo_punto_x_px), float(m.espejo_punto_y_px)))
        trabajos.append((vid, sim.adu_a_electrones(np.asarray(secs[vid], float), cs), C["manchas"][C["manchas"].video_id == vid],
                         g, geo, C["px"], C["H"], C["W"]))
    with get_context("fork").Pool(procesos) as pool:
        sal += pool.map(_clasico_secuencia, trabajos)
    return C, pd.concat(sal, ignore_index=True)


def etiquetar(C, sal):
    import tracking_single_sim as tss
    px = C["px"]
    filas = []
    for vid, g in C["gt"].groupby("video_id"):
        R = tss._gt_real(g)
        m = C["m"].loc[vid]
        base = pd.DataFrame(dict(video_id=vid, frame=np.arange(tss.T), ev=R["ev"], gx=R["x"], gy=R["y"], gz=R["z"],
                                 D_um2_s=m.D_um2_s, reflejo=m.reflejo))
        for met, s in sal[sal.video_id == vid].groupby("metodo"):
            filas.append(base.merge(s[["frame", "x_px", "y_px", "z_nm"]], on="frame", how="left").assign(metodo=met))
    E = pd.concat(filas, ignore_index=True)
    E = E[E.ev]
    E["hay"] = E.x_px.notna()
    E["dx"], E["dy"] = (E.x_px - E.gx) * px, (E.y_px - E.gy) * px
    E["ok"] = E.hay & (np.hypot(E.dx, E.dy) <= R_ID_NM)
    E["dz"] = np.where(E.ok, E.z_nm - E.gz, np.nan)
    return E


def metricas(E):
    n, sal, ok = len(E), int(E.hay.sum()), E.ok
    c = E[ok]
    zc = c[np.isfinite(c.dz)]
    return dict(cuadros=n, cobertura=ok.sum() / n, precision_id=ok.sum() / sal if sal else np.nan,
                rmse_lat_nm=float(np.sqrt((c.dx ** 2 + c.dy ** 2).mean())), sesgo_x_nm=float(c.dx.mean()), sesgo_y_nm=float(c.dy.mean()),
                cobertura_z=len(zc) / n, rmse_z_nm=float(np.sqrt((zc.dz ** 2).mean())) if len(zc) else np.nan,
                mediana_abs_ez_nm=float(zc.dz.abs().median()) if len(zc) else np.nan,
                frac_ez_300=float((zc.dz.abs() > 300).mean()) if len(zc) else np.nan)


def bootstrap(E, a, b, metrica, rng):
    vids = np.unique(E.video_id)
    Ea, Eb = {v: g for v, g in E[E.metodo == a].groupby("video_id")}, {v: g for v, g in E[E.metodo == b].groupby("video_id")}
    obs = metricas(pd.concat(Eb.values()))[metrica] - metricas(pd.concat(Ea.values()))[metrica]
    bs = []
    for _ in range(N_BOOT):
        i = rng.choice(vids, len(vids))
        bs.append(metricas(pd.concat([Eb[v] for v in i]))[metrica] - metricas(pd.concat([Ea[v] for v in i]))[metrica])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return obs, lo, hi


def parte_sim():
    SALIDA.mkdir(parents=True, exist_ok=True)
    C, sal = salidas_sim()
    E = etiquetar(C, sal)
    filas = [dict(estrato="todos", metodo=m, **metricas(g)) for m, g in E.groupby("metodo")]
    for col in ("reflejo", "D_um2_s"):
        for v, gg in E.groupby(col):
            filas += [dict(estrato=f"{col} {v}", metodo=m, **metricas(g)) for m, g in gg.groupby("metodo")]
    T = pd.DataFrame(filas)
    T.to_csv(SALIDA / "sim_metricas.csv", index=False)
    print(T[T.estrato == "todos"].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(T[T.estrato != "todos"][["estrato", "metodo", "cobertura", "rmse_lat_nm", "cobertura_z", "rmse_z_nm", "frac_ez_300"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    rng = np.random.default_rng(SEMILLA_BOOT)
    comp = []
    for a in ("single_a45", "single_p3"):
        for met in ("cobertura", "rmse_lat_nm", "rmse_z_nm", "frac_ez_300"):
            comp.append(dict(a=a, b=f"clasico_r{int(R_PRINCIPAL)}", metrica=met,
                             **dict(zip(("dif", "ic_lo", "ic_hi"), bootstrap(E, a, f"clasico_r{int(R_PRINCIPAL)}", met, rng)))))
    CP = pd.DataFrame(comp)
    CP.to_csv(SALIDA / "sim_comparaciones.csv", index=False)
    print(CP.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    sal.to_csv(RAIZ / "localizacion" / "datos" / "tracking_single" / "independiente" / "salidas_seguimiento_clasico.csv", index=False)


# ----------------------------------------------------------------------------
# Yeast6_1 (sin GT; descriptivo)
# ----------------------------------------------------------------------------

def ruido_msd(x, y, px, lags=(1, 2, 3, 4)):
    """sigma de localizacion [nm] por eje de la ordenada de MSD_2D(lag) = 4 sigma^2 + 4 D lag dt (lags 1-4;
    ignora el desenfoque de movimiento, igual para todos los estimadores) y la pendiente en nm^2/cuadro."""
    r = np.c_[x, y] * px
    msd = []
    for L in lags:
        d = r[L:] - r[:-L]
        d = d[np.isfinite(d).all(1)]
        msd.append((d ** 2).sum(1).mean())
    b, a = np.polyfit(lags, msd, 1)
    return float(np.sqrt(max(a, 0) / 4)), float(b)


def parte_yeast():
    import tracking_p3_yeast6_1 as tpy
    import tracking_single_yeast6_1 as tsy
    from data.simulacion import sim
    import tifffile
    SALIDA.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((tpy.DATOS / "config.json").read_text())["config"]
    px = float(yaml.safe_load((tpy.DATOS / "salida" / "tracking.yaml").read_text())["pixel_nm"])
    phi, p0 = float(cfg["orientacion_espejo_deg"]), tuple(cfg["espejo_punto_px"])
    e = sim.adu_a_electrones(tifffile.imread(tpy.DATOS / "yeast6_1_ventana.tif").astype(float), sim.cargar_config(tpy.DATOS / "config.json"))
    T = len(e)
    man = pd.read_csv(tsy.DATOS / "manchas.csv")
    x0, y0 = tsy.roi_automatica()
    ref = tpy.referencia()
    trays = {}
    for nom, p in _metodos_clasicos().items():
        re = sc.seguir_real(e, x0, y0, p)
        rf = sc.seguir_reflejo(e, re, man, phi, px, p)
        zs = {b: sc.z_triangulada(re, rf, b, phi, p0, px) for b in (40.0, 45.0, 50.0)}
        x = np.where(re["aceptado"], re["x"], np.nan)
        y = np.where(re["aceptado"], re["y"], np.nan)
        trays[nom] = dict(x=x, y=y, z=zs[45.0], z40=zs[40.0], z50=zs[50.0], refl=rf["aceptado"], xr=rf["x"], yr=rf["y"])
    for m in ("a45", "p3"):
        cu = pd.read_csv(tsy.DATOS / "auto" / f"cuadros_single_{m}.csv")
        a = cu.estado.to_numpy() == "aceptado"
        trays[f"single_{m}"] = dict(x=np.where(a, cu.x_px, np.nan), y=np.where(a, cu.y_px, np.nan), z=np.where(a, cu.z_nm, np.nan))
    trays["par_clasico"] = dict(x=ref.x_real.to_numpy(), y=ref.y_real.to_numpy(), z=ref.z_clasico_nm.to_numpy())
    filas = []
    for nom, tr in trays.items():
        ok = np.isfinite(tr["x"])
        d = np.hypot(tr["x"] - ref.x_real.to_numpy(), tr["y"] - ref.y_real.to_numpy())
        s, pend = ruido_msd(tr["x"], tr["y"], px)
        z = tr["z"]
        zc = ref.z_clasico_nm.to_numpy()
        okz = np.isfinite(z)
        dz = np.diff(z)
        f = dict(metodo=nom, cuadros_aceptados=int(ok.sum()), dist_par_clasico_mediana_px=float(np.nanmedian(d)),
                 dist_par_clasico_p90_px=float(np.nanpercentile(d, 90)), dist_par_clasico_68_99_px=float(np.nanmedian(d[68:])),
                 sigma_loc_msd_nm=s, pendiente_msd_nm2=pend, D_lateral_um2_s=pend / 4 / tpy.DT / 1e6,
                 cuadros_con_z=int(okz.sum()), z_media_nm=float(np.nanmean(z)), z_sd_nm=float(np.nanstd(z)),
                 rms_dz_nm=float(np.sqrt(np.nanmean(dz ** 2))),
                 corr_z_par_clasico=float(pd.Series(z).corr(pd.Series(zc))) if okz.sum() > 2 else np.nan,
                 z_menos_par_clasico_nm=float(np.nanmean(z - zc)))
        if "refl" in tr:
            dr = np.hypot(tr["xr"] - ref.x_refl.to_numpy(), tr["yr"] - ref.y_refl.to_numpy())
            f.update(cuadros_con_reflejo=int(tr["refl"].sum()), dist_reflejo_par_clasico_mediana_px=float(np.nanmedian(dr)),
                     z40_media_nm=float(np.nanmean(tr["z40"])), z50_media_nm=float(np.nanmean(tr["z50"])))
        filas.append(f)
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "yeast_descriptivo.csv", index=False)
    print(R.T.to_string(header=False, float_format=lambda v: f"{v:.3g}"))
    pd.DataFrame({f"{k}_{c}": v[c] for k, v in trays.items() for c in ("x", "y", "z")}).assign(frame=np.arange(T)).to_csv(
        SALIDA / "yeast_trayectorias.csv", index=False)
    figura_yeast(e, trays, ref, px)


def figura_yeast(e, trays, ref, px):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    det = pd.read_csv(RAIZ / "localizacion" / "datos" / "yeast6_1_p3" / "salida" / "detecciones_a45.csv")
    cuadros = list(range(60, 81, 4))
    clas = trays[f"clasico_r{int(R_PRINCIPAL)}"]
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(4, len(cuadros), height_ratios=[1.05, 1, 1, 1])
    for k, t in enumerate(cuadros):
        ax = fig.add_subplot(gs[0, k])
        cx, cy = ref.x_real[t], ref.y_real[t]
        r = 7
        ii, jj = int(round(cy)), int(round(cx))
        ax.imshow(e[t, ii - r:ii + r + 1, jj - r:jj + r + 1], cmap="magma", extent=(jj - r - 0.5, jj + r + 0.5, ii + r + 0.5, ii - r - 0.5))
        d = det[(det.frame == t) & (np.hypot(det.x_px - cx, det.y_px - cy) <= r)]
        ax.plot(d.x_px, d.y_px, "o", mfc="none", color="#4ea1ff", ms=7)
        ax.plot(trays["single_a45"]["x"][t], trays["single_a45"]["y"][t], "s", mfc="none", color="red", ms=11, mew=1.5)
        ax.plot(cx, cy, "x", color="w", ms=9, mew=2)
        ax.plot(clas["x"][t], clas["y"][t], "+", color="#00ff7f", ms=13, mew=2)
        ax.set_title(f"t = {t}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.axes[0].set_ylabel("real", fontsize=9)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", color="#4ea1ff", label="detecciones A45"),
                        Line2D([], [], marker="s", ls="", mfc="none", color="red", label="A45 + single"),
                        Line2D([], [], marker="+", ls="", color="#00ff7f", label=f"variante clásica (centroide r = {R_PRINCIPAL:g} px)"),
                        Line2D([], [], marker="x", ls="", color="w", mec="k", label="par clásico (centroide r = 10 px; no es GT)")],
               loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.995))
    t = np.arange(len(e)) * 0.1
    col = {"single_a45": "#1f77b4", "single_p3": "#2ca02c", f"clasico_r{int(R_PRINCIPAL)}": "#ff7f0e"}
    et = {"single_a45": "A45 + single", "single_p3": "P3 fijo + single", f"clasico_r{int(R_PRINCIPAL)}": f"variante clásica r = {R_PRINCIPAL:g}"}
    for i, (c, lab, esc) in enumerate((("x", "x [µm]", px / 1000), ("y", "y [µm]", px / 1000), ("z", "z [µm]", 1 / 1000))):
        ax = fig.add_subplot(gs[i + 1, :])
        ax.plot(t, trays["par_clasico"][c] * esc, "-k", lw=1, label="par clásico (z: triangulada β = 45°, línea supuesta; no es GT)")
        for k, cl in col.items():
            ax.plot(t, trays[k][c] * esc, "o" if "single" in k else "-", ms=3, mfc="none", color=cl, lw=1.2,
                    label=et[k] + (" (z triangulada PROVISIONAL)" if (c == "z" and "clasico" in k) else ""))
        ax.axvspan(6.0, 8.0, color="0.92", zorder=0)
        ax.set_ylabel(lab)
        if i == 2:
            ax.set_xlabel("t [s]")
            ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(SALIDA / "yeast_fig_variante_clasica.png", dpi=200)
    plt.close(fig)
    print(f"-> {SALIDA / 'yeast_fig_variante_clasica.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("sim", "yeast"))
    a = p.parse_args()
    for parte in a.partes:
        {"sim": parte_sim, "yeast": parte_yeast}[parte]()


if __name__ == "__main__":
    main()
