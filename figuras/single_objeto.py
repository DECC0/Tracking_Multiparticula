"""
Evaluacion del modo single-object (localizacion/tracking_objeto.py) frente al modo single (emisor puntual)
y al centroide clasico existente (tracking/seguimiento_clasico.py, r = 6). Ver resultados/resultados_single_objeto.md.

Escalas fijadas antes de evaluar (no se ajustan con simulaciones ni con ninguna "posicion verdadera" de
Yeast6_1): r_grupo = 5 px (minimo entre las dos poblaciones de distancias de las detecciones de A45 al centro
de luz en Yeast6_1), r_luz = 6 px (el de la variante clasica). Asociacion: parametros del modo single
(tracking_single_parametros.yaml; sigma de tracking_p3).

Partes:
    escala    histograma de distancias de las detecciones de A45 al centro de luz (r = 6) en Yeast6_1 ->
              justificacion de r_grupo
    yeast     single (A45 / P3), centroide clasico r = 6 (ROI de la mancha mas brillante del cuadro 0) y
              single-object (A45 / P3) en Yeast6_1: cuadros con posicion, saltos entre cuadros, distancia
              entre metodos, tamano de los grupos, z como diagnostico separado (z de la deteccion elegida,
              rango de z del grupo, z triangulada PROVISIONAL). Sin GT: consistencia, no exactitud.
    puntual   simulacion independiente de emisores puntuales (semilla 11, figuras/tracking_single_sim.py
              --conjuntos independiente): single, single-object y centroide r = 6 frente al GT
    grupos    grupos CONOCIDOS de 2-3 emisores puntuales proximos (separaciones 3.5-5 px, como las manchas de
              Yeast6_1), con la MISMA PSF y render que generar_video (config de datos de A45, PSFRecortada con
              recorte, reflejos, camara y geometria de la ventana de Yeast6_1); el grupo difunde (D = 0.08) y
              cada emisor tiene su z. GT del centro de luz = media de las posiciones ponderada por fotones.
              A45 y P3 fijo detectan; single, single-object y centroide r = 6 siguen.

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    LD_PRELOAD=$LD $PY figuras/single_objeto.py escala yeast puntual grupos   # ~10 min GPU -> figuras/single_objeto/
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
sys.path.append(str(RAIZ / "tracking"))

import tracking_p3_yeast6_1 as tpy  # noqa: E402
import tracking_objeto as to  # noqa: E402
import tracking_single as ts  # noqa: E402

SALIDA = AQUI / "single_objeto"
DATOS = RAIZ / "localizacion" / "datos" / "single_objeto"
DY_OBJ = RAIZ / "localizacion" / "datos" / "yeast6_1_objeto" / "auto"
DY_SINGLE = RAIZ / "localizacion" / "datos" / "yeast6_1_single" / "auto"
CLASICO_YEAST = AQUI / "seguimiento_clasico_single" / "yeast_trayectorias.csv"
PARAMS_SINGLE = AQUI / "tracking_single" / "tracking_single_parametros.yaml"
PARAMS_P3 = AQUI / "tracking_p3" / "tracking_p3_parametros.yaml"
R_ID_NM = 150.0
SALTO_PX = 2.5                 # "salto": paso entre cuadros consecutivos > 2.5 px (~2 veces el paso rms de D = 0.08 a 10 Hz)


def params_single(D, dt):
    from tracking_3d import paso_desde_D
    q = yaml.safe_load(PARAMS_P3.read_text())
    u = float(yaml.safe_load(PARAMS_SINGLE.read_text())["umbral_posterior"])
    return ts.ParametrosSingle(sigma_loc_nm=tuple(q["sigma_loc_nm"]), paso_nm=paso_desde_D(D, dt), umbral_posterior=u)


# ----------------------------------------------------------------------------
# escala
# ----------------------------------------------------------------------------

def parte_escala():
    det = pd.read_csv(tpy.DATOS / "salida" / "detecciones_a45.csv")
    cl = pd.read_csv(CLASICO_YEAST)
    cx, cy = cl.clasico_r6_x.to_numpy(), cl.clasico_r6_y.to_numpy()
    r = np.hypot(det.x_px - cx[det.frame], det.y_px - cy[det.frame]).to_numpy()
    r = r[np.isfinite(r)]
    h, b = np.histogram(r[r < 20], bins=np.arange(0, 21, 1))
    tab = pd.DataFrame(dict(r_lo_px=b[:-1], r_hi_px=b[1:], detecciones=h))
    tab.to_csv(SALIDA / "escala_distancias_yeast.csv", index=False)
    print(tab.T.to_string(header=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(b[:-1] + 0.5, h, width=0.9, color="#1f77b4")
    ax.axvline(5, color="r", ls="--", label="r_grupo = 5 px (mínimo entre poblaciones)")
    ax.axvline(6, color="k", ls=":", label="r_luz = 6 px (variante clásica)")
    ax.set_xlabel("distancia de cada detección de A45 al centro de luz (r = 6) [px]"); ax.set_ylabel("detecciones (100 cuadros)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_escala.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Yeast6_1
# ----------------------------------------------------------------------------

def _pasos(x, y):
    d = np.hypot(np.diff(x), np.diff(y))
    return d[np.isfinite(d)]


def parte_yeast():
    import tifffile
    from data.simulacion import sim
    ref = tpy.referencia()
    cl = pd.read_csv(CLASICO_YEAST)
    filas, tr = [], {}
    for m in ("a45", "p3"):
        s = pd.read_csv(DY_SINGLE / f"cuadros_single_{m}.csv")
        o = pd.read_csv(DY_OBJ / f"cuadros_objeto_{m}.csv")
        a = s.estado == "aceptado"
        tr[f"single_{m}"] = (np.where(a, s.x_px, np.nan), np.where(a, s.y_px, np.nan))
        b = o.estado == "aceptado"
        tr[f"objeto_{m}"] = (np.where(b, o.x_px, np.nan), np.where(b, o.y_px, np.nan))
        tr[f"objeto_{m}_obj"] = o
    tr["clasico_r6"] = (cl.clasico_r6_x.to_numpy(), cl.clasico_r6_y.to_numpy())
    tr["par_clasico_r10"] = (ref.x_real.to_numpy(), ref.y_real.to_numpy())
    for nom in ("single_a45", "single_p3", "clasico_r6", "objeto_a45", "objeto_p3"):
        x, y = tr[nom]
        for tramo, (lo, hi) in {"0-99": (0, 99), "60-80": (60, 80)}.items():
            sl = slice(lo, hi + 1)
            p = _pasos(x[sl], y[sl])
            d6 = np.hypot(x[sl] - tr["clasico_r6"][0][sl], y[sl] - tr["clasico_r6"][1][sl])
            d10 = np.hypot(x[sl] - ref.x_real.to_numpy()[sl], y[sl] - ref.y_real.to_numpy()[sl])
            filas.append(dict(metodo=nom, cuadros=tramo, con_posicion=int(np.isfinite(x[sl]).sum()), paso_rms_px=float(np.sqrt((p ** 2).mean())),
                              paso_max_px=float(p.max()), saltos=int((p > SALTO_PX).sum()),
                              dist_a_centroide_r6_mediana_px=float(np.nanmedian(d6)), dist_a_par_clasico_r10_mediana_px=float(np.nanmedian(d10))))
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "yeast_comparacion.csv", index=False)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # grupos y z (diagnostico separado)
    zf = []
    for m in ("a45", "p3"):
        o = tr[f"objeto_{m}_obj"]
        a = o[o.estado == "aceptado"]
        for tramo, (lo, hi) in {"0-99": (0, 99), "60-80": (60, 80)}.items():
            q = a[(a.frame >= lo) & (a.frame <= hi)]
            zf.append(dict(modelo=m, cuadros=tramo, estados=o[(o.frame >= lo) & (o.frame <= hi)].estado.value_counts().to_dict(),
                           n_grupo=q.n_grupo.value_counts().sort_index().to_dict(), rango_z_grupo_mediana_nm=float((q.z_grupo_max_nm - q.z_grupo_min_nm).median()),
                           rango_z_grupo_p90_nm=float((q.z_grupo_max_nm - q.z_grupo_min_nm).quantile(0.9)),
                           rms_dz_ancla_nm=float(np.sqrt(np.nanmean(np.diff(q.z_ancla_nm.to_numpy()) ** 2))),
                           rms_dz_triangulada_nm=float(np.sqrt(np.nanmean(np.diff(q.z_triangulada_provisional_nm.to_numpy()) ** 2))),
                           corr_z_ancla_triangulada=float(q.z_ancla_nm.corr(q.z_triangulada_provisional_nm))))
    Z = pd.DataFrame(zf)
    Z.to_csv(SALIDA / "yeast_grupos_z.csv", index=False)
    print(Z.to_string(index=False))
    cs = sim.cargar_config(tpy.DATOS / "config.json")
    e = sim.adu_a_electrones(tifffile.imread(tpy.DATOS / "yeast6_1_ventana.tif").astype(float), cs)
    figura_yeast(e, tr, ref)
    return tr


def figura_yeast(e, tr, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    det = pd.read_csv(DY_OBJ / "detecciones_a45.csv")
    o = tr["objeto_a45_obj"]
    cuadros = [62, 66, 68, 70, 74, 78]
    fig = plt.figure(figsize=(16, 12.5))
    gs = fig.add_gridspec(4, len(cuadros), height_ratios=[1.1, 1, 1, 0.9])
    for k, t in enumerate(cuadros):
        ax = fig.add_subplot(gs[0, k])
        f = o[o.frame == t].iloc[0]
        cx, cy = (f.x_px, f.y_px) if np.isfinite(f.x_px) else (ref.x_real[t], ref.y_real[t])
        r = 9
        ii, jj = int(round(cy)), int(round(cx))
        ax.imshow(e[t, ii - r:ii + r + 1, jj - r:jj + r + 1], cmap="magma", extent=(jj - r - 0.5, jj + r + 0.5, ii + r + 0.5, ii - r - 0.5))
        d = det[(det.frame == t) & (np.hypot(det.x_px - cx, det.y_px - cy) <= r)]
        ax.plot(d.x_px[~d.grupo_objeto], d.y_px[~d.grupo_objeto], "x", color="#aaaaaa", ms=7, mew=1.2)
        ax.plot(d.x_px[d.grupo_objeto], d.y_px[d.grupo_objeto], "o", mfc="none", color="#4ea1ff", ms=8, mew=1.4)
        if np.isfinite(f.x_px):
            ax.add_patch(plt.Circle((f.x_px, f.y_px), 6.0, fill=False, color="w", ls="--", lw=1))
            ax.plot(f.x_px, f.y_px, "+", color="#00ff7f", ms=16, mew=2.5)
        sx, sy = tr["single_a45"][0][t], tr["single_a45"][1][t]
        ax.plot(sx, sy, "s", mfc="none", color="red", ms=12, mew=1.5)
        ax.plot(tr["clasico_r6"][0][t], tr["clasico_r6"][1][t], "x", color="yellow", ms=9, mew=2)
        ax.set_title(f"t = {t}: {f.estado}" + (f", {int(f.n_grupo)} det. en el grupo" if np.isfinite(f.n_grupo) else ""), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", color="#4ea1ff", label="detecciones de A45 agrupadas en el objeto"),
                        Line2D([], [], marker="x", ls="", color="#aaaaaa", label="otras detecciones de A45"),
                        Line2D([], [], ls="--", color="k", label="región del objeto (r_luz = 6 px)"),
                        Line2D([], [], marker="+", ls="", color="#00ff7f", mec="k", label="single-object: centro de luz"),
                        Line2D([], [], marker="s", ls="", mfc="none", color="red", label="single (emisor puntual)"),
                        Line2D([], [], marker="x", ls="", color="y", mec="k", label="centroide clásico r = 6")],
               loc="upper center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, 0.995))
    t = np.arange(len(e)) * 0.1
    col = {"single_a45": ("red", "o", "single (A45)"), "clasico_r6": ("#d4a000", "-", "centroide clásico r = 6"),
           "objeto_a45": ("#2ca02c", "-", "single-object (A45): centro de luz"), "par_clasico_r10": ("k", ":", "par clásico (r = 10; no es GT)")}
    for i, (c, et) in enumerate(((0, "x [µm]"), (1, "y [µm]"))):
        ax = fig.add_subplot(gs[i + 1, :])
        for nom, (cc, st, lab) in col.items():
            v = tr[nom][c] * 98.48 / 1000
            ax.plot(t, v, st if st != "o" else "o", color=cc, ms=3, mfc="none", lw=1.3 if st == "-" else 1, label=lab)
        ax.axvspan(6.0, 8.0, color="0.93", zorder=0)
        ax.set_ylabel(et)
        if i == 0:
            ax.legend(fontsize=7, ncol=4)
    ax = fig.add_subplot(gs[3, :])
    q = o[o.estado == "aceptado"]
    ax.vlines(q.frame * 0.1, q.z_grupo_min_nm / 1000, q.z_grupo_max_nm / 1000, color="#1f77b4", lw=2, alpha=0.5,
              label="rango de z de las detecciones del grupo (A45)")
    ax.plot(q.frame * 0.1, q.z_ancla_nm / 1000, "o", ms=3, color="#1f77b4", mfc="none", label="z de la detección elegida (A45)")
    ax.plot(q.frame * 0.1, q.z_triangulada_provisional_nm / 1000, "-", color="#ff7f0e", lw=1.2,
            label="z triangulada PROVISIONAL (β = 45°, línea supuesta; relativa, no es GT)")
    ax.set_ylabel("z [µm] (diagnóstico)"); ax.set_xlabel("t [s]")
    ax.set_title("z: NO se promedia; la de la red es inconsistente dentro del grupo y entre cuadros", fontsize=9)
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(SALIDA / "fig_yeast_single_objeto.png", dpi=200)
    plt.close(fig)
    print(f"-> {SALIDA / 'fig_yeast_single_objeto.png'}")


# ----------------------------------------------------------------------------
# simulaciones
# ----------------------------------------------------------------------------

def _evaluar(gtx, gty, ev, x, y, px):
    """Por cuadro evaluable: cobertura (<= 150 nm), RMSE lateral de los correctos."""
    ok = ev & np.isfinite(x)
    d = np.hypot(x - gtx, y - gty) * px
    c = ok & (d <= R_ID_NM)
    return dict(cuadros=int(ev.sum()), con_posicion=int(ok.sum()), correctos=int(c.sum()), se=float((d[c] ** 2).sum()),
                d_mediana_nm=float(np.median(d[ok])) if ok.any() else np.nan)


def _agregar(F):
    s = F.groupby("metodo")[["cuadros", "con_posicion", "correctos", "se"]].sum()
    s["cobertura"] = s.correctos / s.cuadros
    s["precision"] = s.correctos / s.con_posicion
    s["rmse_lat_nm"] = np.sqrt(s.se / s.correctos)
    s["d_mediana_nm"] = F.groupby("metodo").d_mediana_nm.median()
    return s.drop(columns="se")


def parte_puntual():
    import tracking_single_sim as tss
    from data.simulacion import sim
    C = tss.cargar("independiente")
    cs = sim.cargar_config(tss.DATOS / "independiente" / "config_simulador.json")
    secs = np.load(tss.DATOS / "independiente" / "secuencias.npy", mmap_mode="r")
    cl = pd.read_csv(RAIZ / "localizacion" / "datos" / "tracking_single" / "independiente" / "salidas_seguimiento_clasico.csv")
    filas = []
    for vid, g in C["gt"].groupby("video_id"):
        R = tss._gt_real(g)
        m = C["m"].loc[vid]
        e = sim.adu_a_electrones(np.asarray(secs[vid], float), cs)
        geo = dict(beta=float(m.espejo_angulo_eje_deg), phi=float(m.espejo_orientacion_deg),
                   p0=(float(m.espejo_punto_x_px), float(m.espejo_punto_y_px)))
        ps = params_single(float(m.D_um2_s), C["dt"])
        man = C["manchas"][C["manchas"].video_id == vid].assign(secuencia="s")
        for mod in ("a45", "p3"):
            d = C["det"][("natural", mod)]
            d = d[d.video_id == vid].assign(secuencia="s")
            _, cu, _ = ts.rastrear_single_tabla(d, ps, C["px"], {"s": tss.T}, {"s": (C["H"], C["W"])}, man, {"s": geo["phi"]})
            a = (cu.estado == "aceptado").to_numpy()
            filas.append(dict(metodo=f"single_{mod}", **_evaluar(R["x"], R["y"], R["ev"], np.where(a, cu.x_px, np.nan), np.where(a, cu.y_px, np.nan), C["px"])))
            _, ob, _ = to.rastrear_objeto_tabla(d, ps, to.ParametrosObjeto(), C["px"], {"s": tss.T}, {"s": (C["H"], C["W"])}, {"s": e}, man, {"s": geo})
            filas.append(dict(metodo=f"objeto_{mod}", **_evaluar(R["x"], R["y"], R["ev"], ob.x_px.to_numpy(), ob.y_px.to_numpy(), C["px"]),
                              estados=ob.estado.value_counts().to_dict()))
        c6 = cl[(cl.video_id == vid) & (cl.metodo == "clasico_r6")].set_index("frame").reindex(range(tss.T))
        filas.append(dict(metodo="clasico_r6", **_evaluar(R["x"], R["y"], R["ev"], c6.x_px.to_numpy(), c6.y_px.to_numpy(), C["px"])))
    F = pd.DataFrame(filas)
    F.to_csv(SALIDA / "puntual_por_secuencia.csv", index=False)
    A = _agregar(F)
    A.to_csv(SALIDA / "puntual_metricas.csv")
    print(A.round(3).to_string())
    est = pd.Series(dtype=float)
    for d in F.estados.dropna():
        est = est.add(pd.Series(d), fill_value=0)
    print("estados de single-object (A45 + P3):", est.to_dict())


def generar_grupos(n_sec=12, T=40, seed=20261125):
    """Secuencias con un grupo conocido de 2-3 emisores puntuales proximos, render de generar_video."""
    from data.simulacion import sim
    import psf_esferica_yeast6_1 as pe
    _, cs_a45, _ = pe.cfg_base()
    cam = sim.cargar_config(tpy.DATOS / "config.json")
    c = replace(cs_a45, gain=cam.gain, offset=cam.offset, read_noise=cam.read_noise, angulo_espejo_eje_deg=45.0, ratio_reflejo=0.7)
    psf = sim.PSFRecortada(c, 208)
    esp = sim.Espejo(c)
    rng = np.random.default_rng(seed)
    paso_px = np.sqrt(2 * 0.08 * 0.1) * 1000 / c.pixel_nm
    vids, gts = [], []
    for v in range(n_sec):
        n = 2 + v % 2
        sep = rng.uniform(3.5, 5.0)
        ang = rng.uniform(0, 2 * np.pi, n) if n == 3 else np.array([rng.uniform(0, np.pi)])
        off = np.zeros((n, 2))
        if n == 2:
            off[1] = sep * np.array([np.cos(ang[0]), np.sin(ang[0])])
        else:
            for k in range(1, 3):
                off[k] = sep * np.array([np.cos(ang[k]), np.sin(ang[k])])
        N = rng.uniform(5000, 15000, n)
        zc = [-1000.0, 0.0, 1000.0][v % 3]
        zs = zc + rng.normal(0, 150, n)
        c0 = np.array([28.0, 42.0]) + np.cumsum(rng.normal(0, paso_px, (T, 2)), 0)
        b = rng.uniform(5, 12)
        frames = []
        for t in range(T):
            img = np.full((c.H, c.W), b)
            pos = c0[t] + off - (N[:, None] * off).sum(0) / N.sum()          # centro de luz del grupo en c0[t]
            for k in range(n):
                psf.colocar(img, pos[k, 0], pos[k, 1], zs[k], N[k])
                xr, yr, zr = esp.reflejar(np.array([[pos[k, 0], pos[k, 1], zs[k]]]))[0]
                psf.colocar(img, xr, yr, zr, c.ratio_reflejo * N[k])
                gts.append(dict(video_id=v, frame=t, emisor=k, x_px=pos[k, 0], y_px=pos[k, 1], z_nm=zs[k], fotones=N[k],
                                cx=c0[t, 0], cy=c0[t, 1], n=n, sep_px=sep))
            frames.append(sim.aplicar_camara(img, c, rng))
        vids.append(np.stack(frames))
    return np.stack(vids), pd.DataFrame(gts), c, cam


def parte_grupos():
    import infer_p3 as ip3
    from utils import elegir_dispositivo
    from data.simulacion import sim
    DATOS.mkdir(parents=True, exist_ok=True)
    vids, gt, c, cam = generar_grupos()
    np.save(DATOS / "grupos_secuencias.npy", vids)
    gt.to_csv(DATOS / "grupos_gt.csv", index=False)
    g = json.loads((tpy.DATOS / "config.json").read_text())["config"]
    phi, p0 = float(g["orientacion_espejo_deg"]), tuple(g["espejo_punto_px"])
    geo = pd.DataFrame([[45.0, phi, p0[0], p0[1]]] * vids.shape[1], columns=["espejo_angulo_eje_deg", "espejo_orientacion_deg",
                                                                            "espejo_punto_x_px", "espejo_punto_y_px"])
    dev = elegir_dispositivo("auto")
    S = ip3.cargar_sistema(0, "fijo", dev)
    T = vids.shape[1]
    filas, saltos = [], []
    for v in range(len(vids)):
        e = sim.adu_a_electrones(vids[v].astype(float), cam)
        man = ip3.manchas_clasicas(vids[v], cam, 4).rename(columns={"video_id": "frame"}).assign(secuencia="s")
        gv = gt[gt.video_id == v]
        cen = gv.groupby("frame")[["cx", "cy"]].first().reindex(range(T))
        em = {k: q.set_index("frame").reindex(range(T)) for k, q in gv.groupby("emisor")}
        ev = np.ones(T, bool)
        ps = params_single(0.08, 0.1)
        gdict = dict(beta=45.0, phi=phi, p0=p0)
        for mod, modo in (("a45", "a45"), ("p3", "fijo")):
            d = ip3.inferir(dict(S, modo=modo), vids[v], geo, cam).rename(columns={"t": "frame"})
            d = d.assign(secuencia="s", det_id=np.arange(len(d)))
            _, cu, _ = ts.rastrear_single_tabla(d, ps, c.pixel_nm, {"s": T}, {"s": (c.H, c.W)}, man, {"s": phi})
            a = (cu.estado == "aceptado").to_numpy()
            sx, sy = np.where(a, cu.x_px, np.nan), np.where(a, cu.y_px, np.nan)
            filas.append(dict(video_id=v, metodo=f"single_{mod}", **_evaluar(cen.cx.to_numpy(), cen.cy.to_numpy(), ev, sx, sy, c.pixel_nm)))
            # identidad del emisor que sigue single: el mas cercano en cada cuadro; cambios entre cuadros = saltos entre emisores
            dist = np.stack([np.hypot(sx - em[k].x_px.to_numpy(), sy - em[k].y_px.to_numpy()) for k in em])
            idx = np.where(np.isfinite(dist).all(0), np.nanargmin(np.nan_to_num(dist, nan=1e9), 0), -1)
            v_ok = idx[idx >= 0]
            saltos.append(dict(video_id=v, metodo=f"single_{mod}", cambios_de_emisor=int((np.diff(v_ok) != 0).sum()), cuadros=len(v_ok)))
            _, ob, _ = to.rastrear_objeto_tabla(d, ps, to.ParametrosObjeto(), c.pixel_nm, {"s": T}, {"s": (c.H, c.W)}, {"s": e}, man, {"s": gdict})
            filas.append(dict(video_id=v, metodo=f"objeto_{mod}", **_evaluar(cen.cx.to_numpy(), cen.cy.to_numpy(), ev, ob.x_px.to_numpy(),
                                                                               ob.y_px.to_numpy(), c.pixel_nm),
                              n_emisores=int(gv.n.iloc[0]), n_grupo_mediana=float(ob.n_grupo.median()),
                              estados=ob.estado.value_counts().to_dict()))
            p = _pasos(ob.x_px.to_numpy(), ob.y_px.to_numpy())
            saltos.append(dict(video_id=v, metodo=f"objeto_{mod}", saltos_mayores_2_5px=int((p > SALTO_PX).sum()), cuadros=len(p) + 1))
        # centroide clasico r = 6 (ROI = centro GT del cuadro 0 desplazado 1.5 px, como la ROI simulada de single_roi)
        import seguimiento_clasico as scl
        r6 = scl.seguir_real(e, cen.cx[0] + 1.0, cen.cy[0] - 1.0, scl.ParametrosClasico(r_px=6.0))
        filas.append(dict(video_id=v, metodo="clasico_r6", **_evaluar(cen.cx.to_numpy(), cen.cy.to_numpy(), ev,
                                                                     np.where(r6["aceptado"], r6["x"], np.nan), np.where(r6["aceptado"], r6["y"], np.nan), c.pixel_nm)))
        print(f"grupo {v}: {int(gv.n.iloc[0])} emisores a {gv.sep_px.iloc[0]:.1f} px", flush=True)
    F = pd.DataFrame(filas)
    F.to_csv(SALIDA / "grupos_por_secuencia.csv", index=False)
    A = _agregar(F)
    A.to_csv(SALIDA / "grupos_metricas.csv")
    print(A.round(3).to_string())
    Sx = pd.DataFrame(saltos)
    Sx.to_csv(SALIDA / "grupos_saltos.csv", index=False)
    print(Sx.groupby("metodo").sum(numeric_only=True).drop(columns="video_id").to_string())
    print("detecciones agrupadas por objeto (mediana) frente a emisores verdaderos:",
          F[F.metodo.str.startswith("objeto")].groupby(["metodo", "n_emisores"]).n_grupo_mediana.median().to_dict())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("escala", "yeast", "puntual", "grupos"))
    a = p.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    for parte in a.partes:
        {"escala": parte_escala, "yeast": parte_yeast, "puntual": parte_puntual, "grupos": parte_grupos}[parte]()


if __name__ == "__main__":
    main()
