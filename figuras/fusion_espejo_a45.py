"""
Control de la Etapa 0 sobre A45: la fusion geometrica D de figuras/fusion_espejo.py
(sin cambiar su algoritmo) aplicada a las CNN entrenadas con beta = 45 grados fijo
(A45 s0, s1) y a la red A de referencia, sobre el test de semilla 4 (beta = 45 fijo).
Ver resultados/resultados_fusion_espejo_a45.md.

Este script no reimplementa nada: importa fusion_espejo como modulo, apunta sus
constantes (tests, evaluaciones de cada red, carpeta de manchas y de salida) a cada
red y llama a sus funciones. Las figuras de la Etapa 0 no se repiten por red
(fusion_espejo.figuras se reemplaza por una funcion vacia); las tablas CSV si.

Datos (todos existentes, de solo lectura):
    tests       localizacion/datos/test_celula45fijo_b45_cerca (2000 imagenes, semilla 4,
                beta = 45) y test_celula45fijo_sinrefl_b45_cerca (mismas escenas, sin luz
                de reflejo: control)
    redes       predicciones.csv de las evaluaciones locales del experimento A45
                (<corrida>/evaluacion_local_<test>/, umbral 0.4); no se corre ninguna CNN
    CRLB        no hay para este test: las columnas crlb_* de los desgloses quedan en NaN

Protocolo: el de fusion_espejo.analisis por red: toda la calibracion (detector r, k;
sigma_t; sigma_red(conf); sigma_tri(snr); sigma(fotones del reflejo); rho) en las
imagenes 0-999 de cada red; todas las cifras en las 1000-1999; compuertas de 3 sigma
fijas; bootstrap de imagenes.

Partes:
    detectar    manchas candidatas (DoG, k >= 3, r = 1, 2) en los dos tests de semilla 4
                -> localizacion/datos/fusion_espejo_a45/ (no versionado)
    analisis    fusion_espejo.analisis para A45_s0, A45_s1 y A -> figuras/fusion_espejo_a45/<red>/
                (mismas tablas que la Etapa 0, incluida la sensibilidad a la calibracion)
    comparar    resumen por red (descomposicion de la ganancia) y comparaciones entre redes
                pareadas por emisor (video_id, frame, particle_id) con bootstrap de imagenes
                -> figuras/fusion_espejo_a45/fa45_*.csv, fig_fa45_*.png; crudo por deteccion en
                localizacion/datos/fusion_espejo_a45/detecciones_<red>.csv.gz
    verificar   comprobaciones (triangulacion GT a 45 grados, la asociacion reproduce cada
                gt_eval local, determinismo frente a analisis, unicidad de claves, archivos de
                entrada sin cambios); sale con error si alguna falla

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/fusion_espejo_a45.py detectar [--procesos 14]
    $PY figuras/fusion_espejo_a45.py analisis comparar verificar [--n-boot 2000]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import fusion_espejo as fm  # noqa: E402

DATOS = RAIZ / "localizacion" / "datos"
CORRIDAS = RAIZ / "localizacion" / "corridas"
TESTS = {"con": DATOS / "test_celula45fijo_b45_cerca", "sin": DATOS / "test_celula45fijo_sinrefl_b45_cerca"}
REDES = {"A": CORRIDAS / "hypatia_celula_b45_cerca_20261110-234627",
         "A45_s0": CORRIDAS / "hypatia_celula45fijo_b45_cerca_s0_20261118-075106",
         "A45_s1": CORRIDAS / "hypatia_celula45fijo_b45_cerca_s1_20261118-075106"}
CRLB_INEXISTENTE = AQUI / "crlb_espejo" / "crlb_celula45fijo_b45_cerca.csv"   # no se calcula (decision explicita)
CRUDOS = DATOS / "fusion_espejo_a45"
SALIDA = AQUI / "fusion_espejo_a45"
SEMILLA_BOOT = 20261120
COLOR = {"A": "#8a8984", "A45_s0": "#2a78d6", "A45_s1": "#0b3f7a"}


def configurar(red):
    """Apunta las constantes de fusion_espejo a la red y al test de semilla 4."""
    c = REDES[red]
    fm.TESTS = dict(TESTS)
    fm.CORRIDA = c
    fm.EVALS = {k: c / f"evaluacion_local_{TESTS[k].name}" for k in TESTS}
    fm.CRLB = CRLB_INEXISTENTE
    fm.CRUDOS = CRUDOS
    fm.SALIDA = SALIDA / red
    fm.figuras = lambda *a, **k: None          # no se duplican las figuras de la Etapa 0
    assert not CRLB_INEXISTENTE.exists()


def detectar(procesos):
    configurar("A")                             # las manchas no dependen de la red
    fm.detectar(procesos)


def analisis(n_boot):
    for red in REDES:
        print(f"\n===== {red} =====", flush=True)
        configurar(red)
        fm.analisis(n_boot)


# ----------------------------------------------------------------------------
# Brazos por deteccion (mismos pasos y semillas que fusion_espejo.analisis)
# ----------------------------------------------------------------------------

def brazos_red(red):
    """Repite los pasos de fusion_espejo.analisis hasta brazos() (deterministas: misma rng)
    y devuelve una tabla por deteccion de la red con la z de cada brazo."""
    configurar(red)
    rng = np.random.default_rng(fm.SEMILLA)
    px, geo, gt, pred = fm.preparar("con")
    r, k, _ = fm.elegir_detector(pred, gt, px)
    man = fm.cargar_manchas("con", r, k, pred, gt, px)
    cal = fm.calibrar(pred, man, gt, geo, px)
    z, j, extra = fm.brazos(pred, man, gt, geo, cal, px, rng)
    d = pred[["video_id", "frame", "pid", "ig", "evaluable", "x_px", "y_px", "z_nm", "conf", "z_gt", "photons",
              "photons_reflejo", "d_espejo_nm", "ratio_reflejo"]].copy()
    for nombre, zz in z.items():
        d[f"z_{nombre}"] = zz
    for nombre in ("B", "D_iv", "B_corrGT"):
        d[f"correcto_{nombre}"] = fm.correcto(pred, man, j[nombre])
    d["sigma_red"] = extra["sigA"]
    return d, dict(r=r, k=k, sigma_t=cal["sigma_t"], rho=cal["rho"], n_pares_cal=cal["n_pares"]), (pred, z, j, man)


# ----------------------------------------------------------------------------
# Bootstrap de imagenes de evaluacion
# ----------------------------------------------------------------------------

class Boot:
    """Pesos de remuestreo de las imagenes de evaluacion (fila 0 = estimacion puntual);
    los mismos para todas las redes y comparaciones (pareado por escena)."""

    def __init__(self, n_boot, semilla=SEMILLA_BOOT):
        self.img = np.asarray(fm.EVAL)
        self.pos = {v: i for i, v in enumerate(self.img)}
        rng = np.random.default_rng(semilla)
        n = len(self.img)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def suma(self, vid, x):
        k = np.fromiter((self.pos[v] for v in vid), int, len(vid))
        return self.W @ np.bincount(k, weights=np.asarray(x, float), minlength=len(self.img))

    def rmse(self, vid, e):
        return np.sqrt(self.suma(vid, e ** 2) / np.maximum(self.suma(vid, np.ones(len(e))), 1))

    def frac(self, vid, x):
        return self.suma(vid, x) / np.maximum(self.suma(vid, np.ones(len(x))), 1)


def resumir(v):
    r = v[1:][np.isfinite(v[1:])]
    if not len(r):
        return float(v[0]), np.nan, np.nan
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


# ----------------------------------------------------------------------------
# comparar
# ----------------------------------------------------------------------------

def leer(red, nombre):
    return pd.read_csv(SALIDA / red / f"fusion_espejo_{nombre}.csv")


def resumen_red(red, meta):
    """Una fila por red con la descomposicion de la ganancia, a partir de las tablas de
    fusion_espejo.analisis (imagenes 1000-1999)."""
    mis = leer(red, "mismos").set_index("brazo")
    glo = leer(red, "globales").set_index("brazo")
    cor = leer(red, "correlacion").iloc[0]
    sin = leer(red, "sin_reflejo").set_index("brazo")
    sin_g = leer(red, "sin_reflejo_globales").set_index("brazo")
    man = leer(red, "manchas").set_index("conjunto")
    D, Dsel, B, Bg, Dg, Dsc = (mis.loc[b] for b in ("D_iv", "D_sel", "B", "B_corrGT", "D_corrGT", "D_sin_comp"))
    return dict(
        red=red, detector_r=meta["r"], detector_k=meta["k"], sigma_t_nm=meta["sigma_t"],
        n_asociadas=int(D.n_asociadas),
        # cobertura y emparejamiento
        cobertura_D=D.cobertura, incorrectos_D=D.incorrectos, cobertura_B=B.cobertura, incorrectos_B=B.incorrectos,
        cobertura_corrGT=Bg.cobertura,
        # sobre la cobertura de D: red, triangulacion sola (D_sel) y fusion
        rmse_red_cubD=D.A_rmse, rmse_tri_cubD=Dsel.brazo_rmse, rmse_D_cubD=D.brazo_rmse,
        dif_D_red_cub=D.dif_rmse_cub, dif_D_red_cub_lo=D.dif_rmse_cub_lo, dif_D_red_cub_hi=D.dif_rmse_cub_hi,
        dif_tri_red_cub=Dsel.dif_rmse_cub, dif_tri_red_cub_lo=Dsel.dif_rmse_cub_lo, dif_tri_red_cub_hi=Dsel.dif_rmse_cub_hi,
        dif_D_tri_cub=D.dif_rmse_fus_tri, dif_D_tri_cub_lo=D.dif_rmse_fus_tri_lo, dif_D_tri_cub_hi=D.dif_rmse_fus_tri_hi,
        mediana_abs_red_cubD=D.A_mediana_abs, mediana_abs_D_cubD=D.brazo_mediana_abs,
        # filtrado de asociaciones: sin compuerta en z (D_sin_comp) y con la correspondencia GT
        rmse_red_cubB=Dsc.A_rmse, rmse_Dsincomp_cubB=Dsc.brazo_rmse, dif_Dsincomp_red=Dsc.dif_rmse_cub,
        dif_Dsincomp_red_lo=Dsc.dif_rmse_cub_lo, dif_Dsincomp_red_hi=Dsc.dif_rmse_cub_hi,
        rmse_red_cubGT=Dg.A_rmse, rmse_DcorrGT_cubGT=Dg.brazo_rmse,
        # todas las asociadas (D usa la z de la red donde no hay reflejo)
        rmse_red_todas=D.A_rmse_todas, rmse_D_todas=D.brazo_rmse_todas, dif_D_red_todas=D.dif_rmse_todas,
        dif_D_red_todas_lo=D.dif_rmse_todas_lo, dif_D_red_todas_hi=D.dif_rmse_todas_hi,
        frac300_red_todas=D.A_frac300_todas, frac300_D_todas=D.brazo_frac300_todas,
        rmse_DcorrGT_todas=Dg.brazo_rmse_todas, dif_DcorrGT_red_todas=Dg.dif_rmse_todas,
        # global (cilindro de evaluate.py)
        jaccard_red=glo.loc["A", "jaccard"], jaccard_D=glo.loc["D_iv", "jaccard"],
        dif_jaccard_D_lo=glo.loc["D_iv", "dif_jaccard_lo"], dif_jaccard_D_hi=glo.loc["D_iv", "dif_jaccard_hi"],
        recall_red=glo.loc["A", "recall"], recall_D=glo.loc["D_iv", "recall"],
        rmse_tp_red=glo.loc["A", "rmse_z_nm"], rmse_tp_D=glo.loc["D_iv", "rmse_z_nm"],
        # errores de las fuentes en los pares correctos de D
        n_pares_correctos=int(cor.n), rho_nucleo=cor.rho_nucleo, rho_todos=cor.rho_todos,
        sigma_rob_red=cor.sigma_rob_A, sigma_rob_tri=cor.sigma_rob_tri, sigma_rob_D=cor.sigma_rob_iv,
        rho_calibracion=meta["rho"],
        # control sin reflejo
        sin_cobertura_D=sin.loc["D_iv", "cobertura"], sin_dif_D_red_todas=sin.loc["D_iv", "dif_rmse_todas"],
        sin_dif_D_red_todas_lo=sin.loc["D_iv", "dif_rmse_todas_lo"], sin_dif_D_red_todas_hi=sin.loc["D_iv", "dif_rmse_todas_hi"],
        sin_jaccard_red=sin_g.loc["A", "jaccard"], sin_jaccard_D=sin_g.loc["D_iv", "jaccard"],
        manchas_con=int(man.loc["con", "manchas_candidatas_eval"]), manchas_sin=int(man.loc["sin", "manchas_candidatas_eval"]))


def comparaciones(det, boot):
    """Entre redes, pareado por emisor (video_id, frame, particle_id) en las imagenes de
    evaluacion: sobre los emisores asociados por las tres redes (todas) y, para cada par de
    redes, sobre los cubiertos por D en ambas."""
    k = ["video_id", "frame", "pid"]
    tab = {}
    for red, d in det.items():
        d = d[d.evaluable & d.video_id.isin(fm.EVAL)]
        assert not d.duplicated(k).any(), f"{red}: un emisor con dos detecciones asociadas"
        tab[red] = d.set_index(k)
    comun = tab["A"].index.intersection(tab["A45_s0"].index).intersection(tab["A45_s1"].index)
    zg = tab["A"].loc[comun, "z_gt"].to_numpy()
    for red in tab:
        assert np.array_equal(tab[red].loc[comun, "z_gt"].to_numpy(), zg)
    vid = comun.get_level_values(0).to_numpy()
    e = {}
    for red in tab:
        t = tab[red].loc[comun]
        e[red] = t.z_A.to_numpy() - zg
        e[red + "+D"] = t.z_D_iv.to_numpy() - zg
        e[red + "_cubD"] = np.isfinite(t.z_tri_D.to_numpy())
    filas = []

    def fila(conjunto, comparacion, m, a, b=None, n_extra=None):
        """RMSE del sistema a (o diferencia a - b) sobre la mascara m."""
        va = boot.rmse(vid[m], e[a][m])
        if b is None:
            v = va
        else:
            v = va - boot.rmse(vid[m], e[b][m])
        val, lo, hi = resumir(v)
        filas.append(dict(conjunto=conjunto, comparacion=comparacion, n=int(m.sum()), valor=val, ic_lo=lo, ic_hi=hi))
        return v

    todas = np.ones(len(comun), bool)
    for s in ("A", "A+D", "A45_s0", "A45_s0+D", "A45_s1", "A45_s1+D"):
        fila("comunes_3_redes", f"RMSE {s}", todas, s)
        filas.append(dict(conjunto="comunes_3_redes", comparacion=f"frac |e| > 300 nm {s}", n=int(todas.sum()),
                          **dict(zip(("valor", "ic_lo", "ic_hi"),
                                     resumir(boot.frac(vid, (np.abs(e[s]) > fm.R_Z).astype(float)))))))
    gan = {}
    for red in ("A", "A45_s0", "A45_s1"):
        gan[("todas", red)] = fila("comunes_3_redes", f"ganancia D: {red}+D - {red}", todas, red + "+D", red)
    for s in ("A45_s0", "A45_s1"):
        fila("comunes_3_redes", f"{s} - A", todas, s, "A")
        fila("comunes_3_redes", f"{s}+D - A+D", todas, s + "+D", "A+D")
        v = gan[("todas", s)] - gan[("todas", "A")]
        filas.append(dict(conjunto="comunes_3_redes", comparacion=f"ganancia D({s}) - ganancia D(A)", n=int(todas.sum()),
                          **dict(zip(("valor", "ic_lo", "ic_hi"), resumir(v)))))
        # sobre los emisores cubiertos por D en las dos redes
        m = e[s + "_cubD"] & e["A_cubD"]
        conj = f"cubiertos_D_{s}_y_A"
        for x in ("A", "A+D", s, s + "+D"):
            fila(conj, f"RMSE {x}", m, x)
        ga = fila(conj, "ganancia D: A+D - A", m, "A+D", "A")
        gs = fila(conj, f"ganancia D: {s}+D - {s}", m, s + "+D", s)
        fila(conj, f"{s} - A", m, s, "A")
        fila(conj, f"{s}+D - A+D", m, s + "+D", "A+D")
        filas.append(dict(conjunto=conj, comparacion=f"ganancia D({s}) - ganancia D(A)", n=int(m.sum()),
                          **dict(zip(("valor", "ic_lo", "ic_hi"), resumir(gs - ga)))))
    # semillas: s0 - s1
    filas.append(dict(conjunto="comunes_3_redes", comparacion="semillas: ganancia D(A45_s0) - ganancia D(A45_s1)",
                      n=int(todas.sum()), **dict(zip(("valor", "ic_lo", "ic_hi"),
                                                     resumir(gan[("todas", "A45_s0")] - gan[("todas", "A45_s1")])))))
    fila("comunes_3_redes", "semillas: A45_s0+D - A45_s1+D", todas, "A45_s0+D", "A45_s1+D")
    fila("comunes_3_redes", "semillas: A45_s0 - A45_s1", todas, "A45_s0", "A45_s1")
    m = e["A45_s0_cubD"] & e["A45_s1_cubD"]
    g0 = boot.rmse(vid[m], e["A45_s0+D"][m]) - boot.rmse(vid[m], e["A45_s0"][m])
    g1 = boot.rmse(vid[m], e["A45_s1+D"][m]) - boot.rmse(vid[m], e["A45_s1"][m])
    filas.append(dict(conjunto="cubiertos_D_A45_s0_y_A45_s1", comparacion="semillas: ganancia D(A45_s0) - ganancia D(A45_s1)",
                      n=int(m.sum()), **dict(zip(("valor", "ic_lo", "ic_hi"), resumir(g0 - g1)))))
    fila("cubiertos_D_A45_s0_y_A45_s1", "semillas: A45_s0+D - A45_s1+D", m, "A45_s0+D", "A45_s1+D")
    return pd.DataFrame(filas), dict(n_comunes=int(len(comun)), n_asociadas={r: int(len(t)) for r, t in tab.items()})


def figura(res, comp, rang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                         "savefig.dpi": 300})
    redes = list(REDES)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    # (a) ganancia de D sobre la red en su propia cobertura, en todas las asociadas y de la triangulacion sola
    ax = axes[0]
    filas = [("dif_D_red_cub", "D - red\n(cobertura de D)"), ("dif_tri_red_cub", "triangulacion sola - red\n(cobertura de D)"),
             ("dif_D_red_todas", "D - red\n(todas las asociadas)")]
    for i, red in enumerate(redes):
        r = res.set_index("red").loc[red]
        for j, (c, _) in enumerate(filas):
            y = j + (i - 1) * 0.22
            ax.errorbar(r[c], y, xerr=[[r[c] - r[c + "_lo"]], [r[c + "_hi"] - r[c]]], fmt="o", color=COLOR[red], ms=5,
                        capsize=2, label=red if j == 0 else None)
    ax.set_yticks(range(len(filas)), [t for _, t in filas])
    ax.invert_yaxis()
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("diferencia de RMSE z [nm] (negativo = mejora)")
    ax.set_title("Ganancia de D sobre cada red (test semilla 4)", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    # (b) mismos emisores cubiertos por D en A y en A45 s: RMSE de cada sistema (pareado)
    ax = axes[1]
    xt, et = [], []
    for g, s in enumerate(("A45_s0", "A45_s1")):
        c = comp[comp.conjunto == f"cubiertos_D_{s}_y_A"].set_index("comparacion")
        for i, red in enumerate(("A", s)):
            for j, suf in enumerate(("", "+D")):
                f = c.loc[f"RMSE {red}{suf}"]
                x = g * 2.6 + i + (j - 0.5) * 0.3
                ax.errorbar(x, f.valor, yerr=[[f.valor - f.ic_lo], [f.ic_hi - f.valor]], fmt="o" if suf == "" else "s",
                            color=COLOR[red], ms=6, capsize=2, mfc="white" if suf == "" else COLOR[red],
                            label=("red sola" if suf == "" else "red + D") if (g == 0 and i == 0) else None)
            xt.append(g * 2.6 + i)
            et.append(f"{red}\n(n = {int(c.n.iloc[0])})")
    ax.set_xticks(xt, et)
    ax.set_ylabel("RMSE z [nm]")
    ax.set_title("Mismos emisores, cubiertos por D en las dos redes", fontsize=9)
    ax.legend(fontsize=8)
    # (c) ganancia por distancia al espejo (cobertura de D de cada red)
    ax = axes[2]
    for red in redes:
        t = rang[(rang.red == red) & (rang.variable == "dist_espejo")]
        x = (t.lo + t.hi) / 2
        ax.plot(x, t.rmse_A_cubD, "o--", color=COLOR[red], mfc="white", ms=4, lw=1)
        ax.plot(x, t.rmse_D_cubD, "s-", color=COLOR[red], ms=4, lw=1.4, label=red)
    ax.set_xlabel("distancia al espejo [nm]")
    ax.set_ylabel("RMSE z sobre la cobertura de D [nm]")
    ax.set_title("Red sola (huecos) y red + D (llenos)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_fa45_ganancias.png", bbox_inches="tight")
    fig.savefig(SALIDA / "fig_fa45_ganancias.pdf", bbox_inches="tight")
    plt.close(fig)

    # sensibilidad a beta y a la linea
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, param, etq in zip(axes, ("beta_deg", "p0_px"), ("error de beta [grados]", "error de la linea [px]")):
        for red in redes:
            t = pd.read_csv(SALIDA / red / "fusion_espejo_sensibilidad.csv")
            t = t[t.parametro == param]
            ax.plot(t.delta, t.rmse_D_iv_cub, "s-", color=COLOR[red], ms=4, label=f"{red} + D")
            ax.plot(t.delta, t.rmse_A_cub_D_iv, "o--", color=COLOR[red], mfc="white", ms=4, lw=1, label=f"{red} sola")
        ax.set_xlabel(etq)
        ax.set_ylabel("RMSE z sobre la cobertura de D [nm]")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Sensibilidad a errores sistematicos de calibracion (imagenes 1000-1999)", fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_fa45_sensibilidad.png", bbox_inches="tight")
    fig.savefig(SALIDA / "fig_fa45_sensibilidad.pdf", bbox_inches="tight")
    plt.close(fig)


def comparar(n_boot):
    t0 = time.time()
    CRUDOS.mkdir(parents=True, exist_ok=True)
    det, metas = {}, {}
    for red in REDES:
        det[red], metas[red], _ = brazos_red(red)
        det[red].to_csv(CRUDOS / f"detecciones_{red}.csv.gz", index=False)
    res = pd.DataFrame([resumen_red(red, metas[red]) for red in REDES])
    res.to_csv(SALIDA / "fa45_resumen.csv", index=False)
    boot = Boot(n_boot)
    comp, info = comparaciones(det, boot)
    comp.to_csv(SALIDA / "fa45_comparacion.csv", index=False)
    rang = pd.concat([leer(red, "rangos").assign(red=red) for red in REDES], ignore_index=True)
    rang.to_csv(SALIDA / "fa45_rangos.csv", index=False)
    sens = pd.concat([leer(red, "sensibilidad").assign(red=red) for red in REDES], ignore_index=True)
    sens.to_csv(SALIDA / "fa45_sensibilidad.csv", index=False)
    (SALIDA / "fa45_meta.json").write_text(json.dumps(dict(
        n_boot=n_boot, semilla_bootstrap=SEMILLA_BOOT, unidad_remuestreo="video_id (imagenes 1000-1999)",
        calibracion="imagenes 0-999 de cada red", **info, segundos=round(time.time() - t0, 1)), indent=2))
    figura(res, comp, rang)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    print(res.T.to_string())
    print(comp.round(2).to_string(index=False))
    print(info)


# ----------------------------------------------------------------------------
# verificar
# ----------------------------------------------------------------------------

def _sha(ruta):
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def entradas_protegidas():
    """Archivos que este experimento solo lee: checkpoints, predicciones/gt_eval de las
    evaluaciones locales, tests y resultados de A45 y de la Etapa 0 original."""
    rutas = []
    for c in REDES.values():
        rutas.append(c / "mejor.pt")
        for t in TESTS.values():
            rutas += [c / f"evaluacion_local_{t.name}" / "predicciones.csv", c / f"evaluacion_local_{t.name}" / "gt_eval.csv"]
    for t in TESTS.values():
        rutas += sorted(t.iterdir())
    rutas += sorted((AQUI / "a45_espejo").glob("*.csv")) + sorted((AQUI / "fusion_espejo").glob("*.csv"))
    return {str(r.relative_to(RAIZ)): _sha(r) for r in rutas}


def verificar():
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    man_path = SALIDA / "fa45_entradas_sha256.json"
    actual = entradas_protegidas()
    if man_path.exists():
        previo = json.loads(man_path.read_text())
        cambiados = [k for k in previo if previo[k] != actual.get(k)]
        chequeo("E0 entradas protegidas sin cambios desde el manifiesto", not cambiados,
                f"{len(previo)} archivos; cambiados: {cambiados or 'ninguno'}")
    else:
        man_path.write_text(json.dumps(actual, indent=1))
        chequeo("E0 manifiesto de entradas protegidas creado", True, f"{len(actual)} archivos")

    for red in REDES:
        configurar(red)
        px, geo, gt, pred = fm.preparar("con")
        b = gt.video_id.map(geo.beta).to_numpy()
        if red == "A":
            chequeo("V0 beta = 45 en todo el test", np.all(b == 45.0), f"min {b.min()}, max {b.max()}")
            e = fm.esp.triangular_z(gt.s_gt.to_numpy(), gt.s_refl_gt.to_numpy(), b) - gt.z_nm.to_numpy()
            chequeo("V1 triangulacion con el reflejo GT a 45 grados reproduce z", np.abs(e).max() < 1e-6,
                    f"max |z_tri - z| = {np.abs(e).max():.2e} nm, n = {len(e)}")
        ge0 = pd.read_csv(fm.EVALS["con"] / "gt_eval.csv")
        p = pred[["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]]
        ge, pe = fm.mloc.evaluar(p, gt.assign(en_fov=gt.evaluable), px, fm.R_XY, fm.R_Z)
        r = fm.mloc.resumen(ge, pe)
        g0 = ge0[ge0.en_fov]
        rm0 = float(np.sqrt(np.mean(g0[g0.detectado].dz_nm ** 2)))
        chequeo(f"V4 {red}: la evaluacion local se reproduce", r["tp"] == int(g0.detectado.sum())
                and abs(r["rmse_z_nm"] - rm0) < 1e-6, f"TP {r['tp']} (gt_eval {int(g0.detectado.sum())}), RMSE z "
                f"{r['rmse_z_nm']:.3f} (gt_eval {rm0:.3f})")
        chequeo(f"V5 {red}: asociadas >= TP del cilindro", pred.evaluable.sum() >= r["tp"],
                f"{int(pred.evaluable.sum())} >= {r['tp']}")
        d = pred[pred.ig >= 0]
        chequeo(f"V6 {red}: un emisor por deteccion asociada (sin duplicados)", not d.duplicated(["video_id", "frame", "pid"]).any()
                and not d.ig.duplicated().any(), f"{len(d)} asociadas")
        # determinismo: los brazos recalculados dan las mismas tablas que analisis
        det, meta, (pr, z, j, man) = brazos_red(red)
        boot = fm.Boot(fm.EVAL, 50, np.random.default_rng(fm.SEMILLA + 1))
        mis = fm.mismos_emisores(pr, z, j, man, boot)
        mis0 = leer(red, "mismos")
        cols = ["brazo", "n_asociadas", "n_cubiertas", "cobertura", "incorrectos", "A_rmse", "brazo_rmse"]
        iguales = np.allclose(mis[cols[1:]].to_numpy(float), mis0[cols[1:]].to_numpy(float), rtol=0, atol=1e-9, equal_nan=True)
        chequeo(f"V7 {red}: brazos recalculados = tablas de analisis (cobertura, incorrectos, RMSE)", iguales,
                f"detector r = {meta['r']}, k = {meta['k']:g}, sigma_t = {meta['sigma_t']:.1f} nm")
        chequeo(f"V8 {red}: CRLB ausente solo deja en NaN las columnas crlb_*",
                leer(red, "rangos")[["crlb_solo", "crlb_conjunta"]].isna().all().all()
                and leer(red, "rangos")[["rmse_A", "rmse_D"]].notna().all().all(), "")
    pd.DataFrame(res).to_csv(SALIDA / "fa45_verificacion.csv", index=False)
    fallas = [x["chequeo"] for x in res if not x["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} comprobaciones pasan" + (f"; fallan: {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("partes", nargs="+", choices=["manifiesto", "detectar", "analisis", "comparar", "verificar"])
    p.add_argument("--procesos", type=int, default=14)
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    for parte in a.partes:
        if parte == "manifiesto":                # antes de todo: sha256 de las entradas protegidas
            (SALIDA / "fa45_entradas_sha256.json").write_text(json.dumps(entradas_protegidas(), indent=1))
            print("manifiesto de entradas protegidas escrito")
        elif parte == "detectar":
            detectar(a.procesos)
        elif parte == "analisis":
            analisis(a.n_boot)
        elif parte == "comparar":
            comparar(a.n_boot)
        else:
            verificar()


if __name__ == "__main__":
    main()
