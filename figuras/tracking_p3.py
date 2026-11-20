"""
Tracking 3D con el modelo final (P3 fijo) frente a A45, con el mismo enlace
temporal (localizacion/tracking_3d.py) y los mismos parametros para los dos.
Ver resultados/resultados_tracking_p3.md.

Partes:
    datos      localizacion/generar_secuencias_tracking.py (ver su docstring): secuencias
               temporales autenticas del simulador con la config de A45, 50 cuadros a
               10 Hz, browniano 3D en la celula, espejo y reflejos, D = 0.02 y 0.2 um^2/s;
                 seleccion   semilla 7, 20 secuencias;  evaluacion  semilla 8, 50 secuencias
               mas la secuencia de demostracion (TIFF + config.json) en demo/. El GT trae
               la identidad (particle_id) y solo se usa para evaluar.
               -> localizacion/datos/tracking_p3/{seleccion,evaluacion,demo}/
    localizar  P3 fijo y A45 (semilla 0 del par A45 / P2) cuadro a cuadro con
               infer_tracking_p3.localizar (= infer_p3.inferir) -> detecciones_{p3,a45}.csv
               + localizacion.yaml en cada carpeta
    seleccion  sigma_loc por eje = RMS de los errores de los TP de los dos modelos juntos en
               seleccion (el mismo para los dos); rejilla movimiento x max_gap x largo_min x
               r_chi; criterio fijado de antemano: beta ISBI medio sobre los 2 modelos x 2 D.
               paso = sqrt(2 D dt) con el D de la secuencia (conocido, como tracking_base.py)
               -> figuras/tracking_p3/tracking_p3_seleccion.csv, tracking_p3_parametros.yaml
    analisis   en evaluacion, una sola vez, con los parametros elegidos: P3 y A45 con el
               tracker, los mismos con el oraculo de identidad (GT de su emparejamiento; separa
               localizacion de asociacion) y el GT exacto con el tracker (errores de asociacion
               con localizacion perfecta); IC 95 % por bootstrap pareado de secuencias. Sensibilidad:
               cada modelo con su propio sigma_loc. -> figuras/tracking_p3/*.csv, *.png
    manifiesto rutas, tamanos y SHA256 de los datos (no versionados), checkpoints, codigo y
               tablas, mas semillas, entorno y comandos -> figuras/tracking_p3/manifiesto_reproducibilidad.yaml

El enlace usa el D VERDADERO de cada secuencia para el paso esperado (como tracking_base.py):
es informacion del simulador, no una posicion ni una identidad GT, pero en datos reales hay
que fijarlo a priori o estimarlo (resultados/resultados_tracking_p3.md, limitaciones).

Uso:
    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    $PY figuras/tracking_p3.py datos [--procesos 12]           # ~1.5 min
    LD_PRELOAD=$LD $PY figuras/tracking_p3.py localizar [--procesos 12]   # ~11 min GPU
    $PY figuras/tracking_p3.py seleccion analisis manifiesto     # ~1 min
    # --datos DIR / --salida DIR: otra carpeta de datos / de tablas (verificar la reproduccion
    # sin tocar las guardadas)
"""
import argparse
import hashlib
import itertools
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "localizacion"))
import generar_secuencias_tracking as gst  # noqa: E402
from generar_secuencias_tracking import CONJUNTOS, T, DS  # noqa: E402
from tracking_3d import ParametrosTracking, paso_desde_D, rastrear, coordenadas_nm  # noqa: E402
import metricas_tracking as mtr  # noqa: E402

DATOS = gst.DATOS                 # --datos lo cambia (p. ej. para verificar la reproduccion en otra carpeta)
SALIDA = Path(__file__).resolve().parent / "tracking_p3"      # --salida idem
MODELOS = ("a45", "p3")
SEMILLA_RED = 0
REJILLA = dict(movimiento=("browniano", "velocidad_constante"), max_gap=(0, 2, 5, 10), largo_min=(1, 5, 8),
               r_chi=(3.37, 4.59))   # cuantiles 99 % y 99.99 % de chi2_3
N_BOOT, SEMILLA_BOOT = 2000, 20261129
NOMBRE = {"a45": "A45", "p3": "P3 fijo", "a45_oraculo": "A45 + oráculo", "p3_oraculo": "P3 fijo + oráculo",
          "gt": "GT exacto + tracker"}


# ----------------------------------------------------------------------------
# datos (localizacion/generar_secuencias_tracking.py)
# ----------------------------------------------------------------------------

def datos(procesos):
    gst.generar(DATOS, procesos)

# ----------------------------------------------------------------------------
# localizacion
# ----------------------------------------------------------------------------

def localizar_todo(procesos):
    import infer_tracking_p3 as itp
    for nombre in CONJUNTOS:
        out = DATOS / nombre
        t0 = time.time()
        secs = itp.leer_secuencias([out])
        det, meta = itp.localizar(secs, list(MODELOS), SEMILLA_RED, "auto", procesos=procesos)
        for m, d in det.items():
            d.assign(video_id=d.secuencia.str.split("/v").str[-1].astype(int)).to_csv(out / f"detecciones_{m}.csv", index=False)
        meta["tiempo_s"] = round(time.time() - t0, 1)
        (out / "localizacion.yaml").write_text(yaml.safe_dump(itp._plano(meta), sort_keys=False, allow_unicode=True))
        print(f"{nombre}: " + ", ".join(f"{m} {len(d)} det" for m, d in det.items()) + f" ({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------
# enlace y evaluacion
# ----------------------------------------------------------------------------

def cargar(nombre):
    out = DATOS / nombre
    from data.simulacion import sim
    cs = sim.cargar_config(out / "config_simulador.json")
    px, dt = float(cs.pixel_nm), float(cs.dt_s)
    gt = pd.read_csv(out / "ground_truth.csv")
    m = pd.read_csv(out / "muestras.csv").set_index("video_id")
    det = {k: pd.read_csv(out / f"detecciones_{k}.csv") for k in MODELOS}
    return dict(px=px, dt=dt, gt=gt, m=m, det=det, gv={v: g for v, g in gt.groupby("video_id")},
                dv={k: {v: g for v, g in d.groupby("video_id")} for k, d in det.items()})


def sigma_loc(C):
    """RMSE por eje de los TP de cada modelo en C y el comun (RMS de los dos juntos)."""
    errs = {}
    for k in MODELOS:
        e = []
        for v, g in C["gv"].items():
            d = C["dv"][k].get(v, C["det"][k].iloc[:0])
            de = mtr.emparejar_detecciones(g, d, C["px"])
            e.append(de.loc[de.tp, ["dx_nm", "dy_nm", "dz_nm"]].to_numpy())
        errs[k] = np.concatenate(e)
    por = {k: tuple(float(x) for x in np.sqrt((e ** 2).mean(0))) for k, e in errs.items()}
    comun = tuple(float(x) for x in np.sqrt((np.concatenate(list(errs.values())) ** 2).mean(0)))
    return por, comun


def pistas(d, px, p):
    return rastrear(d.frame.to_numpy(), coordenadas_nm(d, px), p, d.conf.to_numpy()) if len(d) else np.zeros(0, int)


def evaluar_fuente(C, fuente, base, D_filtro=None):
    """Sumas por secuencia de una fuente (a45, p3, a45_oraculo, p3_oraculo, gt) con parametros base
    (dict de ParametrosTracking sin paso: el paso sale del D de cada secuencia)."""
    filas = []
    for v, g in C["gv"].items():
        D = float(C["m"].loc[v, "D_um2_s"])
        if D_filtro is not None and D != D_filtro:
            continue
        p = ParametrosTracking(**base, paso_nm=paso_desde_D(D, C["dt"]))
        if fuente == "gt":
            d = g[mtr.evaluable(g)][["frame", "x_px", "y_px", "z_nm"]].assign(conf=1.0)
            d["track_id"] = pistas(d, C["px"], p)
        else:
            k = fuente.split("_")[0]
            d = C["dv"][k].get(v, C["det"][k].iloc[:0])[["frame", "x_px", "y_px", "z_nm", "conf"]].copy()
            if fuente.endswith("_oraculo"):
                d["track_id"] = mtr.oraculo_identidad(mtr.emparejar_detecciones(g, d, C["px"]))
                if p.largo_min > 1 and len(d):          # mismo filtro de pistas cortas que el tracker
                    c = d.groupby("track_id").frame.transform("size")
                    d.loc[c < p.largo_min, "track_id"] = -1
            else:
                d["track_id"] = pistas(d, C["px"], p)
        s, _ = mtr.evaluar_secuencia(g, d, C["px"], T)
        filas.append(dict(video_id=v, fuente=fuente, D_um2_s=D, **s))
    return pd.DataFrame(filas)


def seleccion():
    SALIDA.mkdir(parents=True, exist_ok=True)
    C = cargar("seleccion")
    por, comun = sigma_loc(C)
    print("sigma_loc por modelo (seleccion):", {k: [round(x, 1) for x in v] for k, v in por.items()},
          "comun:", [round(x, 1) for x in comun])
    filas = []
    t0 = time.time()
    claves = list(REJILLA)
    for vals in itertools.product(*REJILLA.values()):
        base = dict(zip(claves, vals), sigma_loc_nm=comun)
        for k in MODELOS:
            t = evaluar_fuente(C, k, base)
            for D, s in t.groupby("D_um2_s"):
                filas.append(dict(zip(claves, vals), modelo=k, D_um2_s=D, **mtr.agregar(s)))
    R = pd.DataFrame(filas)
    R.to_csv(SALIDA / "tracking_p3_seleccion.csv", index=False)
    crit = R.groupby(claves).beta.mean().sort_values(ascending=False)
    mejor = dict(zip(claves, crit.index[0]))
    mejor = {k: (v.item() if hasattr(v, "item") else v) for k, v in mejor.items()}
    print(f"rejilla: {len(crit)} combinaciones ({time.time() - t0:.0f} s); mejores (beta medio):")
    print(crit.head(8).to_string())
    params = dict(mejor, sigma_loc_nm=list(comun), criterio="beta ISBI medio (2 modelos x 2 D) en seleccion",
                  sigma_loc_por_modelo={k: list(v) for k, v in por.items()},
                  paso="sqrt(2 D dt) con el D de cada secuencia", beta_criterio=float(crit.iloc[0]))
    (SALIDA / "tracking_p3_parametros.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    print("elegidos:", params)


def _bootstrap_dif(ta, tb, rng, n_boot=N_BOOT):
    """Metricas de ta y tb (mismas secuencias, mismo orden) y su diferencia b - a con IC por bootstrap pareado."""
    cols = [c for c in ta.columns if c not in ("video_id", "fuente", "D_um2_s") and np.issubdtype(ta[c].dtype, np.number)]
    A, B = ta[cols].to_numpy(float), tb[cols].to_numpy(float)
    est = lambda X: mtr.agregar(dict(zip(cols, X)))  # noqa: E731
    ea, eb = est(A.sum(0)), est(B.sum(0))
    w = rng.multinomial(len(A), np.full(len(A), 1 / len(A)), size=n_boot)
    ba, bb = pd.DataFrame([est(x @ A) for x in w]), pd.DataFrame([est(x @ B) for x in w])
    out = {}
    for k in ea:
        d = bb[k] - ba[k]
        out[k] = dict(a=ea[k], b=eb[k], dif=eb[k] - ea[k], lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5),
                      a_lo=np.nanpercentile(ba[k], 2.5), a_hi=np.nanpercentile(ba[k], 97.5),
                      b_lo=np.nanpercentile(bb[k], 2.5), b_hi=np.nanpercentile(bb[k], 97.5))
    return out, (ba, bb)


METRICAS = ["recall", "precision", "rmse_x_nm", "rmse_y_nm", "rmse_z_nm", "rmse_3d_nm", "rmse_3d_pista_nm",
            "rmse_z_pista_nm", "alpha", "beta", "jsc", "jsc_pistas", "idsw_por_pista", "frag_por_pista",
            "seguidas", "cobertura", "pistas_est_por_gt", "idsw_enc_cerca_100", "idsw_enc_sep_100", "idsw_sin_enc_100"]


def analisis():
    SALIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMILLA_BOOT)
    P = yaml.safe_load((SALIDA / "tracking_p3_parametros.yaml").read_text())
    base = {k: P[k] for k in ("movimiento", "max_gap", "largo_min", "r_chi")}
    base["sigma_loc_nm"] = tuple(P["sigma_loc_nm"])
    C = cargar("evaluacion")
    t0 = time.time()
    fuentes = ("a45", "p3", "a45_oraculo", "p3_oraculo", "gt")
    S = pd.concat([evaluar_fuente(C, f, base) for f in fuentes], ignore_index=True)
    S.to_csv(SALIDA / "tracking_p3_sumas.csv", index=False)
    print(f"evaluacion: {S.video_id.nunique()} secuencias, {len(fuentes)} fuentes ({time.time() - t0:.0f} s)")
    # metricas por fuente y D (con IC), y diferencias pareadas P3 - A45
    filas, difs = [], []
    for D in (None, *DS):
        sel = S if D is None else S[S.D_um2_s == D]
        etiqueta = "todos" if D is None else D
        g = {f: sel[sel.fuente == f].sort_values("video_id").reset_index(drop=True) for f in fuentes}
        r, (bt_a, bt_p) = _bootstrap_dif(g["a45"], g["p3"], rng)
        ro, (bo_a, bo_p) = _bootstrap_dif(g["a45_oraculo"], g["p3_oraculo"], rng)
        rg, _ = _bootstrap_dif(g["gt"], g["gt"], rng, n_boot=200)
        for k in METRICAS:
            for f, val, lo, hi in (("a45", r[k]["a"], r[k]["a_lo"], r[k]["a_hi"]), ("p3", r[k]["b"], r[k]["b_lo"], r[k]["b_hi"]),
                                   ("a45_oraculo", ro[k]["a"], ro[k]["a_lo"], ro[k]["a_hi"]),
                                   ("p3_oraculo", ro[k]["b"], ro[k]["b_lo"], ro[k]["b_hi"]), ("gt", rg[k]["a"], np.nan, np.nan)):
                filas.append(dict(D_um2_s=etiqueta, fuente=f, metrica=k, valor=val, ic_lo=lo, ic_hi=hi))
            # componente de asociacion: (P3 - A45) con tracker menos (P3 - A45) con oraculo
            dd = (bt_p[k] - bt_a[k]) - (bo_p[k] - bo_a[k])
            difs.append(dict(D_um2_s=etiqueta, metrica=k, dif_tracker=r[k]["dif"], lo_tracker=r[k]["lo"], hi_tracker=r[k]["hi"],
                             dif_oraculo=ro[k]["dif"], lo_oraculo=ro[k]["lo"], hi_oraculo=ro[k]["hi"],
                             dif_asociacion=r[k]["dif"] - ro[k]["dif"], lo_asociacion=np.nanpercentile(dd, 2.5),
                             hi_asociacion=np.nanpercentile(dd, 97.5)))
    M, Dif = pd.DataFrame(filas), pd.DataFrame(difs)
    M.to_csv(SALIDA / "tracking_p3_metricas.csv", index=False)
    Dif.to_csv(SALIDA / "tracking_p3_diferencias.csv", index=False)
    piv = M[M.D_um2_s.astype(str) == "todos"].pivot(index="metrica", columns="fuente", values="valor").loc[METRICAS, list(fuentes)]
    print(piv.to_string(float_format=lambda v: f"{v:.4g}"))
    print(Dif[Dif.D_um2_s.astype(str) == "todos"].set_index("metrica")[["dif_tracker", "lo_tracker", "hi_tracker", "dif_oraculo",
                                                                        "dif_asociacion", "lo_asociacion", "hi_asociacion"]]
          .to_string(float_format=lambda v: f"{v:.4g}"))
    # sensibilidad: cada modelo con su propio sigma_loc (no es la comparacion principal)
    sens = []
    for k in MODELOS:
        b = dict(base, sigma_loc_nm=tuple(P["sigma_loc_por_modelo"][k]))
        sens.append(dict(fuente=k, **mtr.agregar(evaluar_fuente(C, k, b))))
    pd.DataFrame(sens).to_csv(SALIDA / "tracking_p3_sensibilidad_sigma.csv", index=False)
    print("sensibilidad (sigma propio):\n", pd.DataFrame(sens).set_index("fuente")[["alpha", "beta", "jsc", "idsw_por_pista",
                                                                                    "seguidas", "rmse_z_pista_nm"]].to_string())
    # contexto de los datos: apariciones / desapariciones y encuentros
    gt = C["gt"]
    ev = mtr.evaluable(gt)
    ctx = dict(secuencias=int(gt.video_id.nunique()), trayectorias=int(gt.groupby("video_id").particle_id.nunique().sum()),
               puntos_gt=len(gt), frac_no_evaluable=float(1 - ev.mean()),
               trayectorias_que_salen_del_rango_z=int((gt[~ev].groupby(["video_id", "particle_id"]).size() > 0).sum()),
               cuadros_enc_cerca=int(S[S.fuente == "gt"].cuadros_enc_cerca.sum()),
               cuadros_enc_sep=int(S[S.fuente == "gt"].cuadros_enc_sep.sum()), cuadros_gt=int(S[S.fuente == "gt"].cuadros_gt.sum()))
    (SALIDA / "tracking_p3_contexto.yaml").write_text(yaml.safe_dump(ctx, sort_keys=False))
    print(ctx)
    figura(M, Dif)


def figura(M, Dif):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"a45": "#1f77b4", "p3": "#2ca02c", "a45_oraculo": "#9ecae1", "p3_oraculo": "#a1d99b", "gt": "#555555"}
    mets = [("rmse_z_pista_nm", "RMSE z en las pistas [nm]"), ("rmse_3d_pista_nm", "RMSE 3D en las pistas [nm]"),
            ("alpha", "α ISBI"), ("jsc_pistas", "JSC de pistas"), ("idsw_por_pista", "cambios de id por pista"),
            ("seguidas", "fracción de partículas seguidas")]
    fig, axs = plt.subplots(1, len(mets), figsize=(3.1 * len(mets), 3.4))
    fuentes = ["a45", "p3", "a45_oraculo", "p3_oraculo", "gt"]
    for ax, (k, et) in zip(axs, mets):
        for j, D in enumerate(DS):
            for i, f in enumerate(fuentes):
                r = M[(M.metrica == k) & (M.fuente == f) & (M.D_um2_s.astype(str) == str(D))].iloc[0]
                x = j + (i - 2) * 0.15
                err = None if not np.isfinite(r.ic_lo) else [[r.valor - r.ic_lo], [r.ic_hi - r.valor]]
                ax.bar(x, r.valor, 0.14, color=col[f], label=NOMBRE[f] if j == 0 else None)
                if err is not None:
                    ax.errorbar(x, r.valor, yerr=err, color="k", lw=0.8, capsize=2)
        ax.set_xticks(range(len(DS)), [f"D = {D}" for D in DS])
        ax.set_title(et, fontsize=9)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_p3_metricas.png", dpi=300)
    fig.savefig(SALIDA / "fig_tracking_p3_metricas.pdf")
    print(f"-> {SALIDA / 'fig_tracking_p3_metricas.png'}")


# ----------------------------------------------------------------------------
# manifiesto de reproducibilidad
# ----------------------------------------------------------------------------

def _sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(r):
    r = Path(r).resolve()
    return str(r.relative_to(RAIZ)) if r.is_relative_to(RAIZ) else str(r)


def _archivo(r):
    return dict(ruta=_rel(r), bytes=Path(r).stat().st_size, sha256=_sha256(r))


CODIGO = ["localizacion/tracking_3d.py", "localizacion/infer_tracking_p3.py", "localizacion/metricas_tracking.py",
          "localizacion/generar_secuencias_tracking.py", "figuras/tracking_p3.py", "localizacion/infer_p3.py",
          "localizacion/infer.py", "localizacion/p3_precalcular.py", "localizacion/models/p3.py",
          "localizacion/postproc.py", "localizacion/metricas.py", "localizacion/data/simulacion.py",
          "simulador_nuevo/simulador.py", "geometria_espejo.py", "geometria_celula.py", "tracking/enlace.py",
          "tracking/metricas.py", "tracking/reflejos.py", "figuras/p2_union_detectores.py", "figuras/fusion_espejo.py"]


def manifiesto():
    """Rutas, tamanos y SHA256 de todo lo que no se versiona (datos, detecciones, checkpoints) y de
    lo que si (codigo, tablas), con semillas, entorno y comandos."""
    import subprocess
    import scipy
    import torch
    import infer_p3 as ip3
    SALIDA.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    datos = [_archivo(f) for f in sorted(DATOS.rglob("*")) if f.is_file()]
    tablas = [_archivo(f) for f in sorted(SALIDA.iterdir()) if f.is_file() and f.name != "manifiesto_reproducibilidad.yaml"]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    m = dict(
        descripcion="Tracking 3D P3 fijo frente a A45 (resultados/resultados_tracking_p3.md). Los datos, las detecciones "
                    "y los checkpoints no se versionan: se identifican por su SHA256.",
        generado=time.strftime("%Y-%m-%d %H:%M:%S"), git_head=git,
        entorno=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                     torch=str(torch.__version__), cuda=str(torch.version.cuda), gpu=gpu,
                     nota="localizacion en GPU con fp16 (infer_p3.inferir); en CPU (fp32) las z cambian < 2.2 nm "
                          "(resultados/modelo_final_p3.md)"),
        semillas=dict(conjuntos={k: v["semilla"] for k, v in CONJUNTOS.items()}, par_a45_p2=SEMILLA_RED,
                      bootstrap=SEMILLA_BOOT, n_boot=N_BOOT,
                      nota="cada secuencia: data.simulacion.generar_muestra(idx) con la semilla del conjunto "
                           "(SeedSequence por video y componente; independiente del orden y de los procesos)"),
        configuracion=dict(config_datos=_archivo(gst.corrida() / "config.yaml"), T=T, D_um2_s=list(DS),
                           n_emisores="4 + idx % 9", conjuntos={k: dict(v) for k, v in CONJUNTOS.items()},
                           paso_del_enlace="sqrt(2 D dt) con el D verdadero de cada secuencia"),
        checkpoints={k: _archivo(v) for k, v in ip3.CHECKPOINTS[SEMILLA_RED].items()},
        codigo=[_archivo(RAIZ / c) for c in CODIGO],
        datos=datos, tablas=tablas,
        comandos=["PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6",
                  "$PY localizacion/generar_secuencias_tracking.py --procesos 12      # = figuras/tracking_p3.py datos",
                  "LD_PRELOAD=$LD $PY figuras/tracking_p3.py localizar --procesos 12",
                  "$PY figuras/tracking_p3.py seleccion analisis manifiesto",
                  "LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py localizacion/datos/tracking_p3/demo/secuencia_demo.tif "
                  "--modelos p3 a45 --D-um2-s 0.2 --sigma-loc-nm 15.449543872919822 15.713179415394443 71.98851187751418 "
                  "--movimiento browniano --max-gap 10 --largo-min 8 --r-chi 4.59 --procesos 8 "
                  "--salida localizacion/datos/tracking_p3/demo/salida"])
    ruta = SALIDA / "manifiesto_reproducibilidad.yaml"
    ruta.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True, width=200))
    print(f"manifiesto: {len(datos)} archivos de datos, {len(tablas)} tablas, {len(CODIGO)} de codigo -> {ruta}")


def main():
    global DATOS, SALIDA
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("datos", "localizar", "seleccion", "analisis", "manifiesto"))
    p.add_argument("--procesos", type=int, default=12)
    p.add_argument("--datos", default=None, help=f"carpeta de datos (por defecto {_rel(DATOS)})")
    p.add_argument("--salida", default=None, help=f"carpeta de tablas y figuras (por defecto {_rel(SALIDA)})")
    a = p.parse_args()
    DATOS = Path(a.datos) if a.datos else DATOS
    SALIDA = Path(a.salida) if a.salida else SALIDA
    for parte in a.partes:
        {"datos": lambda: datos(a.procesos), "localizar": lambda: localizar_todo(a.procesos),
         "seleccion": seleccion, "analisis": analisis, "manifiesto": manifiesto}[parte]()


if __name__ == "__main__":
    main()
