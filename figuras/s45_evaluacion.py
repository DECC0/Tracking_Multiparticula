"""
Evaluacion del piloto S45 (Single Particle 3D; localizacion/configs/s45_single.yaml) frente a A45 y P3 fijo, en el
MISMO test independiente de una particula (localizacion/datos/test_s45_single_b45_cerca: semilla 14, 2000 imagenes,
~15 % sin emisor, reflectividad 0-1). Nada se ajusta con este test: postproc de A45 (umbral 0.4) para todos.

Metodos (las detecciones salen de infer_p3.inferir; para S45 solo se cambia la red que da el volumen, sin tocar
infer_p3, P2 ni la geometria):
    A   A45 con el postproc normal
    B   A45 con como mucho una deteccion: la de mayor confianza si supera el umbral (o ninguna)
    C   A45 + P3 fijo (modelo final)
    D   S45 con el postproc normal                       (parte s45, con el checkpoint del piloto)
    D1  S45 con como mucho una deteccion
    E   S45 + P3 fijo: P3 redistribuye el volumen de S45 con los mismos candidatos de reflejo (P2 congelada +
        detector clasico, excluidos los que caen a 2 px de las detecciones de S45). Tecnicamente valido solo si S45
        conserva la rejilla de salida de A45 (planos z, upsampling, escala): se comprueba antes de correrlo.
    E1  S45 + P3 fijo con como mucho una deteccion (parte e1; EXPLORATORIO, no entra en el criterio de decision).
        Sale de las detecciones ya guardadas de E (det_s45_p3.csv) con la misma regla que B y D1; no corre ninguna red
        ni cambia ningun parametro de P3.

Metricas por imagen (emparejamiento hungaro con el cilindro 150 / 300 nm de metricas.py; GT evaluable = en_fov y
en_rango_z; los emparejados con un emisor no evaluable se ignoran):
    recall, precision, detecciones por imagen, imagenes correctas (con emisor: exactamente una deteccion y es TP;
    sin emisor: ninguna deteccion), FP por imagen, de ellos "duplicados" (a <= 3 px lateral del emisor) y "z grosera"
    (a <= 150 nm lateral del emisor pero |dz| > 300 nm), RMSE lateral y axial de los TP, fraccion |dz| > 300 nm entre
    las detecciones a <= 150 nm lateral del emisor. Por estrato: reflejo visible (ratio >= 0.45), debil (0.05-0.45),
    sin luz (< 0.05) e imagenes sin emisor. IC 95 % por bootstrap pareado de imagenes (2000).

Partes:
    base      A, B, C -> localizacion/datos/s45/det_{a45,p3}.csv y figuras/s45/s45_base_*.csv
    s45 CKPT  D, D1, E con el checkpoint de S45 -> det_s45{,_p3}.csv y la comparacion completa
    tracking CKPT   modo single (mismo algoritmo y parametros que tracking_single_sim) sobre las secuencias
              independientes de una particula (semilla 11): A45, P3 y S45 (y S45 + P3)
    yeast CKPT      S45 en Yeast6_1 (exploratorio, sin GT)
    e1        E1 desde las detecciones guardadas de las partes base y s45 (sin checkpoint ni GPU) ->
              figuras/s45/s45_<conjunto>_e1_*.csv; las tablas de la decision (s45_<conjunto>_s45_*) no se tocan

    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 ~/miniforge3/envs/tesis/bin/python figuras/s45_evaluacion.py base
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
sys.path.insert(0, str(RAIZ / "localizacion"))
import tracking_3d  # noqa: E402,F401  el tracker de localizacion/: fijado antes de que la inferencia con P3 (p2_union_detectores)
import tracking_single  # noqa: E402,F401  ponga figuras/ primero en sys.path y tracking_3d sea figuras/tracking_3d.py

CONJUNTOS = {"test": RAIZ / "localizacion" / "datos" / "test_s45_single_b45_cerca",       # semilla 14: solo confirmacion
             "val": RAIZ / "localizacion" / "datos" / "val_s45_single_b45_cerca"}          # semilla 13 = seed_val: decision
TEST = CONJUNTOS["test"]
DATOS = RAIZ / "localizacion" / "datos" / "s45"
SALIDA = AQUI / "s45"
R_XY, R_Z = 150.0, 300.0
R_DUP_PX = 3.0
N_BOOT, SEMILLA_BOOT = 2000, 20261126
NOMBRES = {"A": "A45", "B": "A45 (≤ 1 det.)", "C": "A45 + P3 fijo", "D": "S45", "D1": "S45 (≤ 1 det.)", "E": "S45 + P3 fijo",
           "E1": "S45 + P3 fijo (≤ 1 det.)"}
PARES = (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D1"), ("C", "D"), ("C", "E"), ("D", "E"), ("D", "D1"))
PARES_E1 = (("D1", "E1"), ("B", "E1"), ("C", "E1"), ("E", "E1"))   # exploratorio


# ----------------------------------------------------------------------------
# deteccion
# ----------------------------------------------------------------------------

def _geo(m):
    from data.simulacion import COLUMNAS_GEOMETRIA
    return m[COLUMNAS_GEOMETRIA].reset_index(drop=True).astype(float)


def _cs():
    from data.simulacion import sim
    return sim.cargar_config(TEST / "config_simulador.json")


def sistema(modo, checkpoint=None):
    """Sistema de infer_p3 (semilla 0). Con checkpoint, la red A45 se reemplaza por la de S45 (misma interfaz)."""
    import infer_p3 as ip3
    from utils import cargar_modelo, elegir_dispositivo
    dev = elegir_dispositivo("auto")
    S = ip3.cargar_sistema(0, modo, dev)
    if checkpoint is not None:
        modelo, cfg, _ = cargar_modelo(checkpoint, dev)
        compatible(S["cfg_a45"], cfg)
        S["a45"], S["cfg_a45"] = modelo, cfg
        S["rutas"]["s45"] = Path(checkpoint)
    return S


def compatible(cfg_a45, cfg_s45):
    """S45 solo puede ir en lugar de A45 (y bajo P3) si conserva la rejilla, el modelo, la normalizacion y la
    entrada (canal de distancia): P3 trabaja sobre los planos z del volumen y la union de candidatos usa las
    detecciones con el mismo postproc."""
    from config import a_dict
    a, b = a_dict(cfg_a45), a_dict(cfg_s45)
    for sec in ("target", "modelo", "postproc"):
        if json.dumps(a[sec], sort_keys=True) != json.dumps(b[sec], sort_keys=True):
            raise ValueError(f"S45 no es intercambiable con A45: la seccion {sec} difiere")
    for c in ("canales", "canal_distancia_espejo", "normalizacion", "escala_entrada", "escala_distancia_px"):
        if a["datos"][c] != b["datos"][c]:
            raise ValueError(f"S45 no es intercambiable con A45: datos.{c} difiere")
    for c in ("mascara", "amp_esferica", "anillos_hacia_objetivo", "NA", "n_medio", "lambda_nm", "angulo_espejo_eje_deg",
              "recorte_pupila_real", "recorte_pupila_reflejo", "z_rango_nm"):
        if a["datos"]["simulador"].get(c) != b["datos"]["simulador"].get(c):
            raise ValueError(f"S45 no es intercambiable con A45: datos.simulador.{c} difiere (la PSF debe ser la misma)")
    return True


def detectar_test(S, modo, nombre, procesos=12):
    import infer_p3 as ip3
    imgs = np.load(TEST / "imagenes.npy", mmap_mode="r")
    imgs = np.asarray(imgs[:, 0] if imgs.ndim == 4 else imgs)
    m = pd.read_csv(TEST / "muestras.csv")
    d = ip3.inferir(dict(S, modo=modo), imgs, _geo(m), _cs(), None, procesos, "fp16").rename(columns={"t": "video_id"})
    DATOS.mkdir(parents=True, exist_ok=True)
    d.to_csv(DATOS / f"det_{nombre}.csv", index=False)
    print(f"{nombre}: {len(d)} detecciones en {len(imgs)} imagenes", flush=True)
    return d


def maximo_una(d):
    """Como mucho una deteccion por imagen: la de mayor confianza (todas superan ya el umbral del postproc)."""
    return d.sort_values(["video_id", "conf"], ascending=[True, False]).groupby("video_id").head(1).reset_index(drop=True)


# ----------------------------------------------------------------------------
# metricas
# ----------------------------------------------------------------------------

def por_imagen(d, gt, m, px):
    """Una fila por imagen con los conteos de la evaluacion."""
    from metricas import emparejar
    filas = []
    dv = {v: g for v, g in d.groupby("video_id")}
    gv = {v: g for v, g in gt.groupby("video_id")}
    for v in m.video_id:
        dd = dv.get(v, d.iloc[:0])
        gg = gv.get(v, gt.iloc[:0])
        ev = (gg.en_fov & gg.en_rango_z).to_numpy(bool) if len(gg) else np.zeros(0, bool)
        dp = np.c_[dd.x_px * px, dd.y_px * px, dd.z_nm] if len(dd) else np.zeros((0, 3))
        gp = np.c_[gg.x_px * px, gg.y_px * px, gg.z_nm] if len(gg) else np.zeros((0, 3))
        idd, igg = emparejar(dp, gp, R_XY, R_Z) if len(dd) and len(gg) else (np.zeros(0, int), np.zeros(0, int))
        tp_m = ev[igg] if len(igg) else np.zeros(0, bool)
        ign = (~ev[igg]).sum() if len(igg) else 0
        tp = int(tp_m.sum())
        fp = len(dd) - tp - int(ign)
        err = dp[idd[tp_m]] - gp[igg[tp_m]] if tp else np.zeros((0, 3))
        n_ev = int(ev.sum())
        f = dict(video_id=int(v), n_ev=n_ev, n_det=len(dd), tp=tp, fp=fp, se_lat=float((err[:, :2] ** 2).sum()),
                 se_z=float((err[:, 2] ** 2).sum()), dup=0, z_gruesa=0, n_lat=0, n_lat_z300=0)
        if len(gg) and len(dd):
            emp = set(idd[tp_m].tolist()) if tp else set()
            for k in np.flatnonzero(ev):
                dl = np.hypot(dp[:, 0] - gp[k, 0], dp[:, 1] - gp[k, 1])
                cerca = np.flatnonzero(dl <= R_XY)
                if len(cerca):
                    j = cerca[np.argmin(dl[cerca])]
                    f["n_lat"] += 1
                    f["n_lat_z300"] += int(abs(dp[j, 2] - gp[k, 2]) > R_Z)
                fp_idx = [j for j in range(len(dd)) if j not in emp]
                f["dup"] += int(sum(dl[j] <= R_DUP_PX * px for j in fp_idx))
                f["z_gruesa"] += int(sum((dl[j] <= R_XY) and abs(dp[j, 2] - gp[k, 2]) > R_Z for j in fp_idx))
        f["correcta"] = int((n_ev == 0 and fp == 0 and tp == 0) or (n_ev == 1 and tp == 1 and fp == 0))
        r = float(m.loc[m.video_id == v, "ratio_reflejo"].iloc[0])
        f["estrato"] = "sin emisor" if n_ev == 0 else ("reflejo sin luz (< 0.05)" if r < 0.05 else
                                                     ("reflejo debil (0.05-0.45)" if r < 0.45 else "reflejo visible (>= 0.45)"))
        filas.append(f)
    return pd.DataFrame(filas)


def metricas(F):
    s = F.sum(numeric_only=True)
    n = len(F)
    dv = lambda a, b: float(a) / float(b) if b else np.nan  # noqa: E731
    return dict(imagenes=n, recall=dv(s.tp, s.n_ev), precision=dv(s.tp, s.tp + s.fp), det_por_imagen=dv(s.n_det, n),
                imagenes_correctas=dv(s.correcta, n), fp_por_imagen=dv(s.fp, n), duplicados_por_100=100 * dv(s.dup, n),
                z_gruesa_fp_por_100=100 * dv(s.z_gruesa, n), rmse_lat_nm=np.sqrt(dv(s.se_lat, s.tp)), rmse_z_nm=np.sqrt(dv(s.se_z, s.tp)),
                frac_dz_300=dv(s.n_lat_z300, s.n_lat))


METRICAS_IC = ("recall", "precision", "imagenes_correctas", "fp_por_imagen", "rmse_z_nm", "frac_dz_300", "det_por_imagen")


def bootstrap(Fa, Fb, rng, n_boot=N_BOOT):
    """Diferencias b - a con IC 95 % por bootstrap pareado de imagenes."""
    assert (Fa.video_id.to_numpy() == Fb.video_id.to_numpy()).all()
    obs = {k: metricas(Fb)[k] - metricas(Fa)[k] for k in METRICAS_IC}
    bs = {k: [] for k in METRICAS_IC}
    n = len(Fa)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        ma, mb = metricas(Fa.iloc[i]), metricas(Fb.iloc[i])
        for k in METRICAS_IC:
            bs[k].append(mb[k] - ma[k])
    return {k: (obs[k], *np.nanpercentile(bs[k], [2.5, 97.5])) for k in METRICAS_IC}


def tablas(metodos, sufijo, pares=PARES, por_imagen_de=None):
    """metodos: {clave: DataFrame de detecciones}. Escribe metricas, estratos y comparaciones pareadas.
    por_imagen_de: claves cuyo por_imagen_<k>.csv se escribe (None = todas)."""
    from data.simulacion import sim
    px = float(_cs().pixel_nm)
    gt = pd.read_csv(TEST / "ground_truth.csv")
    m = pd.read_csv(TEST / "muestras.csv")
    F = {k: por_imagen(d, gt, m, px) for k, d in metodos.items()}
    SALIDA.mkdir(parents=True, exist_ok=True)
    M = pd.DataFrame([dict(metodo=k, nombre=NOMBRES[k], **metricas(f)) for k, f in F.items()])
    sufijo = f"{TEST.name.split('_')[0]}_{sufijo}"
    M.to_csv(SALIDA / f"s45_{sufijo}_metricas.csv", index=False)
    E = pd.DataFrame([dict(metodo=k, nombre=NOMBRES[k], estrato=e, **metricas(g)) for k, f in F.items() for e, g in f.groupby("estrato")])
    E.to_csv(SALIDA / f"s45_{sufijo}_estratos.csv", index=False)
    rng = np.random.default_rng(SEMILLA_BOOT)
    pares = [(a, b) for a, b in pares if a in F and b in F]
    C = pd.DataFrame([dict(a=a, b=b, metrica=k, dif=v[0], ic_lo=v[1], ic_hi=v[2]) for a, b in pares
                      for k, v in bootstrap(F[a], F[b], rng).items()])
    C.to_csv(SALIDA / f"s45_{sufijo}_comparaciones.csv", index=False)
    for k, f in F.items():
        if por_imagen_de is None or k in por_imagen_de:
            f.to_csv(DATOS / f"por_imagen_{k}.csv", index=False)
    print(M.round(4).to_string(index=False))
    print(E.pivot_table(index="estrato", columns="metodo", values=["recall", "imagenes_correctas", "fp_por_imagen", "rmse_z_nm"]).round(3).to_string())
    print(C.round(4).to_string(index=False))
    return M, E, C


# ----------------------------------------------------------------------------
# partes
# ----------------------------------------------------------------------------

def parte_base():
    S = sistema("fijo")
    DATOS.mkdir(parents=True, exist_ok=True)
    a45 = detectar_test(S, "a45", "a45")
    p3 = detectar_test(S, "fijo", "p3")
    tablas({"A": a45, "B": maximo_una(a45), "C": p3}, "base")


def parte_s45(ckpt):
    S = sistema("fijo", ckpt)
    s45 = detectar_test(S, "a45", "s45")
    s45p3 = detectar_test(S, "fijo", "s45_p3")
    base_dir = RAIZ / "localizacion" / "datos" / "s45" / DATOS.name           # A y C ya evaluados (parte base)
    base = {k: pd.read_csv(base_dir / f"det_{n}.csv") for k, n in (("A", "a45"), ("C", "p3"))}
    tablas({"A": base["A"], "B": maximo_una(base["A"]), "C": base["C"], "D": s45, "D1": maximo_una(s45), "E": s45p3}, "s45")


def parte_e1():
    """E1 = S45 + P3 fijo con como mucho una deteccion, EXPLORATORIO: misma regla maximo_una que B y D1 sobre las
    detecciones guardadas de E (det_s45_p3.csv, parte s45). No corre redes ni cambia P3. Las tablas de la decision
    (sufijo s45) no se reescriben: se escriben aparte con el sufijo e1, junto con B, C, D1 y E como referencia."""
    det = {n: pd.read_csv(DATOS / f"det_{n}.csv") for n in ("a45", "p3", "s45", "s45_p3")}
    tablas({"B": maximo_una(det["a45"]), "C": det["p3"], "D1": maximo_una(det["s45"]), "E": det["s45_p3"],
            "E1": maximo_una(det["s45_p3"])}, "e1", pares=PARES_E1, por_imagen_de=("E1",))


def parte_tracking(ckpt):
    """Modo single (tracking_single_sim.correr_conjunto: el mismo algoritmo, parametros y umbral) sobre las secuencias
    independientes de una particula (semilla 11): A45, A45 + P3 (detecciones ya guardadas) y S45, S45 + P3."""
    import infer_p3 as ip3
    import tracking_single_sim as tss
    from data.simulacion import sim
    C = tss.cargar("independiente")
    u = float(yaml.safe_load((tss.SALIDA / "tracking_single_parametros.yaml").read_text())["umbral_posterior"])
    secs = np.load(tss.DATOS / "independiente" / "secuencias.npy", mmap_mode="r")
    cs = sim.cargar_config(tss.DATOS / "independiente" / "config_simulador.json")
    S = sistema("fijo", ckpt)
    for modo, clave in (("a45", "s45"), ("fijo", "s45_p3")):
        partes = []
        for vid in C["m"].index:
            m = C["m"].loc[[vid]]
            geo = pd.concat([_geo(m)] * secs.shape[1], ignore_index=True)
            d = ip3.inferir(dict(S, modo=modo), np.asarray(secs[vid]), geo, cs, None, 8, "fp16").rename(columns={"t": "frame"})
            partes.append(d.assign(video_id=vid, secuencia=f"independiente/v{vid:03d}"))
        d = pd.concat(partes, ignore_index=True)
        d.insert(0, "det_id", np.arange(len(d)) + 10_000_000)
        d.to_csv(DATOS / f"tracking_det_{clave}.csv", index=False)
        C["det"][("natural", clave)] = d
    filas = []
    for clave in ("a45", "p3", "s45", "s45_p3"):
        sal, _, _ = tss.correr_conjunto(C, "natural", clave)
        E = tss.etiquetar(C, sal, "natural", clave, u)
        Sm = tss.sumas(E)
        for met in ("single", "oraculo"):
            filas.append(dict(modelo=clave, metodo=met, **tss.metricas(Sm[Sm.metodo == met])))
    T = pd.DataFrame(filas)
    T.to_csv(SALIDA / "s45_tracking_single.csv", index=False)
    print(T[["modelo", "metodo", "cobertura", "precision_id", "errores_100", "rmse_lat_nm", "rmse_z_nm", "frac_z_mayor_300"]].round(3).to_string(index=False))


def parte_yeast(ckpt):
    """S45 en Yeast6_1 (exploratorio, sin GT): detecciones por cuadro, multiplicidad alrededor del objeto (a <= 5 px del
    centro de luz de single-object), continuidad del modo single sobre sus detecciones y z (diagnostico)."""
    import tifffile
    import infer_p3 as ip3
    import tracking_p3_yeast6_1 as tpy
    import tracking_single as ts
    from data.simulacion import sim
    cfgj = json.loads((tpy.DATOS / "config.json").read_text())["config"]
    imgs = tifffile.imread(tpy.DATOS / "yeast6_1_ventana.tif")
    cs = sim.cargar_config(tpy.DATOS / "config.json")
    geo = pd.DataFrame([[45.0, cfgj["orientacion_espejo_deg"], *cfgj["espejo_punto_px"]]] * len(imgs),
                       columns=["espejo_angulo_eje_deg", "espejo_orientacion_deg", "espejo_punto_x_px", "espejo_punto_y_px"])
    S = sistema("fijo", ckpt)
    obj = pd.read_csv(RAIZ / "localizacion" / "datos" / "yeast6_1_objeto" / "auto" / "cuadros_objeto_a45.csv")
    man = pd.read_csv(RAIZ / "localizacion" / "datos" / "yeast6_1_single" / "manchas.csv")
    meta = yaml.safe_load((RAIZ / "localizacion" / "datos" / "yeast6_1_single" / "auto" / "tracking.yaml").read_text())
    ps = ts.ParametrosSingle(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["tracking"].items()})
    px = float(cs.pixel_nm)
    sec = "yeast6_1_ventana.tif"
    filas = []
    for clave, modo, d in (("a45", None, pd.read_csv(tpy.DATOS / "salida" / "detecciones_a45.csv")),
                           ("p3", None, pd.read_csv(tpy.DATOS / "salida" / "detecciones_p3.csv")),
                           ("s45", "a45", None), ("s45_p3", "fijo", None)):
        if d is None:
            d = ip3.inferir(dict(S, modo=modo), imgs, geo, cs, None, 8, "fp16").rename(columns={"t": "frame"})
            d = d.assign(secuencia=sec, det_id=np.arange(len(d)))
            d.to_csv(DATOS / f"yeast_det_{clave}.csv", index=False)
        cx, cy = obj.x_px.to_numpy(), obj.y_px.to_numpy()
        dc = np.hypot(d.x_px - cx[d.frame], d.y_px - cy[d.frame])
        n_obj = np.bincount(d.frame[dc <= 5.0], minlength=len(imgs))
        _, cu, _ = ts.rastrear_single_tabla(d[["det_id", "secuencia", "frame", "x_px", "y_px", "z_nm", "conf"]], ps, px, {sec: len(imgs)},
                                            {sec: imgs.shape[1:]}, man, {sec: meta["secuencias"][0]["espejo_orientacion_deg"]})
        a = cu[cu.estado == "aceptado"]
        dl = np.hypot(a.x_px - cx[a.frame], a.y_px - cy[a.frame])
        paso = np.hypot(np.diff(cu.x_px), np.diff(cu.y_px))
        dz = np.diff(cu.z_nm)
        filas.append(dict(modelo=clave, det_por_cuadro=len(d) / len(imgs), det_a_5px_del_objeto_media=float(n_obj.mean()),
                          cuadros_con_mas_de_1_en_el_objeto=int((n_obj > 1).sum()), single_aceptados=len(a),
                          single_dist_centro_de_luz_mediana_px=float(np.nanmedian(dl)), single_paso_max_px=float(np.nanmax(paso)),
                          z_mediana_nm=float(a.z_nm.median()), z_sd_nm=float(a.z_nm.std()), rms_dz_nm=float(np.sqrt(np.nanmean(dz ** 2)))))
    T = pd.DataFrame(filas)
    T.to_csv(SALIDA / "s45_yeast6_1.csv", index=False)
    print(T.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("parte", choices=("base", "s45", "e1", "tracking", "yeast"))
    p.add_argument("checkpoint", nargs="?", default=None, help="mejor.pt del piloto S45 (partes s45)")
    p.add_argument("--conjunto", default="test", choices=list(CONJUNTOS),
                   help="val (seed_val = 13, para decidir) o test (semilla 14, confirmacion)")
    p.add_argument("--salida", default=None, help="otra carpeta para tablas y detecciones (p. ej. para probar el codigo)")
    a = p.parse_args()
    global TEST, DATOS, SALIDA
    TEST = CONJUNTOS[a.conjunto]
    DATOS = (Path(a.salida) / "datos" if a.salida else RAIZ / "localizacion" / "datos" / "s45") / a.conjunto
    if a.salida:
        SALIDA = Path(a.salida) / "tablas"
    DATOS.mkdir(parents=True, exist_ok=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    if a.parte == "base":
        parte_base()
        return
    if a.parte == "e1":
        parte_e1()
        return
    if not a.checkpoint:
        p.error(f"la parte {a.parte} necesita el checkpoint del piloto")
    {"s45": parte_s45, "tracking": parte_tracking, "yeast": parte_yeast}[a.parte](a.checkpoint)


if __name__ == "__main__":
    main()
