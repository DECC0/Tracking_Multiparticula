"""
Evaluacion del modo single (localizacion/tracking_single.py) en simulaciones temporales de UNA
particula con su reflejo, nuevas y separadas de las de ajuste. Ver resultados/resultados_tracking_single.md.

Partes:
    datos      secuencias del simulador con la config de A45 (configs/celula_b45fijo.yaml de
               hypatia_celula45fijo_b45_cerca_s0, como generar_secuencias_tracking.py) con 1 emisor,
               T = 100 cuadros a 10 Hz, browniano 3D en la celula con espejo a 45 grados.
               Condiciones (todas las combinaciones, misma muestra base idx en cada una):
                 D        0.02 y 0.2 um^2/s
                 reflejo  visible (ratio_reflejo en [0.45, 1.0], el de entrenamiento) y debil
                          ([0.1, 0.2]); ratio tiene su propio flujo: la misma escena, solo cambia
                          la luz del reflejo
                 seleccion  semilla 9, 8 muestras base x 4 = 32 secuencias (umbral_posterior)
                 evaluacion semilla 10, 20 muestras base x 4 = 80 secuencias
               (semillas distintas de train 1, val 2, tests 3-6 y tracking_p3 7-8)
               -> localizacion/datos/tracking_single/{seleccion,evaluacion}/
    localizar  A45 y P3 fijo (semilla 0) cuadro a cuadro + manchas clasicas (evidencia del
               espejo) con infer_tracking_p3.localizar -> detecciones_{a45,p3}.csv, manchas.csv
    perturbar  prueba de estres de la ASOCIACION (las mismas filas para A45 y P3; el GT solo
               construye la perturbacion, no entra en el tracker), con su propia semilla:
                 cuadros vacios      5 % de los cuadros sin ninguna deteccion
                 real perdido        10 % de los cuadros sin las detecciones a <= 2 px del real
                                     (quedan las espurias: lo correcto es un hueco)
                 halo                Poisson(3) por cuadro a 3-10 px del real (como los anillos y
                                     el halo de la PSF real de Yeast6_1), z uniforme
                 uniformes           Poisson(2) por cuadro en el FOV
                 senuelos            2 pistas persistentes (browniano lento, D = 0.02, presentes
                                     el 80 % de los cuadros, z casi constante) a 5-25 px del real
               conf de cada espuria = conf de un TP de A45 de la secuencia x U(0.6, 1.1)
               (comparable con la del emisor, como en Yeast6_1). Ni las espurias ni los senuelos
               tienen manchas en la imagen ni reflejo.
               -> detecciones_{a45,p3}_perturbado.csv
    seleccion  umbral_posterior en {0, 0.3, 0.5, 0.7, 0.9}: el de mayor cobertura correcta con
               precision de identidad >= 0.95 (media de A45 y P3, natural y perturbado), fijado
               de antemano -> figuras/tracking_single/tracking_single_seleccion.csv, _parametros.yaml
    analisis   en evaluacion, una sola vez, con lo elegido: metodos (mismas detecciones)
                 multi            tracking_3d.rastrear, parametros de tracking_p3 (todas las pistas)
                 multi_larga      su pista mas larga (linea base ingenua)
                 max_conf         la deteccion de mayor conf de cada cuadro (linea base ingenua)
                 single_sin_espejo, single (con espejo), single_roi (con una ROI de 5 px en el
                                  cuadro 0: el GT desplazado <= 2 px, simula indicar la particula)
                 oraculo          la deteccion emparejada con el GT en cada cuadro (techo; usa GT)
               y el control a45_asoc_p3_z: la seleccion de A45 + single con la z de P3 en las
               mismas detecciones (asociacion fija: solo cambia la localizacion axial).
               Metricas por cuadro evaluable del emisor (en_fov y en_rango_z): correcto (salida a
               <= 150 nm lateral del real), sobre el reflejo, otra (espuria), hueco; cobertura,
               precision de identidad, huecos justificados (sin deteccion del real disponible),
               cambios de identidad, continuidad, RMSE lateral / z / 3D de los correctos; por
               estrato (D, reflejo, cerca del espejo = separacion real-reflejo < 3 px); IC 95 %
               por bootstrap pareado de secuencias. -> figuras/tracking_single/ (tablas por cuadro y salidas
               crudas en localizacion/datos/tracking_single/evaluacion/)

El paso del enlace usa el D VERDADERO de cada secuencia (como tracking_p3.py), igual para todos
los metodos; sigma_loc es el de tracking_p3_parametros.yaml (elegido en otras secuencias).

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    $PY figuras/tracking_single_sim.py datos [--procesos 12]
    LD_PRELOAD=$LD $PY figuras/tracking_single_sim.py localizar [--procesos 12]
    $PY figuras/tracking_single_sim.py perturbar seleccion analisis
"""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "localizacion"))          # primero: figuras/tracking_3d.py no debe tapar al modulo

DATOS = RAIZ / "localizacion" / "datos" / "tracking_single"
SALIDA = Path(__file__).resolve().parent / "tracking_single"
PARAMS_P3 = Path(__file__).resolve().parent / "tracking_p3" / "tracking_p3_parametros.yaml"
CONJUNTOS = {"seleccion": dict(semilla=9, n_base=8), "evaluacion": dict(semilla=10, n_base=20)}
# conjunto independiente para variantes posteriores (figuras/seguimiento_clasico_single.py): no entra en las
# partes por defecto de este script (solo con --conjuntos independiente)
CONJUNTOS_EXTRA = {"independiente": dict(semilla=11, n_base=8)}
TODOS = {**CONJUNTOS, **CONJUNTOS_EXTRA}
T = 100
DS = (0.02, 0.2)
REFLEJOS = {"visible": (0.45, 1.0), "debil": (0.1, 0.2)}
MODELOS = ("a45", "p3")
SEMILLA_RED = 0
SEMILLA_PERT = 20261121
R_ID_NM = 150.0                       # identidad correcta: a <= 150 nm lateral (r_xy de las metricas)
R_CERCA_PX = 3.0                      # "cerca del espejo": real y reflejo a < 3 px (PSF solapadas)
UMBRALES = (0.0, 0.3, 0.5, 0.7, 0.9)
PREC_MIN = 0.95
N_BOOT, SEMILLA_BOOT = 2000, 20261122
METODOS = ("multi_larga", "max_conf", "single_sin_espejo", "single", "single_roi", "oraculo")
NOMBRE = {"multi_larga": "multi: pista más larga", "max_conf": "máx. conf por cuadro", "single_sin_espejo": "single sin espejo",
          "single": "single", "single_roi": "single + ROI", "oraculo": "oráculo (GT)", "a45_asoc_p3_z": "asociación A45, z de P3"}


# ----------------------------------------------------------------------------
# datos
# ----------------------------------------------------------------------------

_G = {}


def _condiciones():
    return [(kd, kr) for kd in range(len(DS)) for kr in range(len(REFLEJOS))]


def _video(args):
    from data.simulacion import generar_muestra, evaluable
    kd, kr, idx = args
    cfg_datos, cfg_sim, banco, n_base = _G["cfg_datos"], _G["cfg_sim"], _G["banco"], _G["n_base"]
    nombre_r = list(REFLEJOS)[kr]
    cd = replace(cfg_datos, ratio_reflejo_rango=REFLEJOS[nombre_r])
    cv = replace(cfg_sim, n_frames=T, D_rango_um2_s=(DS[kd], DS[kd]), n_emisores_rango=(1, 1))
    video, gt, meta = generar_muestra(cd, cv, banco, idx)
    vid = (kd * len(REFLEJOS) + kr) * n_base + idx
    gt["video_id"] = vid
    ev = evaluable(gt)
    meta.update(video_id=vid, muestra=idx, D_um2_s=DS[kd], reflejo=nombre_r, frac_evaluable=float(ev.mean()))
    return vid, video, gt, meta


def datos(procesos=12, conjuntos=tuple(CONJUNTOS)):
    from multiprocessing import get_context
    import generar_secuencias_tracking as gst
    from config import cargar_config
    from data.dataset import DatasetSimulado
    from data.simulacion import sim
    cfg = cargar_config(gst.corrida() / "config.yaml").datos
    banco = None
    for nombre in conjuntos:
        c = TODOS[nombre]
        ds = DatasetSimulado(cfg, 1, c["semilla"], banco=banco)
        banco = ds.banco
        _G.update(cfg_datos=cfg, banco=banco, cfg_sim=ds.cfg_sim, n_base=c["n_base"])
        out = DATOS / nombre
        out.mkdir(parents=True, exist_ok=True)
        n_v = len(_condiciones()) * c["n_base"]
        H, W = ds.cfg_sim.H, ds.cfg_sim.W
        imgs = np.lib.format.open_memmap(out / "secuencias.npy", mode="w+", dtype=np.uint16, shape=(n_v, T, H, W))
        tablas, metas = [], []
        t0 = time.time()
        trabajos = [(kd, kr, i) for kd, kr in _condiciones() for i in range(c["n_base"])]
        with get_context("fork").Pool(procesos) as pool:
            for vid, video, gt, meta in pool.imap_unordered(_video, trabajos):
                imgs[vid] = video
                tablas.append(gt)
                metas.append(meta)
        imgs.flush()
        pd.concat(tablas, ignore_index=True).sort_values(["video_id", "frame"]).to_csv(out / "ground_truth.csv", index=False)
        pd.DataFrame(metas).sort_values("video_id").to_csv(out / "muestras.csv", index=False)
        sim.guardar_config(replace(ds.cfg_sim, n_frames=T), out / "config_simulador.json", banco)
        print(f"{nombre}: {n_v} secuencias de 1 emisor ({T} cuadros, semilla {c['semilla']}) -> {out} [{time.time() - t0:.0f} s]",
              flush=True)


# ----------------------------------------------------------------------------
# localizacion (redes congeladas) y manchas clasicas
# ----------------------------------------------------------------------------

def localizar(procesos=12, conjuntos=tuple(CONJUNTOS)):
    import infer_tracking_p3 as itp
    for nombre in conjuntos:
        out = DATOS / nombre
        t0 = time.time()
        secs = itp.leer_secuencias([out])
        det, meta, man = itp.localizar(secs, list(MODELOS), SEMILLA_RED, "auto", procesos=procesos, con_manchas=True)
        vid = lambda d: d.secuencia.str.split("/v").str[-1].astype(int)  # noqa: E731
        for m, d in det.items():
            d.assign(video_id=vid(d)).to_csv(out / f"detecciones_{m}.csv", index=False)
        man.assign(video_id=vid(man)).to_csv(out / "manchas.csv", index=False)
        meta["tiempo_s"] = round(time.time() - t0, 1)
        (out / "localizacion.yaml").write_text(yaml.safe_dump(itp._plano(meta), sort_keys=False, allow_unicode=True))
        print(f"{nombre}: " + ", ".join(f"{m} {len(d)} det" for m, d in det.items()) + f", {len(man)} manchas ({time.time() - t0:.0f} s)",
              flush=True)

# ----------------------------------------------------------------------------
# carga y perturbacion (prueba de estres de la asociacion)
# ----------------------------------------------------------------------------

def cargar(nombre, perturbado=None):
    """Datos de un conjunto: px, dt, H, W, gt, muestras, det {m: DataFrame} (natural y, si existe,
    perturbado), manchas."""
    from data.simulacion import sim
    out = DATOS / nombre
    cs = sim.cargar_config(out / "config_simulador.json")
    C = dict(nombre=nombre, px=float(cs.pixel_nm), dt=float(cs.dt_s), H=int(cs.H), W=int(cs.W),
             gt=pd.read_csv(out / "ground_truth.csv"), m=pd.read_csv(out / "muestras.csv").set_index("video_id"),
             manchas=pd.read_csv(out / "manchas.csv"))
    C["det"] = {("natural", k): pd.read_csv(out / f"detecciones_{k}.csv") for k in MODELOS}
    for k in MODELOS:
        r = out / f"detecciones_{k}_perturbado.csv"
        if r.exists():
            C["det"][("perturbado", k)] = pd.read_csv(r)
    if (out / "perturbacion.csv").exists():
        C["pert"] = pd.read_csv(out / "perturbacion.csv")
    return C


def _gt_real(g, T=T):
    """(T,) arreglos del emisor (una particula por secuencia): x, y, z, evaluable, x/y del reflejo, reflejo en fov."""
    g = g.set_index("frame").reindex(range(T))
    ev = (g.en_fov.fillna(False) & g.en_rango_z.fillna(False)).to_numpy(bool)
    return dict(x=g.x_px.to_numpy(float), y=g.y_px.to_numpy(float), z=g.z_nm.to_numpy(float), ev=ev,
                xr=g.x_reflejo_px.to_numpy(float), yr=g.y_reflejo_px.to_numpy(float),
                rf=g.reflejo_en_fov.fillna(False).to_numpy(bool))


def perturbar(nombre):
    C = cargar(nombre)
    sem = TODOS[nombre]["semilla"]
    H, W, px = C["H"], C["W"], C["px"]
    nuevos = {k: [] for k in MODELOS}
    marcas = []
    sig = max(int(C["det"][("natural", k)].det_id.max()) for k in MODELOS) + 1
    for vid, g in C["gt"].groupby("video_id"):
        rng = np.random.default_rng(np.random.SeedSequence(SEMILLA_PERT, spawn_key=(sem, int(vid))))
        R = _gt_real(g)
        d0 = C["det"][("natural", "a45")]
        d0 = d0[d0.video_id == vid]
        f = d0.frame.to_numpy()
        dr = np.hypot(d0.x_px.to_numpy() - R["x"][f], d0.y_px.to_numpy() - R["y"][f]) * px
        conf_tp = d0.conf.to_numpy()[dr <= R_ID_NM]
        if len(conf_tp) == 0:
            conf_tp = d0.conf.to_numpy() if len(d0) else np.array([0.5])
        vacio = rng.uniform(size=T) < 0.05
        perdido = rng.uniform(size=T) < 0.10
        filas = []
        # senuelos: 2 pistas persistentes lentas
        x0 = np.nan_to_num(R["x"][0], nan=W / 2), np.nan_to_num(R["y"][0], nan=H / 2)
        for _ in range(2):
            r, th = rng.uniform(5, 25), rng.uniform(0, 2 * np.pi)
            p = np.clip([x0[0] + r * np.cos(th), x0[1] + r * np.sin(th)], 5, [W - 6, H - 6])
            paso_px = np.sqrt(2 * 0.02 * C["dt"]) * 1000 / px
            cam = p + np.cumsum(rng.normal(0, paso_px, (T, 2)), 0)
            z = rng.uniform(-2000, 2000) + rng.normal(0, 100, T)
            ruido = rng.normal(0, 20 / px, (T, 2))
            presente = rng.uniform(size=T) < 0.8
            cf = rng.choice(conf_tp, T) * rng.uniform(0.6, 1.1, T)
            for t in np.flatnonzero(presente):
                filas.append((t, *(cam[t] + ruido[t]), z[t], cf[t], "senuelo"))
        for t in range(T):
            nh, nu = rng.poisson(3), rng.poisson(2)
            r, th = rng.uniform(3, 10, nh), rng.uniform(0, 2 * np.pi, nh)
            xh = np.nan_to_num(R["x"][t], nan=W / 2) + r * np.cos(th)
            yh = np.nan_to_num(R["y"][t], nan=H / 2) + r * np.sin(th)
            xu, yu = rng.uniform(-0.5, W - 0.5, nu), rng.uniform(-0.5, H - 0.5, nu)
            zz = rng.uniform(-2500, 2500, nh + nu)
            cf = rng.choice(conf_tp, nh + nu) * rng.uniform(0.6, 1.1, nh + nu)
            for i in range(nh):
                filas.append((t, xh[i], yh[i], zz[i], cf[i], "halo"))
            for i in range(nu):
                filas.append((t, xu[i], yu[i], zz[nh + i], cf[nh + i], "uniforme"))
        e = pd.DataFrame(filas, columns=["frame", "x_px", "y_px", "z_nm", "conf", "tipo"])
        e = e[(e.x_px >= -0.5) & (e.x_px < W - 0.5) & (e.y_px >= -0.5) & (e.y_px < H - 0.5) & ~vacio[e.frame.to_numpy()]]
        e = e.assign(secuencia=d0.secuencia.iloc[0] if len(d0) else f"{nombre}/v{vid:03d}", video_id=vid,
                     det_id=sig + np.arange(len(e)))
        sig += len(e)
        for k in MODELOS:
            d = C["det"][("natural", k)]
            d = d[d.video_id == vid].assign(tipo="red")
            f = d.frame.to_numpy()
            cerca = np.hypot(d.x_px.to_numpy() - R["x"][f], d.y_px.to_numpy() - R["y"][f]) <= 2.0
            d = d[~vacio[f] & ~(perdido[f] & np.nan_to_num(cerca, nan=False).astype(bool))]
            nuevos[k].append(pd.concat([d, e[d.columns]], ignore_index=True).sort_values(["frame", "det_id"]))
        marcas.append(pd.DataFrame(dict(video_id=vid, frame=np.arange(T), vacio=vacio, real_perdido=perdido & ~vacio)))
    out = DATOS / nombre
    for k in MODELOS:
        pd.concat(nuevos[k], ignore_index=True).to_csv(out / f"detecciones_{k}_perturbado.csv", index=False)
    pd.concat(marcas, ignore_index=True).to_csv(out / "perturbacion.csv", index=False)
    n = pd.concat(nuevos["a45"])
    print(f"{nombre} perturbado: {len(n) / (len(marcas) * T):.1f} det/cuadro (A45; {n.tipo.value_counts().to_dict()})")


# ----------------------------------------------------------------------------
# metodos (todos sobre las mismas detecciones de una secuencia)
# ----------------------------------------------------------------------------

def _params():
    from tracking_3d import ParametrosTracking
    from tracking_single import ParametrosSingle
    q = yaml.safe_load(PARAMS_P3.read_text())
    multi = ParametrosTracking(sigma_loc_nm=tuple(q["sigma_loc_nm"]), movimiento=q["movimiento"], max_gap=q["max_gap"],
                               largo_min=q["largo_min"], r_chi=q["r_chi"])
    single = ParametrosSingle(sigma_loc_nm=tuple(q["sigma_loc_nm"]), umbral_posterior=0.0)
    return multi, single


def _salida(d, idx, metodo, extra=None):
    """Tabla por cuadro (una fila por deteccion elegida) de un metodo."""
    s = d.iloc[idx][["frame", "det_id", "x_px", "y_px", "z_nm", "conf"]].copy() if len(idx) else \
        pd.DataFrame(columns=["frame", "det_id", "x_px", "y_px", "z_nm", "conf"])
    s["metodo"] = metodo
    if extra is not None:
        for c, v in extra.items():
            s[c] = v
    return s


def correr_secuencia(args):
    """Salidas de todos los metodos en una secuencia (video vid, detecciones d de un modelo)."""
    from tracking_3d import rastrear, coordenadas_nm, paso_desde_D
    import tracking_single as ts
    vid, d, man, gt, D, phi, px, dt, H, W = args
    pm, ps = _params()
    pm = replace(pm, paso_nm=paso_desde_D(D, dt))
    d = d.sort_values(["frame", "det_id"]).reset_index(drop=True)
    out = []
    # multi y su pista mas larga
    k = rastrear(d.frame.to_numpy(), coordenadas_nm(d, px), pm, d.conf.to_numpy()) if len(d) else np.zeros(0, int)
    if (k >= 0).any():
        v, c = np.unique(k[k >= 0], return_counts=True)
        out.append(_salida(d, np.flatnonzero(k == v[c.argmax()]), "multi_larga"))
    R = _gt_real(gt)
    f = d.frame.to_numpy()
    real = (np.hypot(d.x_px.to_numpy() - R["x"][f], d.y_px.to_numpy() - R["y"][f]) * px <= R_ID_NM) & R["ev"][f] if len(d) \
        else np.zeros(0, bool)
    multi = dict(pistas=int(len(np.unique(k[k >= 0]))), ids_real=int(len(np.unique(k[(k >= 0) & real]))),
                 enlazadas=int((k >= 0).sum()), enlazadas_real=int(((k >= 0) & real).sum()), det_real=int(real.sum()))
    # maxima conf por cuadro
    if len(d):
        out.append(_salida(d, d.groupby("frame").conf.idxmax().to_numpy(), "max_conf"))
    # single (umbral 0: el umbral se aplica despues sobre posterior)
    sec = d.secuencia.iloc[0] if len(d) else "s"
    rng = np.random.default_rng(np.random.SeedSequence(SEMILLA_PERT + 1, spawn_key=(int(vid),)))
    off = rng.uniform(0, 2) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
    roi = (float(np.nan_to_num(R["x"][0], nan=W / 2) + off[0]), float(np.nan_to_num(R["y"][0], nan=H / 2) + off[1]), 5.0)
    diag = {}
    for metodo, kw, ro in (("single_sin_espejo", dict(usar_espejo=False), None), ("single", {}, None), ("single_roi", {}, roi)):
        p = replace(ps, paso_nm=paso_desde_D(D, dt), **kw)
        d2, cu, dg = ts.rastrear_single_tabla(d.assign(secuencia=sec), p, px, {sec: T}, {sec: (H, W)},
                                              man.assign(secuencia=sec), {sec: phi}, {sec: ro} if ro else None)
        cu = cu[cu.det_id.notna()]
        idx = d.reset_index().set_index("det_id").loc[cu.det_id.astype(int).to_numpy(), "index"].to_numpy()
        out.append(_salida(d, idx, metodo, dict(posterior=cu.posterior.to_numpy())))
        diag[metodo] = dg[sec]
    # oraculo: la deteccion mas cercana al real (lateral <= R_ID_NM) en cada cuadro evaluable
    if len(d):
        f = d.frame.to_numpy()
        dr = np.hypot(d.x_px.to_numpy() - R["x"][f], d.y_px.to_numpy() - R["y"][f]) * px
        ok = (dr <= R_ID_NM) & R["ev"][f]
        if ok.any():
            q = d[ok].assign(_d=dr[ok]).sort_values("_d").groupby("frame").head(1)
            out.append(_salida(d, d.index.get_indexer(q.index), "oraculo"))
    return vid, pd.concat(out, ignore_index=True), multi, diag


def correr_conjunto(C, perturbacion, modelo, procesos=14):
    from multiprocessing import get_context
    d = C["det"][(perturbacion, modelo)]
    trabajos = []
    for vid, g in C["gt"].groupby("video_id"):
        m = C["m"].loc[vid]
        trabajos.append((vid, d[d.video_id == vid], C["manchas"][C["manchas"].video_id == vid], g, float(m.D_um2_s),
                         float(m.espejo_orientacion_deg), C["px"], C["dt"], C["H"], C["W"]))
    with get_context("fork").Pool(procesos) as pool:
        res = pool.map(correr_secuencia, trabajos)
    sal = pd.concat([s.assign(video_id=v) for v, s, _, _ in res], ignore_index=True)
    multi = {v: mu for v, _, mu, _ in res}
    diag = {v: dg for v, _, _, dg in res}
    return sal.assign(perturbacion=perturbacion, modelo=modelo), multi, diag


# ----------------------------------------------------------------------------
# metricas
# ----------------------------------------------------------------------------

def etiquetar(C, sal, perturbacion, modelo, umbral):
    """Una fila por cuadro evaluable y metodo: etiqueta (correcto | reflejo | espuria | hueco),
    disponible (hay una deteccion del real en la entrada), estratos y errores."""
    px = C["px"]
    d = C["det"][(perturbacion, modelo)]
    pert = C.get("pert")
    filas = []
    for vid, g in C["gt"].groupby("video_id"):
        R = _gt_real(g)
        m = C["m"].loc[vid]
        dv = d[d.video_id == vid]
        f = dv.frame.to_numpy()
        dr = np.hypot(dv.x_px.to_numpy() - R["x"][f], dv.y_px.to_numpy() - R["y"][f]) * px
        disp = np.zeros(T, bool)
        disp[f[dr <= R_ID_NM]] = True
        sep = np.hypot(R["x"] - R["xr"], R["y"] - R["yr"])
        base = pd.DataFrame(dict(video_id=vid, frame=np.arange(T), evaluable=R["ev"], disponible=disp & R["ev"],
                                 cerca_espejo=sep < R_CERCA_PX, D_um2_s=m.D_um2_s, reflejo=m.reflejo,
                                 gx=R["x"], gy=R["y"], gz=R["z"], rx=R["xr"], ry=R["yr"], rf=R["rf"]))
        if pert is not None and perturbacion == "perturbado":
            pv = pert[pert.video_id == vid].set_index("frame").reindex(range(T))
            base["real_perdido"] = pv.real_perdido.to_numpy(bool)
            base["vacio"] = pv.vacio.to_numpy(bool)
        else:
            base["real_perdido"] = False
            base["vacio"] = False
        sv = sal[sal.video_id == vid]
        for met, s in sv.groupby("metodo"):
            if "posterior" in s and met.startswith("single"):
                s = s[s.posterior.fillna(1.0) >= umbral]
            b = base.merge(s[["frame", "x_px", "y_px", "z_nm", "det_id"]], on="frame", how="left").assign(metodo=met)
            filas.append(b)
        for met in set(METODOS) - set(sv.metodo):                        # metodo sin salida: todo hueco
            filas.append(base.assign(metodo=met, x_px=np.nan, y_px=np.nan, z_nm=np.nan, det_id=np.nan))
    E = pd.concat(filas, ignore_index=True)
    hay = E.x_px.notna()
    E["d_real_nm"] = np.hypot(E.x_px - E.gx, E.y_px - E.gy) * px
    E["d_refl_nm"] = np.hypot(E.x_px - E.rx, E.y_px - E.ry) * px
    E["etiqueta"] = np.select([~hay, E.d_real_nm <= R_ID_NM, E.rf & (E.d_refl_nm <= R_ID_NM)],
                              ["hueco", "correcto", "reflejo"], "espuria")
    E["dx_nm"] = np.where(E.etiqueta == "correcto", (E.x_px - E.gx) * px, np.nan)
    E["dy_nm"] = np.where(E.etiqueta == "correcto", (E.y_px - E.gy) * px, np.nan)
    E["dz_nm"] = np.where(E.etiqueta == "correcto", E.z_nm - E.gz, np.nan)
    return E[E.evaluable].assign(perturbacion=perturbacion, modelo=modelo)


def sumas(E):
    """Sumas por secuencia y metodo (para agregar y para el bootstrap)."""
    def f(g):
        et = g.etiqueta.to_numpy()
        sal = et != "hueco"
        ok = et == "correcto"
        # cambios de identidad: correcto <-> no correcto entre salidas consecutivas
        e2 = ok[sal]
        cambios = int((e2[1:] != e2[:-1]).sum()) if len(e2) > 1 else 0
        # continuidad: racha mas larga de correctos entre salidas (los huecos no la cortan)
        racha, mejor = 0, 0
        for v in e2:
            racha = racha + 1 if v else 0
            mejor = max(mejor, racha)
        dz, dx, dy = g.dz_nm.to_numpy(), g.dx_nm.to_numpy(), g.dy_nm.to_numpy()
        return pd.Series(dict(n=len(g), salidas=int(sal.sum()), correctos=int(ok.sum()), reflejo=int((et == "reflejo").sum()),
                              espuria=int((et == "espuria").sum()), disponibles=int(g.disponible.sum()),
                              no_disp=int((~g.disponible).sum()), huecos_just=int(((et == "hueco") & ~g.disponible).sum()),
                              huecos_perd=int(((et == "hueco") & g.disponible).sum()), cambios=cambios, racha=mejor,
                              se_lat=float(np.nansum(dx ** 2 + dy ** 2)), se_z=float(np.nansum(dz ** 2)),
                              ae_z_grande=int((np.abs(dz) > 300).sum())))
    return E.groupby(["perturbacion", "modelo", "metodo", "video_id"]).apply(f, include_groups=False).reset_index()


def metricas(S):
    """Metricas de una tabla de sumas (filas = secuencias)."""
    s = S[[c for c in S.columns if c not in ("perturbacion", "modelo", "metodo", "video_id")]].sum()
    dv = lambda a, b: float(a) / float(b) if b else np.nan  # noqa: E731
    return dict(cobertura=dv(s.correctos, s.n), precision_id=dv(s.correctos, s.salidas),
                cobertura_disponible=dv(s.correctos, s.disponibles),
                errores_100=100 * dv(s.reflejo + s.espuria, s.n), sobre_reflejo_100=100 * dv(s.reflejo, s.n),
                huecos_justificados=dv(s.huecos_just, s.no_disp), perdidos=dv(s.huecos_perd, s.disponibles),
                cambios_100=100 * dv(s.cambios, s.n), continuidad=dv(S.racha.sum(), s.n),
                rmse_lat_nm=np.sqrt(dv(s.se_lat, s.correctos)), rmse_z_nm=np.sqrt(dv(s.se_z, s.correctos)),
                rmse_3d_nm=np.sqrt(dv(s.se_lat + s.se_z, s.correctos)), frac_z_mayor_300=dv(s.ae_z_grande, s.correctos),
                cuadros=int(s.n), secuencias=int(len(S)))


def tabla(S, por=("perturbacion", "modelo", "metodo")):
    return pd.DataFrame([dict(zip(por, k if isinstance(k, tuple) else (k,)), **metricas(g)) for k, g in S.groupby(list(por))])


def bootstrap(Sa, Sb, metrica, rng, n_boot=N_BOOT):
    """Diferencia b - a de una metrica y su IC 95 % por bootstrap pareado de secuencias."""
    v = np.intersect1d(Sa.video_id, Sb.video_id)
    Sa, Sb = Sa.set_index("video_id").loc[v].reset_index(), Sb.set_index("video_id").loc[v].reset_index()
    obs = metricas(Sb)[metrica] - metricas(Sa)[metrica]
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(v), len(v))
        bs.append(metricas(Sb.iloc[i])[metrica] - metricas(Sa.iloc[i])[metrica])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return obs, lo, hi


def control_z_p3(C, sal_a45, perturbacion, umbral):
    """Asociacion de A45 + single con la z de P3 en las mismas detecciones (misma posicion lateral
    a <= 0.05 px en el mismo cuadro): separa la localizacion axial de la asociacion."""
    s = sal_a45[(sal_a45.metodo == "single") & (sal_a45.posterior.fillna(1) >= umbral)]
    dp = C["det"][(perturbacion, "p3")]
    m = s.merge(dp[["video_id", "frame", "x_px", "y_px", "z_nm"]], on=["video_id", "frame"], suffixes=("", "_p3"))
    m = m[np.hypot(m.x_px - m.x_px_p3, m.y_px - m.y_px_p3) <= 0.05].drop_duplicates(["video_id", "frame"])
    n0 = len(s)
    m = m.assign(z_nm=m.z_nm_p3, metodo="a45_asoc_p3_z").drop(columns=["x_px_p3", "y_px_p3", "z_nm_p3"])
    return m, dict(salidas_a45=n0, con_par_p3=len(m))


def _seleccion_umbral(C):
    filas = []
    for pert in ("natural", "perturbado"):
        for mod in MODELOS:
            sal, _, _ = correr_conjunto(C, pert, mod)
            for u in UMBRALES:
                E = etiquetar(C, sal[sal.metodo == "single"], pert, mod, u)
                filas.append(dict(perturbacion=pert, modelo=mod, umbral_posterior=u, **metricas(sumas(E[E.metodo == "single"]))))
    return pd.DataFrame(filas)


def seleccion():
    SALIDA.mkdir(parents=True, exist_ok=True)
    C = cargar("seleccion")
    R = _seleccion_umbral(C)
    R.to_csv(SALIDA / "tracking_single_seleccion.csv", index=False)
    M = R.groupby("umbral_posterior")[["cobertura", "precision_id", "errores_100", "huecos_justificados"]].mean()
    print(M.to_string(float_format=lambda v: f"{v:.3f}"))
    ok = M[M.precision_id >= PREC_MIN]
    u = float(ok.cobertura.idxmax()) if len(ok) else float(M.precision_id.idxmax())
    _, ps = _params()
    q = dict(umbral_posterior=u, criterio=f"max cobertura con precision_id >= {PREC_MIN} (media A45/P3 x natural/perturbado) en seleccion",
             cumple_criterio=bool(len(ok)), parametros_single=dict(ps.a_dict(), umbral_posterior=u, paso_nm="sqrt(2 D dt), D de la secuencia"),
             parametros_multi=yaml.safe_load(PARAMS_P3.read_text()), seleccion=M.reset_index().to_dict("list"))
    (SALIDA / "tracking_single_parametros.yaml").write_text(yaml.safe_dump(q, sort_keys=False, allow_unicode=True))
    print(f"umbral_posterior elegido: {u}")


# ----------------------------------------------------------------------------
# analisis (evaluacion, una sola vez)
# ----------------------------------------------------------------------------

ESTRATOS = {"todos": lambda E: E, "D 0.02": lambda E: E[E.D_um2_s == 0.02], "D 0.2": lambda E: E[E.D_um2_s == 0.2],
            "reflejo visible": lambda E: E[E.reflejo == "visible"], "reflejo débil": lambda E: E[E.reflejo == "debil"],
            "cerca del espejo (< 3 px)": lambda E: E[E.cerca_espejo], "lejos del espejo": lambda E: E[~E.cerca_espejo],
            "real perdido (hueco correcto)": lambda E: E[E.real_perdido], "real disponible": lambda E: E[E.disponible]}


def analisis():
    SALIDA.mkdir(parents=True, exist_ok=True)
    u = float(yaml.safe_load((SALIDA / "tracking_single_parametros.yaml").read_text())["umbral_posterior"])
    C = cargar("evaluacion")
    Es, multis, diags, sals, ctrl = [], [], [], [], {}
    for pert in ("natural", "perturbado"):
        sal_mod = {}
        for mod in MODELOS:
            sal, multi, diag = correr_conjunto(C, pert, mod)
            sal_mod[mod] = sal
            sals.append(sal)
            Es.append(etiquetar(C, sal, pert, mod, u))
            multis += [dict(perturbacion=pert, modelo=mod, video_id=v, **mu) for v, mu in multi.items()]
            diags += [dict(perturbacion=pert, modelo=mod, video_id=v, metodo=met, **{k: x for k, x in dg.items() if np.isscalar(x)})
                      for v, d in diag.items() for met, dg in d.items()]
        s, info = control_z_p3(C, sal_mod["a45"], pert, u)
        ctrl[pert] = info
        Es.append(etiquetar(C, s, pert, "a45", u).query("metodo == 'a45_asoc_p3_z'"))
    E = pd.concat(Es, ignore_index=True)
    E.to_csv(DATOS / "evaluacion" / "tracking_single_cuadros.csv.gz", index=False)          # crudos: no versionados
    pd.concat(sals, ignore_index=True).to_csv(DATOS / "evaluacion" / "tracking_single_salidas.csv.gz", index=False)
    D = pd.DataFrame(diags)
    D.to_csv(SALIDA / "tracking_single_diagnostico.csv", index=False)
    MU = pd.DataFrame(multis)
    MU.to_csv(SALIDA / "tracking_single_multi_por_secuencia.csv", index=False)
    S = sumas(E)
    S.to_csv(SALIDA / "tracking_single_sumas.csv", index=False)
    M = tabla(S)
    M.to_csv(SALIDA / "tracking_single_metricas.csv", index=False)
    cols = ["perturbacion", "modelo", "metodo", "cobertura", "precision_id", "errores_100", "sobre_reflejo_100", "huecos_justificados",
            "perdidos", "cambios_100", "continuidad", "rmse_lat_nm", "rmse_z_nm", "rmse_3d_nm"]
    print(M[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # multi: todas las pistas
    MM = MU.groupby(["perturbacion", "modelo"]).agg(pistas_por_secuencia=("pistas", "mean"), pistas_max=("pistas", "max"),
                                                    ids_por_particula=("ids_real", "mean"), enlazadas=("enlazadas", "sum"),
                                                    enlazadas_real=("enlazadas_real", "sum")).reset_index()
    MM["frac_enlazadas_que_son_el_real"] = MM.enlazadas_real / MM.enlazadas
    MM.to_csv(SALIDA / "tracking_single_multi.csv", index=False)
    print(MM.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    # estratos
    filas = []
    for nom, f in ESTRATOS.items():
        Ee = f(E)
        if len(Ee):
            for k, g in sumas(Ee).groupby(["perturbacion", "modelo", "metodo"]):
                filas.append(dict(estrato=nom, perturbacion=k[0], modelo=k[1], metodo=k[2], **metricas(g)))
    ES = pd.DataFrame(filas)
    ES.to_csv(SALIDA / "tracking_single_estratos.csv", index=False)
    # comparaciones pareadas (IC 95 %)
    rng = np.random.default_rng(SEMILLA_BOOT)
    comp = []
    sel = lambda p, m, me: S[(S.perturbacion == p) & (S.modelo == m) & (S.metodo == me)]  # noqa: E731
    for pert in ("natural", "perturbado"):
        for mod in MODELOS:
            for a, b in (("multi_larga", "single"), ("max_conf", "single"), ("single_sin_espejo", "single"), ("single", "single_roi"),
                         ("single", "oraculo")):
                for met in ("cobertura", "precision_id", "errores_100", "rmse_z_nm"):
                    comp.append(dict(perturbacion=pert, modelo=mod, a=a, b=b, metrica=met,
                                     **dict(zip(("dif", "ic_lo", "ic_hi"), bootstrap(sel(pert, mod, a), sel(pert, mod, b), met, rng)))))
        for a, b in (("single", "single"), ("oraculo", "oraculo")):              # P3 - A45 con su propia asociacion / oraculo
            for met in ("cobertura", "precision_id", "rmse_z_nm", "rmse_3d_nm", "frac_z_mayor_300"):
                comp.append(dict(perturbacion=pert, modelo="p3 - a45", a=a, b=b, metrica=met,
                                 **dict(zip(("dif", "ic_lo", "ic_hi"), bootstrap(sel(pert, "a45", a), sel(pert, "p3", b), met, rng)))))
        for met in ("rmse_z_nm", "rmse_3d_nm", "frac_z_mayor_300"):              # solo z: asociacion de A45 fija
            comp.append(dict(perturbacion=pert, modelo="a45 asoc, z p3 - a45", a="single", b="a45_asoc_p3_z", metrica=met,
                             **dict(zip(("dif", "ic_lo", "ic_hi"), bootstrap(sel(pert, "a45", "single"), sel(pert, "a45", "a45_asoc_p3_z"),
                                                                             met, rng)))))
    CP = pd.DataFrame(comp)
    CP.to_csv(SALIDA / "tracking_single_comparaciones.csv", index=False)
    print(CP.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    (SALIDA / "tracking_single_control_z.yaml").write_text(yaml.safe_dump(ctrl))
    figuras(E, M, ES, C, pd.concat(sals, ignore_index=True), u)


def figuras(E, M, ES, C, sal, u):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mets = [m for m in METODOS if m != "oraculo"] + ["oraculo"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7.5), sharex=True)
    for i, pert in enumerate(("natural", "perturbado")):
        for j, (met, et) in enumerate((("cobertura", "cobertura correcta"), ("precision_id", "precisión de identidad"),
                                       ("errores_100", "errores de identidad / 100 cuadros"), ("rmse_z_nm", "RMSE z de los correctos [nm]"))):
            ax = axs[i, j]
            for k, (mod, col) in enumerate((("a45", "#1f77b4"), ("p3", "#2ca02c"))):
                v = [M[(M.perturbacion == pert) & (M.modelo == mod) & (M.metodo == x)][met].squeeze() for x in mets]
                ax.bar(np.arange(len(mets)) + (k - 0.5) * 0.38, v, 0.38, color=col, label="A45" if mod == "a45" else "P3 fijo")
            ax.set_xticks(range(len(mets)))
            ax.set_xticklabels([NOMBRE[x] for x in mets], rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{et} ({pert})", fontsize=9)
            if met in ("cobertura", "precision_id"):
                ax.set_ylim(0, 1.02)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_single_metodos.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # ejemplo: la secuencia perturbada con mas errores de multi_larga (A45), x(t), y(t), z(t)
    Ep = E[(E.perturbacion == "perturbado") & (E.modelo == "a45")]
    malo = Ep[(Ep.metodo == "multi_larga") & Ep.etiqueta.isin(["espuria", "reflejo"])].groupby("video_id").size()
    vid = int(malo.idxmax()) if len(malo) else int(Ep.video_id.iloc[0])
    d = C["det"][("perturbado", "a45")]
    d = d[d.video_id == vid]
    R = _gt_real(C["gt"][C["gt"].video_id == vid])
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    t = np.arange(T) * C["dt"]
    px = C["px"]
    for ax, c, g, esc in zip(axs, ("x_px", "y_px", "z_nm"), (R["x"], R["y"], R["z"]), (px / 1000, px / 1000, 1 / 1000)):
        ax.plot(d.frame * C["dt"], d[c] * esc, ".", color="0.75", ms=3, label="todas las detecciones (A45 + espurias)")
        ax.plot(t, g * esc, "-", color="k", lw=1.2, label="GT del emisor")
        for met, col, mk in (("multi_larga", "#ff7f0e", "s"), ("single", "#d62728", "o")):
            s = sal[(sal.perturbacion == "perturbado") & (sal.modelo == "a45") & (sal.video_id == vid) & (sal.metodo == met)]
            if met == "single":
                s = s[s.posterior >= u]
            ax.plot(s.frame * C["dt"], s[c] * esc, mk, mfc="none", color=col, ms=5, label=NOMBRE[met] + " (A45)")
        ax.set_ylabel({"x_px": "x [µm]", "y_px": "y [µm]", "z_nm": "z [µm]"}[c])
    hue = Ep[(Ep.metodo == "single") & (Ep.video_id == vid) & (Ep.etiqueta == "hueco")].frame.to_numpy()
    for ax in axs:
        for f in hue:
            ax.axvspan(f * C["dt"] - 0.05, f * C["dt"] + 0.05, color="#fde0dd", lw=0, zorder=0)
    axs[0].legend(fontsize=7, ncol=2, loc="upper right")
    axs[0].set_title(f"evaluación, secuencia {vid} perturbada ({C['m'].loc[vid].reflejo}, D = {C['m'].loc[vid].D_um2_s}); "
                     "rosado: cuadros sin salida del modo single", fontsize=9)
    axs[2].set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_single_ejemplo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # estratos (single y multi_larga, A45 y P3, perturbado)
    est = [e for e in ESTRATOS if e != "todos"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
    for ax, met in zip(axs, ("precision_id", "cobertura")):
        for k, (mod, me, col) in enumerate((("a45", "multi_larga", "#ffbb78"), ("a45", "single", "#1f77b4"), ("p3", "single", "#2ca02c"))):
            v = [ES[(ES.estrato == e) & (ES.perturbacion == "perturbado") & (ES.modelo == mod) & (ES.metodo == me)][met].squeeze()
                 for e in est]
            ax.bar(np.arange(len(est)) + (k - 1) * 0.27, [np.nan if isinstance(x, pd.Series) else x for x in v], 0.27, color=col,
                   label=f"{'A45' if mod == 'a45' else 'P3 fijo'} + {NOMBRE[me]}")
        ax.set_xticks(range(len(est)))
        ax.set_xticklabels(est, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{met} por estrato (perturbado)", fontsize=9)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_tracking_single_estratos.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {SALIDA}/fig_tracking_single_*.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("datos", "localizar", "perturbar", "seleccion", "analisis"))
    p.add_argument("--procesos", type=int, default=12)
    p.add_argument("--conjuntos", nargs="+", default=list(CONJUNTOS), choices=list(TODOS),
                   help="localizar / perturbar solo estos conjuntos")
    a = p.parse_args()
    for parte in a.partes:
        if parte == "datos":
            datos(a.procesos, a.conjuntos)
        elif parte == "localizar":
            localizar(a.procesos, a.conjuntos)
        elif parte == "perturbar":
            for nombre in a.conjuntos:
                perturbar(nombre)
        elif parte == "seleccion":
            seleccion()
        else:
            analisis()


if __name__ == "__main__":
    main()
