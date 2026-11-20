"""
Inferencia de punta a punta del modelo final (resultados/modelo_final_p3.md): imagenes nuevas
en ADU + geometria calibrada del espejo -> CSV de detecciones 3D, sin tablas precalculadas ni GT.

    A45 (congelada) -> volumen V y detecciones reales
    P2 (cabeza de reflejos, conf >= 0.4) + detector clasico (DoG + gaussiana, r = 2, snr >= 4.5)
        -> exclusion de 2 px de las detecciones de A45 -> union desduplicada (r_dup de la semilla)
    P3 epipolar fijo (pi = 1, parametros documentados, sin checkpoint) -> V'
    postproc de A45 sin cambios -> x_px, y_px, z_nm, conf

Modos (--modo):
    fijo       modelo final (por defecto)
    a45        A45 sola (reproduce infer.py / evaluate.py de A45)
    entrenado  P3.0 con su checkpoint (--p3-checkpoint; solo comparacion experimental)

Entradas:
    .npy   (N, H, W), (H, W) o (N, 1, H, W) en ADU; video_id = indice, frame = 0
    .tif   (T, H, W) o (H, W) (infer.leer_entradas: video_id del nombre, frame = indice)
    carpetas de .tif o de pregenerar.py / generar_espejo.py (imagenes.npy + muestras.csv)
Geometria (obligatoria: A45 y P2 usan el canal de distancia al espejo), por prioridad:
    --beta --phi --p0 X Y          la misma para todas las imagenes
    --geometria CSV                1 fila (todas) o 1 fila por imagen de la unica entrada; columnas
                                   espejo_angulo_eje_deg, espejo_orientacion_deg, espejo_punto_x_px,
                                   espejo_punto_y_px (o beta, phi, p0x, p0y)
    la de la entrada               muestras.csv (pregenerar) o config.json del simulador junto al .tif
Camara (ADU -> e-): --camara config.json del simulador; si no, la junto a la entrada; si no, la
de entrenamiento (con aviso).

    PY=~/miniforge3/envs/tesis/bin/python
    LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY localizacion/infer_p3.py \\
        imagen.tif --beta 45 --phi 0 --p0 10 48 --salida pred.csv [--semilla 0] [--dispositivo cpu]

-> <salida>.csv (entrada, video_id, frame, x_px, y_px, z_nm, conf) y <salida>.yaml (modo,
checkpoints con sha256, parametros, geometria, camara, dispositivo, avisos)
"""
import argparse
import hashlib
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import p3_precalcular as pre  # noqa: E402  (excluir, union y parametros fijos de los candidatos)
from config import guardar_yaml  # noqa: E402
from data.simulacion import sim, COLUMNAS_GEOMETRIA  # noqa: E402
from infer import leer_entradas, camara_de, predecir, batch_por_defecto  # noqa: E402
from models.p3 import P3Epipolar  # noqa: E402
from postproc import detectar, detectar_reflejos  # noqa: E402
from utils import cargar_modelo, elegir_dispositivo, rejilla_de  # noqa: E402

CHECKPOINTS = {s: dict(a45=pre.A45[s] / "mejor.pt", p2=pre.P2[s] / "mejor_reales.pt") for s in (0, 1)}
P3_ENTRENADO = {0: RAIZ / "localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903/p3.pt",
                1: RAIZ / "localizacion/corridas/p3_a45_s1_lam0.1_i0_20261120-023623/p3.pt"}
LOTE_P3 = 8                         # el de las evaluaciones de P3 (mismo resultado numerico)
COLUMNAS_SALIDA = ["entrada", "video_id", "frame", "x_px", "y_px", "z_nm", "conf"]
ALIAS_GEO = {"beta": "espejo_angulo_eje_deg", "phi": "espejo_orientacion_deg", "p0x": "espejo_punto_x_px",
             "p0y": "espejo_punto_y_px"}
BETA_ENTRENAMIENTO = 45.0


def _clasico():
    if "tracking_reflejos_mod" not in sys.modules:
        spec = importlib.util.spec_from_file_location("tracking_reflejos_mod", RAIZ / "tracking" / "reflejos.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["tracking_reflejos_mod"] = mod
    return sys.modules["tracking_reflejos_mod"]


def _sha(r):
    h = hashlib.sha256()
    with open(r, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# entradas, geometria y camara
# ----------------------------------------------------------------------------

def leer(rutas, camara=None):
    """Entradas como infer.leer_entradas, mas .npy. config_sim = --camara si se da."""
    entradas, resto = [], []
    for r in map(Path, rutas):
        if r.suffix.lower() == ".npy":
            a = np.load(r)
            if a.ndim == 2:
                a = a[None]
            elif a.ndim == 4 and a.shape[1] == 1:
                a = a[:, 0]
            if a.ndim != 3:
                raise ValueError(f"{r}: se espera (N, H, W), (H, W) o (N, 1, H, W) en ADU (forma {a.shape})")
            entradas.append(dict(nombre=r.name, imagenes=a, video_id=np.arange(len(a)), frame=np.zeros(len(a), int),
                                 config_sim=None, geometria=None))
        else:
            resto.append(r)
    if resto:
        entradas += leer_entradas(resto)
    for e in entradas:
        if camara is not None:
            e["config_sim"] = Path(camara)
        im = np.asarray(e["imagenes"])
        if im.ndim != 3 or 0 in im.shape:
            raise ValueError(f"{e['nombre']}: imagenes vacias o con forma invalida {im.shape}")
        if not np.isfinite(im).all():
            raise ValueError(f"{e['nombre']}: la imagen tiene valores no finitos")
    return entradas


def geometria_de(e, args):
    """DataFrame (T, COLUMNAS_GEOMETRIA) de la entrada, validado."""
    T = len(e["imagenes"])
    if args.beta is not None or args.phi is not None or args.p0 is not None:
        if args.beta is None or args.phi is None or args.p0 is None:
            raise ValueError("--beta, --phi y --p0 van juntos")
        g = pd.DataFrame([[args.beta, args.phi, *args.p0]] * T, columns=COLUMNAS_GEOMETRIA)
    elif args.geometria is not None:
        g = pd.read_csv(args.geometria).rename(columns=ALIAS_GEO)
        falta = [c for c in COLUMNAS_GEOMETRIA if c not in g]
        if falta:
            raise ValueError(f"{args.geometria}: faltan columnas {falta}")
        g = g[COLUMNAS_GEOMETRIA]
        if len(g) == 1:
            g = pd.concat([g] * T, ignore_index=True)
        elif len(g) != T:
            raise ValueError(f"{args.geometria}: {len(g)} filas para {T} imagenes de {e['nombre']} (se espera 1 o {T})")
    elif e.get("geometria") is not None:
        g = e["geometria"]
    else:
        raise ValueError(f"{e['nombre']}: falta la geometria del espejo (--beta --phi --p0 o --geometria)")
    g = g.reset_index(drop=True).astype(float)
    validar_geometria(g, e["nombre"])
    return g


def validar_geometria(g, nombre=""):
    v = g[COLUMNAS_GEOMETRIA].to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError(f"{nombre}: geometria con valores no finitos")
    b = v[:, 0]
    if (np.abs(b) >= 90).any():                   # convencion de geometria_espejo.py: beta en (-90, 90)
        raise ValueError(f"{nombre}: beta (angulo del espejo con el eje optico) fuera de (-90, 90): "
                         f"{np.unique(b[np.abs(b) >= 90])}")
    return True


# ----------------------------------------------------------------------------
# sistema e inferencia
# ----------------------------------------------------------------------------

def cargar_sistema(semilla, modo, dev, p3_checkpoint=None):
    S = dict(semilla=semilla, modo=modo, dev=dev)
    S["a45"], S["cfg_a45"], _ = cargar_modelo(CHECKPOINTS[semilla]["a45"], dev)
    S["rutas"] = {"a45": CHECKPOINTS[semilla]["a45"]}
    if modo != "a45":
        S["p2"], S["cfg_p2"], _ = cargar_modelo(CHECKPOINTS[semilla]["p2"], dev)
        S["rutas"]["p2"] = CHECKPOINTS[semilla]["p2"]
    if modo == "entrenado":
        S["rutas"]["p3"] = Path(p3_checkpoint or P3_ENTRENADO[semilla])
    return S


def _p3(S, rej, px):
    m = P3Epipolar(rej.z_planos, px, escala=rej.escala).to(S["dev"]).eval()
    if S["modo"] == "entrenado":
        ck = torch.load(S["rutas"]["p3"], map_location=S["dev"], weights_only=False)
        assert ck["config"]["semilla"] == S["semilla"], "checkpoint de P3 de otra semilla"
        m.load_state_dict(ck["modelo"])
    else:
        m.pi_fijo = 1.0                                     # fusion fija: no usa alfa, gama, g ni el MLP
    return m


def manchas_clasicas(imgs, cs, procesos=1):
    """Manchas del detector clasico (como p3_precalcular: k = 3, r = 2 en e-; el corte snr >= 4.5
    se aplica en la union). DataFrame con video_id = indice local."""
    refl = _clasico()
    def una(i):
        e = sim.adu_a_electrones(np.asarray(imgs[i]), cs)
        return pd.DataFrame(refl.detectar_manchas(e, k=3.0, r=pre.R_DET)).assign(video_id=i)
    if procesos > 1 and len(imgs) > 1:
        from multiprocessing import get_context
        global _MANCHAS
        _MANCHAS = una
        with get_context("fork").Pool(procesos) as pool:
            partes = pool.map(_una_mancha, range(len(imgs)), chunksize=8)
    else:
        partes = [una(i) for i in range(len(imgs))]
    return pd.concat(partes, ignore_index=True)


def _una_mancha(i):
    return _MANCHAS(i)


def union(det, rf, mc, px, r_dup):
    """Candidatos sin GT: p3_precalcular.union (mismos filtros, exclusion y desduplicacion), que
    ademas admite que no quede ningun candidato (imagenes sin reflejos o vacias)."""
    import p2_union_detectores as pud
    p2 = pre.excluir(rf[rf.conf >= pre.UMBRAL_P2].reset_index(drop=True), det)
    cl = pre.excluir(mc[mc.snr >= pre.K_DET].reset_index(drop=True), det)
    u = pud.unir(p2, cl, px, r_dup)
    if len(u) == 0:
        return pd.DataFrame({"video_id": np.zeros(0, int), "x_px": [], "y_px": [], "snr": [], "origen_id": np.zeros(0, int)})
    u = u.assign(origen_id=u.origen.map({"ambos": 0, "p2": 0, "clasico": 1}).astype(int))
    return u.sort_values("video_id", kind="stable", ignore_index=True)


def _candidatos(u, ids_locales, dev):
    """Tensores (B, J) de candidatos (como p3_datos.ConjuntoP3.lote)."""
    B = len(ids_locales)
    vid = u.video_id.to_numpy()
    partes = [u.iloc[np.searchsorted(vid, v, "left"):np.searchsorted(vid, v, "right")] for v in ids_locales]
    J = max(1, max(len(p) for p in partes))
    C = {k: np.zeros((B, J), np.float32) for k in ("x_px", "y_px", "calidad")}
    C["origen"] = np.zeros((B, J), np.int64)
    C["valido"] = np.zeros((B, J), bool)
    for i, p in enumerate(partes):
        n = len(p)
        C["x_px"][i, :n], C["y_px"][i, :n] = p.x_px, p.y_px
        C["calidad"][i, :n], C["origen"][i, :n], C["valido"][i, :n] = p.snr, p.origen_id, True
    return {k: torch.from_numpy(v).to(dev) for k, v in C.items()}


@torch.no_grad()
def inferir(S, imgs, geo, cs, batch=None, procesos=1, amp="fp16"):
    """Detecciones (t = indice local de la imagen, x_px, y_px, z_nm, conf) de imagenes (T, H, W) en
    ADU con su geometria (T filas). Bloques alineados con los lotes de las redes (batch) y de P3
    (8), como en las evaluaciones: mismo resultado numerico."""
    dev = S["dev"]
    imgs = np.asarray(imgs)
    T, H, W = imgs.shape
    cfa = S["cfg_a45"]
    rej = rejilla_de(cfa, H, W)
    px = cs.pixel_nm
    batch = batch or batch_por_defecto(H, W)
    if S["modo"] != "a45":
        rejp = rejilla_de(S["cfg_p2"], H, W)
        m3 = _p3(S, rej, px)
        man = manchas_clasicas(imgs, cs, procesos)
        man = man.sort_values("video_id", kind="stable", ignore_index=True)
    bloque = batch * LOTE_P3 // math.gcd(batch, LOTE_P3)
    salida = []
    for c0 in range(0, T, bloque):
        c1 = min(c0 + bloque, T)
        Vs, dets, rfs = [], [], []
        for i0 in range(c0, c1, batch):
            g = geo.iloc[i0:min(i0 + batch, c1)].reset_index(drop=True)
            x = imgs[i0:min(i0 + batch, c1)]
            V = predecir(S["a45"], x, cfa, cs, dev, amp, g)
            d = detectar(V, rej, cfa.postproc)
            d["b"] += i0
            dets.append(d)
            if S["modo"] == "a45":
                continue
            Vs.append(V)
            _, Q = predecir(S["p2"], x, S["cfg_p2"], cs, dev, amp, g, reflejos=True)
            r = detectar_reflejos(Q, rejp, S["cfg_p2"].postproc)
            r["b"] += i0
            rfs.append(r)
        det = pd.concat(dets, ignore_index=True).rename(columns={"b": "video_id"})
        if S["modo"] == "a45":
            salida.append(det.rename(columns={"video_id": "t"}))
            continue
        rf = pd.concat(rfs, ignore_index=True).rename(columns={"b": "video_id"})
        mc = man[(man.video_id >= c0) & (man.video_id < c1)].reset_index(drop=True)
        u = union(det, rf, mc, px, pre.R_DUP[S["semilla"]])
        V = torch.cat(Vs)
        for j0 in range(0, c1 - c0, LOTE_P3):
            ids = np.arange(c0 + j0, min(c0 + j0 + LOTE_P3, c1))
            g = geo.iloc[ids]
            gt_ = {"beta": g.espejo_angulo_eje_deg, "phi": g.espejo_orientacion_deg,
                   "p0x": g.espejo_punto_x_px, "p0y": g.espejo_punto_y_px}
            gt_ = {k: torch.as_tensor(np.array(v.to_numpy(), np.float64), dtype=torch.float32, device=dev) for k, v in gt_.items()}
            Vp = m3(V[j0:j0 + len(ids)], gt_, _candidatos(u, ids, dev), rej.s)
            d = detectar(Vp, rej, cfa.postproc)
            d["t"] = ids[d.pop("b").to_numpy()]
            salida.append(d)
    cols = ["t", "x_px", "y_px", "z_nm", "conf"]
    if not salida:
        return pd.DataFrame(columns=cols)
    return pd.concat(salida, ignore_index=True)[cols]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("entradas", nargs="+", help=".npy, .tif, carpetas de .tif o de pregenerar.py")
    p.add_argument("--salida", default="predicciones_p3.csv")
    p.add_argument("--modo", default="fijo", choices=("fijo", "a45", "entrenado"))
    p.add_argument("--semilla", type=int, default=0, choices=(0, 1), help="par A45 / P2 (y r_dup) de la semilla")
    p.add_argument("--p3-checkpoint", default=None, help="solo --modo entrenado (por defecto el de la semilla)")
    p.add_argument("--beta", type=float, default=None, help="angulo del espejo con el eje optico [grados]")
    p.add_argument("--phi", type=float, default=None, help="orientacion de la normal del espejo en la imagen [grados]")
    p.add_argument("--p0", type=float, nargs=2, default=None, metavar=("X", "Y"), help="punto de la linea espejo/plano focal [px]")
    p.add_argument("--geometria", default=None, help="CSV de geometria (1 fila o 1 por imagen)")
    p.add_argument("--camara", default=None, help="config.json del simulador con la camara (ganancia, offset)")
    p.add_argument("--dispositivo", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--amp", default="fp16", choices=("fp16", "no"), help="fp16 solo en GPU (en CPU es fp32)")
    p.add_argument("--batch", type=int, default=None, help="imagenes por lote de las redes (por defecto el de infer.py)")
    p.add_argument("--procesos", type=int, default=1, help="procesos del detector clasico")
    args = p.parse_args(argv)
    if args.p3_checkpoint and args.modo != "entrenado":
        p.error("--p3-checkpoint solo con --modo entrenado")

    t0 = time.time()
    avisos = []
    def avisar(m):
        avisos.append(m)
        print(m, flush=True)
    dev = elegir_dispositivo(args.dispositivo)
    S = cargar_sistema(args.semilla, args.modo, dev, args.p3_checkpoint)
    entradas = leer(args.entradas, args.camara)
    tablas, geos = [], []
    for e in entradas:
        geo = geometria_de(e, args)
        if (np.abs(geo.espejo_angulo_eje_deg - BETA_ENTRENAMIENTO) > 0.5).any():
            avisar(f"aviso: {e['nombre']}: beta distinto de {BETA_ENTRENAMIENTO:g} grados (A45 se entreno con beta fijo; "
                   "resultado no validado)")
        cs = camara_de(e, S["cfg_a45"], avisar)
        if e["config_sim"] is None or not Path(e["config_sim"]).exists():
            avisar(f"aviso: {e['nombre']}: sin config de camara; se usa la de entrenamiento")
        d = inferir(S, e["imagenes"], geo, cs, args.batch, args.procesos, args.amp)
        t = d.pop("t").to_numpy().astype(int)
        d.insert(0, "frame", np.asarray(e["frame"])[t])
        d.insert(0, "video_id", np.asarray(e["video_id"])[t])
        d.insert(0, "entrada", e["nombre"])
        tablas.append(d)
        geos.append(dict(entrada=e["nombre"], n_imagenes=len(e["imagenes"]),
                         **{c: sorted(set(np.round(geo[c], 6).tolist()))[:5] for c in COLUMNAS_GEOMETRIA}))
        print(f"{e['nombre']}: {len(e['imagenes'])} imagenes, {len(d)} detecciones", flush=True)
    pred = pd.concat(tablas, ignore_index=True)[COLUMNAS_SALIDA]
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(salida, index=False)
    p3p = None
    if args.modo != "a45":
        m = P3Epipolar([0.0], 1.0)
        p3p = dict(pi=1.0 if args.modo == "fijo" else "aprendida", K=m.K, sigma_s_nm=m.sig_s.tolist(), sigma_t_nm=m.sig_t.tolist(),
                   eps0=m.eps0, delta_nm=m.delta, umbral_p2=pre.UMBRAL_P2, clasico=dict(r=pre.R_DET, snr_min=pre.K_DET),
                   exclusion_px=pre.EXCLUSION_PX, r_dup_nm=pre.R_DUP[args.semilla])
    guardar_yaml(dict(modo=args.modo, semilla=args.semilla, dispositivo=str(dev), amp=args.amp,
                      checkpoints={k: dict(ruta=str(v), sha256=_sha(v)) for k, v in S["rutas"].items()},
                      p3=p3p, entradas=[str(r) for r in args.entradas], geometria=geos,
                      camara=args.camara, avisos=avisos, n_detecciones=len(pred), tiempo_s=round(time.time() - t0, 1)),
                 salida.with_suffix(".yaml"))
    print(f"{len(pred)} detecciones -> {salida} ({time.time() - t0:.0f} s)")
    return pred


if __name__ == "__main__":
    main()
