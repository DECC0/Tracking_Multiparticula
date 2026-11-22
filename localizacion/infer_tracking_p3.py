"""
Tracking 3D de punta a punta: secuencias temporales en ADU + geometria del
espejo -> localizacion por cuadro con el modelo final (P3 fijo,
infer_p3.inferir sin cambios) y/o A45 sola -> enlace temporal con
tracking_3d.rastrear (el mismo algoritmo y los mismos parametros para todos
los modelos) -> trayectorias (x(t), y(t), z(t)). Sin GT.

Entradas (cada una da una o varias secuencias; nombre = secuencia):
    video.tif              TIFF multipagina (T, H, W) = 1 secuencia, cuadro = pagina
    carpeta/ de .tif       todos de 1 pagina: 1 secuencia con los cuadros en orden de nombre
                           (orden natural: f2 antes que f10); todos multipagina: 1 secuencia por archivo
    arreglo.npy            (T, H, W) = 1 secuencia; (N, T, H, W) = N secuencias
    carpeta/secuencias.npy (N, T, H, W) + muestras.csv (geometria por secuencia) + config_simulador.json
                           (camara y dt): los datos temporales de figuras/tracking_p3.py
Una carpeta con imagenes.npy (pregenerar.py / generar_espejo.py) son imagenes
INDEPENDIENTES y se rechaza: no son una secuencia temporal.

Geometria (obligatoria; la misma en todos los cuadros de una secuencia, el espejo no se mueve):
    --beta --phi --p0 X Y      para todas las secuencias
    --geometria CSV            1 fila (todas) o columna "secuencia" con 1 fila por secuencia; columnas
                               espejo_angulo_eje_deg, espejo_orientacion_deg, espejo_punto_x_px,
                               espejo_punto_y_px (o beta, phi, p0x, p0y)
    la de la entrada           muestras.csv o config.json del simulador junto al .tif
Camara: --camara config.json; si no, la junto a la entrada; si no, la de entrenamiento (con aviso).
Intervalo entre cuadros: --dt-s; si no, dt_s del config del simulador; si no, finterval del TIFF
ImageJ; si no se conoce, time_s queda vacio y el paso del enlace se da con --paso-nm.

Enlace (tracking_3d.ParametrosTracking): --sigma-loc-nm SX SY SZ, --paso-nm o --D-um2-s (con dt),
--r-chi, --max-gap, --movimiento browniano|velocidad_constante, --n-velocidad, --largo-min,
--conf-min, --max-desp-xy-nm, --max-desp-z-nm.

Modo de tracking (--modo-tracking):
    multi   (por defecto) el tracking de multiples particulas de tracking_3d.py, sin cambios
    single  UNA particula: tracking_single.py (asociacion global por Viterbi + forward-backward,
            como mucho una posicion por cuadro, un unico track_id por secuencia y huecos en los
            cuadros sin evidencia suficiente). Comparte --sigma-loc-nm, --paso-nm / --D-um2-s y
            --max-gap (por defecto 30 en single); propios: --umbral-posterior,
            --radio-ambiguedad-nm, --r-chi-xy, --p-det, --z-rango-nm, --roi X Y R (px, cuadro 0:
            que particula seguir, no una trayectoria), --sin-z, --sin-brillo, --sin-espejo,
            --sigma-t-espejo-nm, --eps-reflejo. La evidencia del espejo usa las manchas del
            detector clasico (infer_p3.manchas_clasicas, las mismas para A45 y P3) y solo phi;
            con --detecciones-de se leen de manchas.csv de esa carpeta (o --manchas CSV).
    single-object  UNA estructura luminosa que puede dar varias detecciones cercanas
            (tracking_objeto.py): la asociacion del modo single con radio_ambiguedad = --r-grupo-px
            (5 px) y el centro de luz de la imagen (seguimiento_clasico.centroide, --r-luz-px 6) sembrado
            en el grupo de detecciones; reporta el centro de luz (no la posicion fisica del emisor),
            cuantas detecciones agrupa, huecos si la region es ambigua o solapa el reflejo, y la z solo
            como diagnostico (la de la deteccion elegida y el rango del grupo) mas la z triangulada
            PROVISIONAL. Necesita las imagenes: las de la entrada o, con --detecciones-de, --imagenes TIF.

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py video.tif --beta 45 --phi 0 --p0 10 48 \\
        --dt-s 0.1 --D-um2-s 0.2 --modelos p3 a45 --salida tracking_salida/
    # re-enlazar detecciones ya calculadas con otros parametros (sin redes):
    $PY localizacion/infer_tracking_p3.py --detecciones-de tracking_salida/ --max-gap 2 --salida otra/

-> <salida>/detecciones_<m>.csv  (todas las detecciones: det_id, secuencia, frame, x_px, y_px,
                                  z_nm, conf, track_id; -1 = no enlazada)
   <salida>/tracks_<m>.csv       (track_id, frame, time_s, x_um, y_um, z_um, conf, modelo, secuencia,
                                  det_id, x_px, y_px, z_nm)
   <salida>/tracks_resumen_<m>.csv y <salida>/tracking.yaml (parametros, checkpoints con sha256,
                                  geometria, camara, dt, avisos)
   con m = p3 (modelo final, columna modelo = p3_fijo) o a45.
   En modo single, ademas: detecciones_<m>.csv con posterior (probabilidad de ser el emisor) y
   espejo_a / espejo_b (rasgos del espejo), cuadros_single_<m>.csv (una fila por cuadro: estado
   aceptado | ambiguo | sin_asignar | sin_detecciones, la deteccion del camino y su posterior),
   manchas.csv y el diagnostico por secuencia en tracking.yaml (single).
   En modo single-object: cuadros_objeto_<m>.csv (una fila por cuadro: estado, centro de luz x_px, y_px,
   n_grupo, det_ids, z de diagnostico, z triangulada provisional), detecciones_<m>.csv con grupo_objeto,
   y tracks_<m>.csv con los centros de luz (z_um vacia: la z no se promedia).
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import yaml

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
from tracking_3d import ParametrosTracking, paso_desde_D, rastrear_tabla, tabla_tracks, resumen_tracks, MOVIMIENTOS  # noqa: E402

MAX_GAP_SINGLE = 30

MODELOS = {"p3": dict(modo="fijo", etiqueta="p3_fijo"), "a45": dict(modo="a45", etiqueta="a45")}
COLUMNAS_DET = ["det_id", "secuencia", "frame", "x_px", "y_px", "z_nm", "conf"]
ALIAS_GEO = {"beta": "espejo_angulo_eje_deg", "phi": "espejo_orientacion_deg", "p0x": "espejo_punto_x_px",
             "p0y": "espejo_punto_y_px"}
COLUMNAS_GEOMETRIA = ["espejo_angulo_eje_deg", "espejo_orientacion_deg", "espejo_punto_x_px", "espejo_punto_y_px"]
COLUMNAS_MANCHAS = ["secuencia", "frame", "x_px", "y_px", "amplitud", "sigma_px", "fondo", "fotones", "snr"]


# ----------------------------------------------------------------------------
# lectura de secuencias (sin redes)
# ----------------------------------------------------------------------------

def _natural(p):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


def _dt_tif(ruta):
    try:
        with tifffile.TiffFile(ruta) as f:
            m = f.imagej_metadata or {}
        v = m.get("finterval")
        return float(v) if v else None
    except Exception:
        return None


def _config_sim(ruta):
    """(ruta del config del simulador o None, su dt_s o None, su geometria (1 fila) o None)."""
    if ruta is None or not Path(ruta).exists():
        return None, None, None
    import json
    d = json.loads(Path(ruta).read_text())
    d = d.get("config", d)                              # simulador.guardar_config: {"convencion_z", "config": {...}}
    geo = None
    if d.get("usar_espejo"):
        geo = [d["angulo_espejo_eje_deg"], d["orientacion_espejo_deg"], *d["espejo_punto_px"]]
    return Path(ruta), d.get("dt_s"), geo


def _secuencia(nombre, imgs, config_sim=None, geometria=None, dt_s=None):
    imgs = np.asarray(imgs)
    if imgs.ndim == 2:
        imgs = imgs[None]
    if imgs.ndim != 3 or 0 in imgs.shape:
        raise ValueError(f"{nombre}: se espera una secuencia (T, H, W) (forma {imgs.shape})")
    if not np.isfinite(imgs).all():
        raise ValueError(f"{nombre}: la imagen tiene valores no finitos")
    return dict(nombre=nombre, imagenes=imgs, frame=np.arange(len(imgs)), config_sim=config_sim,
                geometria=geometria, dt_s=dt_s)


def leer_secuencias(rutas):
    """Lista de secuencias: dicts con nombre, imagenes (T, H, W) ADU, frame (T,), config_sim,
    geometria (lista de 4 o None) y dt_s (o None)."""
    out = []
    for r in map(Path, rutas):
        if r.is_dir() and (r / "secuencias.npy").exists():
            a = np.load(r / "secuencias.npy", mmap_mode="r")
            if a.ndim != 4:
                raise ValueError(f"{r}/secuencias.npy: se espera (N, T, H, W) (forma {a.shape})")
            cfg, dt, geo0 = _config_sim(r / "config_simulador.json")
            m = pd.read_csv(r / "muestras.csv") if (r / "muestras.csv").exists() else None
            for i in range(len(a)):
                geo = (m.loc[m.video_id == i, COLUMNAS_GEOMETRIA].iloc[0].tolist()
                       if m is not None and set(COLUMNAS_GEOMETRIA) <= set(m) else geo0)
                out.append(_secuencia(f"{r.name}/v{i:03d}", a[i], cfg, geo, dt))
        elif r.is_dir() and (r / "imagenes.npy").exists():
            raise ValueError(f"{r}: imagenes.npy de pregenerar.py / generar_espejo.py son imagenes independientes, "
                             "no una secuencia temporal (usar infer_p3.py)")
        elif r.is_dir():
            tifs = sorted(list(r.glob("*.tif")) + list(r.glob("*.tiff")), key=_natural)
            if not tifs:
                raise FileNotFoundError(f"{r}: no hay .tif ni secuencias.npy")
            paginas = []
            for t in tifs:
                with tifffile.TiffFile(t) as f:
                    paginas.append(len(f.pages))
            cfg, dt, geo = _config_sim(r / "config.json")
            if all(p == 1 for p in paginas):
                imgs = np.stack([tifffile.imread(t) for t in tifs])
                out.append(_secuencia(r.name, imgs, cfg, geo, dt if dt is not None else _dt_tif(tifs[0])))
            elif all(p > 1 for p in paginas):
                out += [_secuencia(t.name, tifffile.imread(t), cfg, geo, dt if dt is not None else _dt_tif(t)) for t in tifs]
            else:
                raise ValueError(f"{r}: mezcla de .tif de una pagina y multipagina (ambiguo: separarlos)")
        elif r.suffix.lower() in (".tif", ".tiff"):
            cfg, dt, geo = _config_sim(r.parent / "config.json")
            out.append(_secuencia(r.name, tifffile.imread(r), cfg, geo, dt if dt is not None else _dt_tif(r)))
        elif r.suffix.lower() == ".npy":
            a = np.load(r, mmap_mode="r")
            if a.ndim in (2, 3):
                out.append(_secuencia(r.name, a))
            elif a.ndim == 4:
                out += [_secuencia(f"{r.name}/v{i:03d}", a[i]) for i in range(len(a))]
            else:
                raise ValueError(f"{r}: se espera (T, H, W) o (N, T, H, W) (forma {a.shape})")
        else:
            raise ValueError(f"entrada no reconocida (.tif, .npy o carpeta): {r}")
    nombres = [s["nombre"] for s in out]
    if len(set(nombres)) != len(nombres):
        raise ValueError("nombres de secuencia repetidos: renombrar las entradas")
    return out


def geometria_secuencia(s, beta=None, phi=None, p0=None, geometria=None):
    """DataFrame (T, COLUMNAS_GEOMETRIA) constante de la secuencia s, validado."""
    from infer_p3 import validar_geometria
    T = len(s["imagenes"])
    if beta is not None or phi is not None or p0 is not None:
        if beta is None or phi is None or p0 is None:
            raise ValueError("--beta, --phi y --p0 van juntos")
        fila = [beta, phi, *p0]
    elif geometria is not None:
        g = pd.read_csv(geometria).rename(columns=ALIAS_GEO)
        falta = [c for c in COLUMNAS_GEOMETRIA if c not in g]
        if falta:
            raise ValueError(f"{geometria}: faltan columnas {falta}")
        if "secuencia" in g:
            g = g[g.secuencia.astype(str) == s["nombre"]]
            if len(g) != 1:
                raise ValueError(f"{geometria}: se espera 1 fila para la secuencia {s['nombre']} ({len(g)})")
        elif len(g) != 1:
            raise ValueError(f"{geometria}: sin columna secuencia se espera 1 fila ({len(g)})")
        fila = g[COLUMNAS_GEOMETRIA].iloc[0].tolist()
    elif s.get("geometria") is not None:
        fila = list(s["geometria"])
    else:
        raise ValueError(f"{s['nombre']}: falta la geometria del espejo (--beta --phi --p0 o --geometria)")
    geo = pd.DataFrame([fila] * T, columns=COLUMNAS_GEOMETRIA).astype(float)
    validar_geometria(geo, s["nombre"])
    return geo


# ----------------------------------------------------------------------------
# localizacion y enlace
# ----------------------------------------------------------------------------

def localizar(secuencias, modelos, semilla=0, dispositivo="auto", camara=None, geo_kw=None, batch=None, procesos=1,
              amp="fp16", avisar=print, con_manchas=False):
    """{modelo: DataFrame COLUMNAS_DET} con infer_p3.inferir por secuencia, y la metadata. Con
    con_manchas, tambien las manchas del detector clasico de cada cuadro (infer_p3.manchas_clasicas:
    secuencia, frame, x_px, y_px, ..., fotones, snr), que usa el modo single como evidencia del espejo."""
    import infer_p3 as ip3
    from infer import camara_de
    from utils import elegir_dispositivo
    dev = elegir_dispositivo(dispositivo)
    modos = [MODELOS[m]["modo"] for m in modelos]
    S = ip3.cargar_sistema(semilla, "fijo" if "fijo" in modos else "a45", dev)
    tablas = {m: [] for m in modelos}
    manchas = []
    meta_sec, px = [], set()
    for s in secuencias:
        geo = geometria_secuencia(s, **(geo_kw or {}))
        if (np.abs(geo.espejo_angulo_eje_deg - ip3.BETA_ENTRENAMIENTO) > 0.5).any():
            avisar(f"aviso: {s['nombre']}: beta distinto de {ip3.BETA_ENTRENAMIENTO:g} grados (A45 se entreno con "
                   "beta fijo; resultado no validado)")
        e = dict(nombre=s["nombre"], config_sim=Path(camara) if camara else s["config_sim"])
        if e["config_sim"] is None or not Path(e["config_sim"]).exists():
            avisar(f"aviso: {s['nombre']}: sin config de camara; se usa la de entrenamiento")
            e["config_sim"] = None
        cs = camara_de(e, S["cfg_a45"], avisar)
        px.add(float(cs.pixel_nm))
        for m in modelos:
            d = ip3.inferir(dict(S, modo=MODELOS[m]["modo"]), s["imagenes"], geo, cs, batch, procesos, amp)
            t = d.pop("t").to_numpy().astype(int)
            d.insert(0, "frame", s["frame"][t])
            d.insert(0, "secuencia", s["nombre"])
            tablas[m].append(d)
        if con_manchas:
            mc = ip3.manchas_clasicas(s["imagenes"], cs, procesos)
            mc.insert(0, "frame", s["frame"][mc.pop("video_id").to_numpy().astype(int)])
            mc.insert(0, "secuencia", s["nombre"])
            manchas.append(mc)
        meta_sec.append(dict(secuencia=s["nombre"], n_cuadros=int(len(s["imagenes"])), H=int(s["imagenes"].shape[1]),
                             W=int(s["imagenes"].shape[2]), dt_s=s.get("dt_s"),
                             camara=str(e["config_sim"]) if e["config_sim"] else "entrenamiento",
                             **{c: float(geo[c].iloc[0]) for c in COLUMNAS_GEOMETRIA}))
        print(f"{s['nombre']}: {len(s['imagenes'])} cuadros, " +
              ", ".join(f"{m} {len(tablas[m][-1])} det" for m in modelos), flush=True)
    if len(px) > 1:
        raise ValueError(f"secuencias con pixel distinto {sorted(px)}: procesarlas por separado")
    det = {}
    for m in modelos:
        d = pd.concat(tablas[m], ignore_index=True) if tablas[m] else pd.DataFrame(columns=COLUMNAS_DET[1:])
        d.insert(0, "det_id", np.arange(len(d)))
        det[m] = d[COLUMNAS_DET]
    p3p = None
    if "p3" in modelos:
        from models.p3 import P3Epipolar
        pre = ip3.pre
        m3 = P3Epipolar([0.0], 1.0)
        p3p = dict(pi=1.0, K=m3.K, sigma_s_nm=m3.sig_s.tolist(), sigma_t_nm=m3.sig_t.tolist(), eps0=m3.eps0,
                   delta_nm=m3.delta, umbral_p2=pre.UMBRAL_P2, clasico=dict(r=pre.R_DET, snr_min=pre.K_DET),
                   exclusion_px=pre.EXCLUSION_PX, r_dup_nm=pre.R_DUP[semilla])
    meta = dict(semilla=semilla, dispositivo=str(dev), amp=amp, pixel_nm=px.pop() if px else None,
                checkpoints={k: dict(ruta=str(v), sha256=ip3._sha(v)) for k, v in S["rutas"].items()},
                p3=p3p, secuencias=meta_sec)
    if con_manchas:
        return det, meta, (pd.concat(manchas, ignore_index=True) if manchas else pd.DataFrame(columns=COLUMNAS_MANCHAS))
    return det, meta


def enlazar_modelos(det, params, pixel_nm, dt_s):
    """{m: (detecciones con track_id, tracks)}, el mismo enlace para todos los modelos."""
    out = {}
    for m, d in det.items():
        d = d.copy()
        d["track_id"] = rastrear_tabla(d, params, pixel_nm).to_numpy()
        out[m] = (d, tabla_tracks(d, pixel_nm, dt_s, MODELOS[m]["etiqueta"]))
    return out


def enlazar_single(det, params, pixel_nm, dt_s, meta, manchas=None, roi=None):
    """{m: (detecciones con track_id y posterior, tracks, cuadros)} y {m: diag por secuencia}:
    tracking_single.rastrear_single_tabla, el mismo para todos los modelos (y las mismas manchas)."""
    import tracking_single as ts
    sec = meta["secuencias"]
    n_cuadros = {s["secuencia"]: s["n_cuadros"] for s in sec}
    dims = {s["secuencia"]: (s["H"], s["W"]) for s in sec}
    phi = {s["secuencia"]: s["espejo_orientacion_deg"] for s in sec}
    out, diag = {}, {}
    for m, d in det.items():
        d2, cuadros, dg = ts.rastrear_single_tabla(d, params, pixel_nm, n_cuadros, dims, manchas, phi, roi)
        out[m] = (d2, tabla_tracks(d2, pixel_nm, dt_s, MODELOS[m]["etiqueta"]), cuadros)
        diag[m] = dg
    return out, diag


def enlazar_objeto(det, params, pixel_nm, dt_s, meta, imagenes_e, manchas, p_obj, roi=None):
    """{m: (detecciones con track_id y grupo_objeto, tracks de centros de luz, cuadros del objeto)}."""
    import tracking_objeto as to
    sec = meta["secuencias"]
    n_cuadros = {s["secuencia"]: s["n_cuadros"] for s in sec}
    dims = {s["secuencia"]: (s["H"], s["W"]) for s in sec}
    geo = {s["secuencia"]: dict(beta=s["espejo_angulo_eje_deg"], phi=s["espejo_orientacion_deg"],
                                p0=(s["espejo_punto_x_px"], s["espejo_punto_y_px"])) for s in sec}
    out, diag = {}, {}
    for m, d in det.items():
        d2, ob, dg = to.rastrear_objeto_tabla(d, params, p_obj, pixel_nm, n_cuadros, dims, imagenes_e, manchas, geo, roi)
        a = ob[ob.estado == "aceptado"]
        tr = pd.DataFrame(dict(track_id=0, frame=a.frame, time_s=a.frame * dt_s if dt_s is not None else np.nan,
                               x_um=a.x_px * pixel_nm / 1000.0, y_um=a.y_px * pixel_nm / 1000.0, z_um=np.nan,
                               conf=np.nan, modelo=MODELOS[m]["etiqueta"], secuencia=a.secuencia, det_id=-1,
                               x_px=a.x_px, y_px=a.y_px, z_nm=np.nan)).reset_index(drop=True)
        out[m] = (d2, tr, ob)
        diag[m] = dg
    return out, diag


def _git():
    try:
        r = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        sucio = subprocess.run(["git", "-C", str(RAIZ), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return r.stdout.strip() + ("+cambios" if sucio else "")
    except Exception:
        return None


def guardar(salida, enlazados, params, meta, manchas=None):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    for m, (d, tr, *resto) in enlazados.items():
        d.to_csv(salida / f"detecciones_{m}.csv", index=False)
        tr.to_csv(salida / f"tracks_{m}.csv", index=False)
        resumen_tracks(tr).to_csv(salida / f"tracks_resumen_{m}.csv", index=False)
        if resto:                                                   # modo single / single-object
            nombre = "cuadros_objeto" if "n_grupo" in resto[0] else "cuadros_single"
            resto[0].to_csv(salida / f"{nombre}_{m}.csv", index=False)
    if manchas is not None:
        manchas.to_csv(salida / "manchas.csv", index=False)
    meta = dict(meta, tracking=params.a_dict(), git=_git(),
                n=dict({m: dict(detecciones=len(d), enlazadas=int((d.track_id >= 0).sum()), pistas=int(tr.track_id.nunique()))
                        for m, (d, tr, *_) in enlazados.items()}))
    (salida / "tracking.yaml").write_text(yaml.safe_dump(_plano(meta), sort_keys=False, allow_unicode=True))


def _plano(x):
    if isinstance(x, dict):
        return {str(k): _plano(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plano(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, Path):
        return str(x)
    return x


def params_de_args(a, dt_s):
    if a.paso_nm is not None and a.D_um2_s is not None:
        raise ValueError("--paso-nm y --D-um2-s son excluyentes")
    if a.paso_nm is not None:
        paso = a.paso_nm
    elif a.D_um2_s is not None:
        if dt_s is None:
            raise ValueError("--D-um2-s necesita el intervalo entre cuadros (--dt-s o config del simulador)")
        paso = paso_desde_D(a.D_um2_s, dt_s)
    else:
        raise ValueError("falta el paso esperado entre cuadros: --D-um2-s (con dt) o --paso-nm")
    if getattr(a, "modo_tracking", "multi") in ("single", "single-object"):
        from tracking_single import ParametrosSingle
        d = ParametrosSingle()
        return ParametrosSingle(sigma_loc_nm=tuple(a.sigma_loc_nm), paso_nm=paso, r_chi_xy=a.r_chi_xy,
                                max_gap=MAX_GAP_SINGLE if a.max_gap is None else a.max_gap, p_det=a.p_det,
                                z_rango_nm=tuple(a.z_rango_nm) if a.z_rango_nm else d.z_rango_nm,
                                umbral_posterior=a.umbral_posterior, radio_ambiguedad_nm=a.radio_ambiguedad_nm,
                                usar_z=not a.sin_z, usar_brillo=not a.sin_brillo, usar_espejo=not a.sin_espejo,
                                sigma_t_espejo_nm=a.sigma_t_espejo_nm, eps_reflejo=a.eps_reflejo)
    return ParametrosTracking(sigma_loc_nm=tuple(a.sigma_loc_nm), paso_nm=paso, r_chi=a.r_chi, max_desp_xy_nm=a.max_desp_xy_nm,
                              max_desp_z_nm=a.max_desp_z_nm, max_gap=ParametrosTracking().max_gap if a.max_gap is None else a.max_gap,
                              movimiento=a.movimiento, n_velocidad=a.n_velocidad, conf_min=a.conf_min, largo_min=a.largo_min)


def argumentos_enlace(p):
    d = ParametrosTracking()
    g = p.add_argument_group("enlace (tracking_3d.ParametrosTracking)")
    g.add_argument("--sigma-loc-nm", type=float, nargs=3, default=list(d.sigma_loc_nm), metavar=("SX", "SY", "SZ"))
    g.add_argument("--paso-nm", type=float, default=None, help="rms por eje del paso entre cuadros [nm]")
    g.add_argument("--D-um2-s", type=float, default=None, help="D esperado [um^2/s] (paso = sqrt(2 D dt))")
    g.add_argument("--r-chi", type=float, default=d.r_chi)
    g.add_argument("--max-gap", type=int, default=None, help=f"multi: {d.max_gap} por defecto; single: {MAX_GAP_SINGLE}")
    g.add_argument("--movimiento", default=d.movimiento, choices=MOVIMIENTOS)
    g.add_argument("--n-velocidad", type=int, default=d.n_velocidad)
    g.add_argument("--largo-min", type=int, default=d.largo_min)
    g.add_argument("--conf-min", type=float, default=d.conf_min)
    g.add_argument("--max-desp-xy-nm", type=float, default=None)
    g.add_argument("--max-desp-z-nm", type=float, default=None)
    from tracking_single import ParametrosSingle
    s = ParametrosSingle()
    h = p.add_argument_group("modo single (tracking_single.ParametrosSingle)")
    h.add_argument("--modo-tracking", default="multi", choices=("multi", "single", "single-object"))
    h.add_argument("--r-grupo-px", type=float, default=5.0, help="single-object: radio del grupo de detecciones [px]")
    h.add_argument("--r-luz-px", type=float, default=6.0, help="single-object: radio del centro de luz [px]")
    h.add_argument("--imagenes", default=None, help="single-object con --detecciones-de: el TIFF de la secuencia")
    h.add_argument("--umbral-posterior", type=float, default=s.umbral_posterior)
    h.add_argument("--radio-ambiguedad-nm", type=float, default=s.radio_ambiguedad_nm)
    h.add_argument("--r-chi-xy", type=float, default=s.r_chi_xy)
    h.add_argument("--p-det", type=float, default=s.p_det, help="P_D del pase 1 (el pase 2 la estima)")
    h.add_argument("--z-rango-nm", type=float, nargs=2, default=None, metavar=("ZMIN", "ZMAX"))
    h.add_argument("--roi", type=float, nargs=3, default=None, metavar=("X", "Y", "R"),
                   help="posicion aproximada [px] y radio [px] de la particula en el cuadro 0 (todas las secuencias)")
    h.add_argument("--sin-z", action="store_true", help="asociacion solo lateral")
    h.add_argument("--sin-brillo", action="store_true")
    h.add_argument("--sin-espejo", action="store_true")
    h.add_argument("--sigma-t-espejo-nm", type=float, default=s.sigma_t_espejo_nm)
    h.add_argument("--eps-reflejo", type=float, default=s.eps_reflejo)
    h.add_argument("--manchas", default=None, help="CSV de manchas clasicas (con --detecciones-de)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("entradas", nargs="*", help=".tif, .npy, carpetas de .tif o con secuencias.npy")
    p.add_argument("--salida", required=True, help="carpeta de salida")
    p.add_argument("--modelos", nargs="+", default=["p3"], choices=list(MODELOS))
    p.add_argument("--detecciones-de", default=None, help="carpeta de una corrida anterior: re-enlaza sus detecciones")
    p.add_argument("--semilla", type=int, default=0, choices=(0, 1))
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--phi", type=float, default=None)
    p.add_argument("--p0", type=float, nargs=2, default=None, metavar=("X", "Y"))
    p.add_argument("--geometria", default=None)
    p.add_argument("--camara", default=None)
    p.add_argument("--dt-s", type=float, default=None)
    p.add_argument("--dispositivo", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--amp", default="fp16", choices=("fp16", "no"))
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--procesos", type=int, default=1, help="procesos del detector clasico de reflejos")
    argumentos_enlace(p)
    a = p.parse_args(argv)
    t0 = time.time()
    avisos = []

    def avisar(msg):
        avisos.append(msg)
        print(msg, flush=True)

    objeto = a.modo_tracking == "single-object"
    single = a.modo_tracking in ("single", "single-object")
    espejo = single and not a.sin_espejo
    if a.imagenes and not (objeto and a.detecciones_de):
        p.error("--imagenes solo con --modo-tracking single-object y --detecciones-de")
    manchas = None
    if a.manchas and not single:
        p.error("--manchas solo con --modo-tracking single")
    if a.detecciones_de:
        if a.entradas:
            p.error("--detecciones-de no admite entradas")
        prev = Path(a.detecciones_de)
        meta = yaml.safe_load((prev / "tracking.yaml").read_text())
        det = {m: pd.read_csv(prev / f"detecciones_{m}.csv")[COLUMNAS_DET] for m in a.modelos}
        meta = {k: v for k, v in meta.items() if k not in ("tracking", "n", "git", "avisos", "modo_tracking", "single")}
        meta["detecciones_de"] = str(prev)
        if espejo:
            ruta = Path(a.manchas) if a.manchas else prev / "manchas.csv"
            if ruta.exists():
                manchas = pd.read_csv(ruta)
                meta["manchas_de"] = str(ruta)
            else:
                avisar(f"aviso: no hay {ruta}: modo single sin evidencia del espejo")
    else:
        if a.manchas:
            p.error("--manchas solo con --detecciones-de (si no, se calculan)")
        if not a.entradas:
            p.error("faltan entradas")
        secs = leer_secuencias(a.entradas)
        if objeto:
            secs_img = secs
        r = localizar(secs, a.modelos, a.semilla, a.dispositivo, a.camara,
                      dict(beta=a.beta, phi=a.phi, p0=a.p0, geometria=a.geometria), a.batch, a.procesos,
                      a.amp, avisar, con_manchas=espejo)
        det, meta = r[0], r[1]
        manchas = r[2] if espejo else None
        meta["entradas"] = [str(r) for r in a.entradas]
    dts = {s.get("dt_s") for s in meta["secuencias"]} if a.dt_s is None else {a.dt_s}
    if len(dts) > 1:
        raise ValueError(f"secuencias con dt distinto {dts}: procesarlas por separado o dar --dt-s")
    dt_s = dts.pop() if dts else None
    params = params_de_args(a, dt_s)
    if objeto:
        from data.simulacion import sim
        if a.detecciones_de:
            if not a.imagenes:
                p.error("single-object con --detecciones-de necesita --imagenes TIF (centro de luz sobre la imagen)")
            secs_img = leer_secuencias([a.imagenes])
        imagenes_e = {}
        for s in secs_img:
            cfg_c = Path(a.camara) if a.camara else s["config_sim"]
            if cfg_c is None or not Path(cfg_c).exists():
                p.error(f"{s['nombre']}: single-object necesita la camara (config.json junto a la imagen o --camara)")
            imagenes_e[s["nombre"]] = sim.adu_a_electrones(np.asarray(s["imagenes"], float), sim.cargar_config(cfg_c))
        if set(imagenes_e) != {s["secuencia"] for s in meta["secuencias"]}:
            p.error("las imagenes no corresponden a las secuencias de las detecciones")
        import tracking_objeto as to
        if espejo and manchas is None:
            params.usar_espejo = False
        p_obj = to.ParametrosObjeto(r_grupo_px=a.r_grupo_px, r_luz_px=a.r_luz_px)
        roi = tuple(a.roi) if a.roi else None
        enl, diag = enlazar_objeto(det, params, meta["pixel_nm"], dt_s, meta, imagenes_e, manchas, p_obj, roi)
        meta.update(modo_tracking="single-object", single=dict(roi_px=list(roi) if roi else None, espejo=bool(params.usar_espejo),
                                                               diagnostico=diag),
                    objeto=dict(r_grupo_px=p_obj.r_grupo_px, r_luz_px=p_obj.r_luz_px, margen_reflejo_px=p_obj.margen_reflejo_px,
                                nota="x, y = centro de luz (no la posicion fisica del emisor); z solo diagnostico; "
                                     "z triangulada provisional"))
    elif single:
        if espejo and manchas is None:
            params.usar_espejo = False
        roi = tuple(a.roi) if a.roi else None
        enl, diag = enlazar_single(det, params, meta["pixel_nm"], dt_s, meta, manchas, roi)
        meta.update(modo_tracking="single", single=dict(roi_px=list(roi) if roi else None, espejo=bool(params.usar_espejo),
                                                        diagnostico=diag))
    else:
        if a.roi or a.sin_z or a.sin_brillo or a.sin_espejo:
            p.error("--roi / --sin-* solo con --modo-tracking single")
        enl = enlazar_modelos(det, params, meta["pixel_nm"], dt_s)
    meta.update(dt_s=dt_s, modelos={m: MODELOS[m]["etiqueta"] for m in a.modelos}, avisos=avisos,
                comando=" ".join(sys.argv if argv is None else ["infer_tracking_p3.py", *argv]),
                tiempo_s=round(time.time() - t0, 1))
    guardar(a.salida, enl, params, meta, manchas)
    for m, (d, tr, *resto) in enl.items():
        if resto and "n_grupo" in resto[0]:
            e = resto[0].estado.value_counts()
            print(f"{m} (single-object): {int(e.get('aceptado', 0))} cuadros con centro de luz, "
                  + ", ".join(f"{int(v)} {k}" for k, v in e.items() if k != "aceptado")
                  + f"; detecciones por grupo: {resto[0].n_grupo.dropna().value_counts().sort_index().to_dict()}")
        elif resto:
            e = resto[0].estado.value_counts()
            print(f"{m} (single): {len(d)} detecciones, {int(e.get('aceptado', 0))} cuadros aceptados, "
                  f"{int(e.get('ambiguo', 0))} ambiguos, {int(e.get('sin_asignar', 0))} sin asignar, "
                  f"{int(e.get('sin_detecciones', 0))} sin detecciones -> {Path(a.salida) / f'cuadros_single_{m}.csv'}")
        else:
            print(f"{m}: {len(d)} detecciones, {tr.track_id.nunique()} pistas -> {Path(a.salida) / f'tracks_{m}.csv'}")
    return enl


if __name__ == "__main__":
    main()
