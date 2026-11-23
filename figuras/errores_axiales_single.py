"""
Diagnostico de los errores axiales grandes del modo single (A45 y P3 fijo), sobre todo con z < -2 um. EXPLORATORIO:
se hace despues de la evaluacion confirmatoria de resultados/resultados_tracking_single.md, sobre sus mismos datos
(secuencias de evaluacion, semilla 10, deteccion natural). No entrena, no cambia A45, P2, P3, la PSF ni los trackers:
solo vuelve a correr la inferencia congelada (para ver el volumen, que no se guardo) y el simulador (para la
distinguibilidad fisica). Resultado en resultados/resultados_errores_axiales_single.md.

Partes:
    perfiles   (GPU) infer_p3.inferir repetido paso a paso, con los mismos bloques que tracking_single_sim localizar
               (se verifica que las detecciones de A45 y P3 son las guardadas). Por cuadro, en la columna del GT
               (maximo en +-R_LAT voxeles laterales): perfil axial del volumen de A45 (V) y del corregido por P3 (V'),
               su confianza "masa" (la del postproc: suma 5 x 5 x 5 / masa de referencia) y la evidencia epipolar E de
               P3 (por origen: P2, clasico) en la posicion del GT. -> localizacion/datos/errores_axiales/perfiles.npz
    distinguibilidad  (CPU) para los cuadros con alguna deteccion a <= 150 nm lateral del emisor con |dz| > 300 nm
               (y un control de cuadros correctos, y TODOS los cuadros con deteccion lateral y z_GT < -1.5 um, para
               comparar a igual informacion): se regenera la muestra con el simulador (bit a bit igual a
               secuencias.npy) y se compara la imagen esperada (fotones, fondo exacto, recorte de pupila) con el emisor
               en z_GT y en otra z: dchi2(z) = sum (mu(z) - mu(z_GT))^2 / (mu(z_GT) + var_lectura), con el reflejo
               (real + reflejo, la imagen real) y sin el (solo el real). dchi2 es el doble de la log-verosimilitud
               esperada a favor de la z verdadera: un estimador ideal confunde z_GT con z con probabilidad
               ~ Phi(-sqrt(dchi2) / 2) (dchi2 = 25 -> 0.6 %). -> localizacion/datos/errores_axiales/distinguibilidad.csv
    analisis   clasificacion de los cuadros, tablas y figuras -> figuras/errores_axiales/

    PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
    LD_PRELOAD=$LD $PY figuras/errores_axiales_single.py perfiles
    $PY figuras/errores_axiales_single.py distinguibilidad analisis
"""
import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))           # primero: figuras/tracking_3d.py no debe tapar al tracker
import tracking_single_sim as tss                         # noqa: E402

CONJ = "evaluacion"
DSEC = tss.DATOS / CONJ
DATOS = RAIZ / "localizacion" / "datos" / "errores_axiales"
SALIDA = AQUI / "errores_axiales"
R_LAT = 4                     # voxeles laterales (s = 4: +-1 px = +-98 nm) alrededor del GT para el perfil axial
R_Z = 300.0                   # error axial grande (el radio axial de la evaluacion)
R_XY = tss.R_ID_NM            # 150 nm lateral
Z_ALT = np.arange(-2700.0, 2701.0, 50.0)
N_CONTROL = 300
Z_PROFUNDO = -1500.0          # distinguibilidad de TODOS los cuadros con deteccion y z_GT por debajo de esto
SEMILLA_CONTROL = 20261123


# ----------------------------------------------------------------------------
# perfiles (inferencia congelada, paso a paso)
# ----------------------------------------------------------------------------

def perfiles(procesos=12):
    import torch
    import torch.nn.functional as F
    import infer_p3 as ip3
    import infer_tracking_p3 as itp
    import p3_precalcular as pre
    from infer import predecir, batch_por_defecto, camara_de
    from postproc import detectar, detectar_reflejos, masa_gaussiana
    from utils import rejilla_de, elegir_dispositivo
    from models.p3 import coordenadas_espejo

    torch.set_grad_enabled(False)                         # solo inferencia (como infer_p3.inferir, @torch.no_grad)
    dev = elegir_dispositivo("auto")
    S = ip3.cargar_sistema(tss.SEMILLA_RED, "fijo", dev)
    cfa = S["cfg_a45"]
    gt = pd.read_csv(DSEC / "ground_truth.csv").set_index(["video_id", "frame"])
    ref = {m: pd.read_csv(DSEC / f"detecciones_{m}.csv") for m in tss.MODELOS}
    secs = itp.leer_secuencias([DSEC])
    sal = {k: [] for k in ("vid", "frame", "P_V", "C_V", "P_Vp", "C_Vp", "E", "kA", "kAp")}
    dets = {m: [] for m in tss.MODELOS}
    t0 = time.time()
    for s in secs:
        vid = int(s["nombre"].split("/v")[-1])
        geo = itp.geometria_secuencia(s)
        cs = camara_de(dict(nombre=s["nombre"], config_sim=s["config_sim"]), cfa, lambda *_: None)
        imgs = np.asarray(s["imagenes"])
        T, H, W = imgs.shape
        rej = rejilla_de(cfa, H, W)
        rejp = rejilla_de(S["cfg_p2"], H, W)
        px = cs.pixel_nm
        m3 = ip3._p3(S, rej, px)
        masa_ref = masa_gaussiana(rej, cfa.postproc)
        man = ip3.manchas_clasicas(imgs, cs, procesos).sort_values("video_id", kind="stable", ignore_index=True)
        batch = batch_por_defecto(H, W)
        bloque = batch * ip3.LOTE_P3 // math.gcd(batch, ip3.LOTE_P3)
        g_sec = gt.loc[vid]
        for c0 in range(0, T, bloque):                                     # = infer_p3.inferir, modo fijo
            c1 = min(c0 + bloque, T)
            Vs, dl, rfs = [], [], []
            for i0 in range(c0, c1, batch):
                g = geo.iloc[i0:min(i0 + batch, c1)].reset_index(drop=True)
                x = imgs[i0:min(i0 + batch, c1)]
                V = predecir(S["a45"], x, cfa, cs, dev, "fp16", g)
                d = detectar(V, rej, cfa.postproc)
                d["b"] += i0
                dl.append(d)
                Vs.append(V)
                _, Q = predecir(S["p2"], x, S["cfg_p2"], cs, dev, "fp16", g, reflejos=True)
                r = detectar_reflejos(Q, rejp, S["cfg_p2"].postproc)
                r["b"] += i0
                rfs.append(r)
            det = pd.concat(dl, ignore_index=True).rename(columns={"b": "video_id"})
            dets["a45"].append(det.rename(columns={"video_id": "frame"}).assign(video_id=vid))
            rf = pd.concat(rfs, ignore_index=True).rename(columns={"b": "video_id"})
            mc = man[(man.video_id >= c0) & (man.video_id < c1)].reset_index(drop=True)
            u = ip3.union(det, rf, mc, px, pre.R_DUP[S["semilla"]])
            V = torch.cat(Vs)
            for j0 in range(0, c1 - c0, ip3.LOTE_P3):
                ids = np.arange(c0 + j0, min(c0 + j0 + ip3.LOTE_P3, c1))
                g = geo.iloc[ids]
                gt_ = {k: torch.as_tensor(np.array(g[c].to_numpy(), np.float64), dtype=torch.float32, device=dev)
                       for k, c in (("beta", "espejo_angulo_eje_deg"), ("phi", "espejo_orientacion_deg"),
                                    ("p0x", "espejo_punto_x_px"), ("p0y", "espejo_punto_y_px"))}
                cand = ip3._candidatos(u, ids, dev)
                Vb = V[j0:j0 + len(ids)]
                Vp = m3(Vb, gt_, cand, rej.s)
                d = detectar(Vp, rej, cfa.postproc)
                d["frame"] = ids[d.pop("b").to_numpy()]
                dets["p3"].append(d.assign(video_id=vid))
                # perfiles en la columna del GT y evidencia de P3 en la posicion del GT
                gg = g_sec.loc[ids]
                xg = torch.as_tensor(gg.x_px.to_numpy(np.float64), dtype=torch.float32, device=dev)
                yg = torch.as_tensor(gg.y_px.to_numpy(np.float64), dtype=torch.float32, device=dev)
                sg, tg = coordenadas_espejo(xg, yg, gt_["phi"], gt_["p0x"], gt_["p0y"], px)
                sc, tc = coordenadas_espejo(cand["x_px"], cand["y_px"], gt_["phi"][:, None], gt_["p0x"][:, None],
                                            gt_["p0y"][:, None], px)
                E = m3.evidencia(sg, tg, torch.arange(len(ids), device=dev), dict(cand, s=sc, t=tc), gt_["beta"])
                for nombre, vol in (("V", Vb.float()), ("Vp", Vp.float())):
                    caja = F.avg_pool3d(vol[:, None], 5, 1, 2, count_include_pad=True)[:, 0] * 125 / masa_ref
                    Ps, Cs, ks = [], [], []
                    for i, (x_, y_) in enumerate(zip(gg.x_px, gg.y_px)):
                        u0 = int(np.clip(round((y_ + 0.5) * rej.s - 0.5), 0, vol.shape[2] - 1))
                        v0 = int(np.clip(round((x_ + 0.5) * rej.s - 0.5), 0, vol.shape[3] - 1))
                        us, vs = slice(max(0, u0 - R_LAT), u0 + R_LAT + 1), slice(max(0, v0 - R_LAT), v0 + R_LAT + 1)
                        sub = vol[i, :, us, vs]
                        Ps.append(sub.amax((1, 2)))
                        Cs.append(caja[i, :, us, vs].amax((1, 2)))
                        col = sub.reshape(sub.shape[0], -1)
                        ks.append(int(col[:, col.amax(0).argmax()].argmax()) if col.numel() else -1)   # kA de la columna mas alta
                    sal["P_" + nombre].append(torch.stack(Ps).cpu().numpy())
                    sal["C_" + nombre].append(torch.stack(Cs).cpu().numpy())
                    sal["kA" if nombre == "V" else "kAp"].append(np.array(ks))
                sal["E"].append(E.cpu().numpy())
                sal["vid"].append(np.full(len(ids), vid))
                sal["frame"].append(ids)
        print(f"{s['nombre']}: {T} cuadros [{time.time() - t0:.0f} s]", flush=True)
    out = {k: np.concatenate(v) for k, v in sal.items()}
    out["z_planos"] = rej.z_planos
    out["K_p3"] = m3.K
    DATOS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATOS / "perfiles.npz", **out)
    # verificacion: las detecciones repetidas son las guardadas (mismos bloques y semilla)
    cols = ["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]
    for m in tss.MODELOS:
        d = pd.concat(dets[m], ignore_index=True)[cols].sort_values(cols[:2] + ["conf"], kind="stable").reset_index(drop=True)
        r = ref[m][cols].sort_values(cols[:2] + ["conf"], kind="stable").reset_index(drop=True)
        ok = len(d) == len(r) and np.allclose(d.to_numpy(float), r.to_numpy(float), atol=1e-3)
        print(f"verificacion {m}: {len(d)} detecciones repetidas, {len(r)} guardadas -> {'IGUALES' if ok else 'DISTINTAS'}")
        if not ok:
            raise SystemExit(f"las detecciones de {m} no reproducen las guardadas: el diagnostico no aplicaria a ellas")
    print(f"-> {DATOS / 'perfiles.npz'} ({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------
# distinguibilidad fisica (simulador)
# ----------------------------------------------------------------------------

def _det_lateral():
    """Detecciones (de cada modelo) a <= 150 nm lateral del emisor evaluable, con dz."""
    gt = pd.read_csv(DSEC / "ground_truth.csv")
    px = float(tss.cargar(CONJ)["px"])
    gt = gt[gt.en_fov & gt.en_rango_z]
    out = {}
    for m in tss.MODELOS:
        d = pd.read_csv(DSEC / f"detecciones_{m}.csv")
        j = d.merge(gt[["video_id", "frame", "x_px", "y_px", "z_nm", "photons"]], on=["video_id", "frame"], suffixes=("", "_gt"))
        j["d_lat_nm"] = np.hypot(j.x_px - j.x_px_gt, j.y_px - j.y_px_gt) * px
        j = j[j.d_lat_nm <= R_XY].copy()
        j["dz_nm"] = j.z_nm - j.z_nm_gt
        out[m] = j
    return out


_G = {}


def _una_secuencia(args):
    from data.simulacion import config_muestra, DESFASE_REINTENTO, sim
    vid, cuadros = args
    cfg, cfg_sim, banco, mu, secs = _G["cfg"], _G["cfg_sim"], _G["banco"], _G["m"].loc[vid], _G["secs"]
    cd = replace(cfg, ratio_reflejo_rango=tss.REFLEJOS[mu.reflejo])
    cv = replace(cfg_sim, n_frames=tss.T, D_rango_um2_s=(mu.D_um2_s, mu.D_um2_s), n_emisores_rango=(1, 1))
    idx = int(mu.muestra)
    for intento in range(cfg.max_reintentos_espejo + 1):
        cm = config_muestra(cd, cv, idx, intento)
        video, gt, ex = sim.generar_video(cm, banco, idx + intento * DESFASE_REINTENTO, extra=True)
        if gt.reflejo_en_banco.all():
            break
    igual = bool((video == secs[vid]).all())
    colocar = colocar_r = banco.colocar
    psf_rec = sim.PSFRecortada(cm, banco.K)
    if not psf_rec.completa:
        if cm.recorte_pupila_reflejo:
            colocar_r = psf_rec.colocar
        if cm.recorte_pupila_real:
            colocar = psf_rec.colocar
    esp = sim.Espejo(cm)
    zg = banco.z_grid
    v_lect = sim._var_lectura_e2(cm)
    N = float(gt.photons.iloc[0])
    r = cm.ratio_reflejo

    def mu_de(x, y, z, con_reflejo):
        img = ex["fondo"].astype(float).copy()
        colocar(img, x, y, z, N)
        if con_reflejo:
            xr, yr, zr = esp.reflejar(np.array([x, y, z]))
            if zg[0] - sim.TOL_BANCO_NM <= zr <= zg[-1] + sim.TOL_BANCO_NM:
                colocar_r(img, xr, yr, zr, r * N)
        return img

    filas = []
    for t, z_pred in cuadros:
        x, y, z = ex["sub"][0, t, 0]
        m_ref = mu_de(x, y, z, True)
        exacto = float(np.abs(m_ref - ex["limpio"][t]).max())
        fila = dict(video_id=vid, frame=int(t), igual_secuencia=igual, err_modelo=exacto, z_gt=float(z), photons=N, ratio=r)
        for con, et in ((True, "con"), (False, "solo")):
            m0 = m_ref if con else mu_de(x, y, z, False)
            var = m0 + v_lect
            d = np.array([((mu_de(x, y, za, con) - m0) ** 2 / var).sum() for za in Z_ALT])
            lejos = np.abs(Z_ALT - z) >= R_Z
            fila[f"dchi2_{et}"] = d
            fila[f"dchi2_min_lejos_{et}"] = float(d[lejos].min())
            fila[f"z_min_lejos_{et}"] = float(Z_ALT[lejos][d[lejos].argmin()])
            fila[f"dchi2_pred_{et}"] = float(((mu_de(x, y, z_pred, con) - m0) ** 2 / var).sum()) if np.isfinite(z_pred) else np.nan
        filas.append(fila)
    return filas


def distinguibilidad(procesos=12):
    from multiprocessing import get_context
    import generar_secuencias_tracking as gst
    from config import cargar_config
    from data.dataset import DatasetSimulado
    t0 = time.time()
    L = _det_lateral()
    grueso = pd.concat([L[m][L[m].dz_nm.abs() > R_Z].assign(modelo=m) for m in tss.MODELOS])
    # z predicha de referencia: la de P3 (o la de A45 si solo A45 tiene el error), la mas alejada si hay varias
    grueso = grueso.assign(a=grueso.dz_nm.abs()).sort_values(["modelo", "a"], ascending=[False, False])
    g1 = grueso.drop_duplicates(["video_id", "frame"])[["video_id", "frame", "z_nm"]].assign(tipo="grueso")
    bien = pd.concat([L[m] for m in tss.MODELOS])
    bien = bien.groupby(["video_id", "frame"]).dz_nm.apply(lambda x: (x.abs() <= R_Z).all() and len(x) > 0)
    bien = bien[bien].reset_index()[["video_id", "frame"]]
    bien = bien.merge(g1[["video_id", "frame"]], how="left", indicator=True).query("_merge == 'left_only'")
    ctrl = bien.sample(min(N_CONTROL, len(bien)), random_state=SEMILLA_CONTROL)
    ctrl = ctrl.merge(L["p3"][["video_id", "frame", "z_nm"]].drop_duplicates(["video_id", "frame"]), on=["video_id", "frame"])
    # todos los cuadros con una deteccion lateral del emisor y z_GT < -1.5 um (para comparar a igual informacion)
    prof = L["p3"][L["p3"].z_nm_gt < Z_PROFUNDO].assign(a=lambda d: d.dz_nm.abs()).sort_values("a", ascending=False)
    prof = prof.drop_duplicates(["video_id", "frame"])[["video_id", "frame", "z_nm"]]
    sel = pd.concat([g1, ctrl[["video_id", "frame", "z_nm"]].assign(tipo="control"), prof.assign(tipo="profundo")], ignore_index=True)
    sel = sel.drop_duplicates(["video_id", "frame"], keep="first")      # un cuadro grueso o de control no se repite
    cfg = cargar_config(gst.corrida() / "config.yaml").datos
    ds = DatasetSimulado(cfg, 1, tss.CONJUNTOS[CONJ]["semilla"])
    _G.update(cfg=cfg, cfg_sim=ds.cfg_sim, banco=ds.banco, m=pd.read_csv(DSEC / "muestras.csv").set_index("video_id"),
              secs=np.load(DSEC / "secuencias.npy", mmap_mode="r"))
    tareas = [(int(v), list(zip(g.frame.astype(int), g.z_nm.astype(float)))) for v, g in sel.groupby("video_id")]
    with get_context("fork").Pool(procesos) as pool:
        res = pool.map(_una_secuencia, tareas, chunksize=1)
    D = pd.DataFrame([f for r in res for f in r]).merge(sel.rename(columns={"z_nm": "z_pred"}), on=["video_id", "frame"])
    assert D.igual_secuencia.all(), "la muestra regenerada no es la de secuencias.npy"
    assert D.err_modelo.max() < 1e-6, f"mu(z_GT) no reproduce la imagen sin ruido (max {D.err_modelo.max()})"
    curvas = {f"dchi2_{e}": np.stack(D.pop(f"dchi2_{e}").to_numpy()) for e in ("con", "solo")}
    DATOS.mkdir(parents=True, exist_ok=True)
    D.to_csv(DATOS / "distinguibilidad.csv", index=False)
    np.savez_compressed(DATOS / "distinguibilidad_curvas.npz", z_alt=Z_ALT, video_id=D.video_id.to_numpy(),
                        frame=D.frame.to_numpy(), **curvas)
    print(f"{len(D)} cuadros ({(D.tipo == 'grueso').sum()} con error grueso, {(D.tipo == 'control').sum()} de control, "
          f"{(D.tipo == 'profundo').sum()} mas con z_GT < {Z_PROFUNDO:.0f} nm); "
          f"secuencias regeneradas bit a bit; mu(z_GT) = imagen sin ruido (max {D.err_modelo.max():.1e}) [{time.time() - t0:.0f} s]")


# ----------------------------------------------------------------------------
# analisis
# ----------------------------------------------------------------------------

B_DCHI = np.array([0.0, 3.0, 10.0, 30.0, 100.0, 1e9])
T_PROF = None


def _wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


RZ_NMS = 3                    # radio_z_planos del postproc de A45: un maximo a <= 3 planos del elegido queda suprimido
SALTO_NM = 600.0              # grueso "moderado" (300-600 nm, el mismo pico desplazado) frente a "salto" (> 600 nm)
UMBRAL_SEC = 0.1              # confianza "masa" minima de un maximo local para contarlo como maximo secundario
E_MIN = 0.1                   # evidencia epipolar minima (un candidato de reflejo sobre la linea epipolar)
BORDES_Z = np.arange(-2500.0, 2501.0, 500.0)
BORDES_F = np.array([1000, 1500, 2500, 4000, 7000, 12000, 30001.0])
NOMBRE_M = {"a45": "A45", "p3": "P3 fijo"}
COL_M = {"a45": "#1f77b4", "p3": "#2ca02c"}
CLASES = ["correcto", "deteccion", "asociacion", "grueso: maximo secundario", "grueso: sin alternativa en el volumen"]
COL_CLASE = {"correcto": "#d9d9d9", "deteccion": "#9e9ac8", "asociacion": "#fdae6b", "grueso: maximo secundario": "#fb6a4a",
             "grueso: sin alternativa en el volumen": "#a50f15"}


def _cargar_todo():
    E = pd.read_csv(DSEC / "tracking_single_cuadros.csv.gz")
    E = E[E.perturbacion == "natural"]
    gt = pd.read_csv(DSEC / "ground_truth.csv")
    m = pd.read_csv(DSEC / "muestras.csv").set_index("video_id")
    P = dict(np.load(DATOS / "perfiles.npz"))
    L = _det_lateral()
    return E, gt, m, P, L


def _indice_perfiles(P):
    return {(int(v), int(f)): i for i, (v, f) in enumerate(zip(P["vid"], P["frame"]))}


def tabla_cuadros(E, gt, m, P, L):
    """Una fila por cuadro evaluable y modelo (modo single, deteccion natural), con su clase, los rasgos del
    volumen en la columna del GT y la evidencia de P3."""
    zp = P["z_planos"]
    K = int(P["K_p3"])
    idx = _indice_perfiles(P)
    g = gt.set_index(["video_id", "frame"])
    filas = []
    for mod in tss.MODELOS:
        s = E[(E.modelo == mod) & (E.metodo == "single")]
        lat = L[mod].assign(a=L[mod].dz_nm.abs()).groupby(["video_id", "frame"]).agg(n_lat=("a", "size"), mejor_dz=("a", "min"))
        s = s.join(lat, on=["video_id", "frame"])
        PV, CV = (P["P_V"], P["C_V"]) if mod == "a45" else (P["P_Vp"], P["C_Vp"])
        for r in s.itertuples():
            i = idx[(r.video_id, r.frame)]
            kt = int(np.argmin(np.abs(zp - r.gz)))
            prof, conf = PV[i], CV[i]
            loc = np.r_[False, (prof[1:-1] >= prof[:-2]) & (prof[1:-1] >= prof[2:]) & (prof[1:-1] > 0), False]
            kk = np.arange(len(zp))
            cerca = np.abs(kk - kt) <= R_Z / 100.0
            dz = r.dz_nm
            if np.isfinite(dz):                              # fuera de la ventana de supresion del pico elegido
                kp = int(np.argmin(np.abs(zp - (r.gz + dz))))
                cerca &= np.abs(kk - kp) > RZ_NMS
            c_sec = float(conf[loc & cerca].max()) if (loc & cerca).any() else 0.0
            Ev = P["E"][i].sum(0)
            kE = int(Ev.argmax())
            kA = int(P["kA"][i])
            if r.etiqueta == "correcto" and abs(dz) <= R_Z:
                clase = "correcto"
            elif not r.disponible:
                clase = "deteccion"
            elif r.etiqueta != "correcto" or (abs(dz) > R_Z and r.mejor_dz <= R_Z):
                clase = "asociacion"
            elif c_sec >= UMBRAL_SEC:
                clase = "grueso: maximo secundario"
            else:
                clase = "grueso: sin alternativa en el volumen"
            gg = g.loc[(r.video_id, r.frame)]
            filas.append(dict(modelo=mod, video_id=r.video_id, frame=r.frame, gz=r.gz, dz=dz, etiqueta=r.etiqueta, clase=clase,
                              disponible=bool(r.disponible), n_lat=r.n_lat, mejor_dz=r.mejor_dz, photons=float(gg.photons),
                              ratio=float(m.loc[r.video_id].ratio_reflejo), reflejo=m.loc[r.video_id].reflejo, D=float(m.loc[r.video_id].D_um2_s),
                              refl_fov=bool(gg.reflejo_en_fov), z_refl=float(gg.z_reflejo_nm),
                              sep_px=float(np.hypot(gg.x_reflejo_px - gg.x_px, gg.y_reflejo_px - gg.y_px)),
                              c_sec=c_sec, c_max=float(conf.max()), k_true=kt, kA=kA, kAp=int(P["kAp"][i]),
                              E_max=float(Ev.max()), z_E=float(zp[kE]), dk_E_A=abs(kE - kA), E_p2=float(P["E"][i][0].max()),
                              E_cl=float(P["E"][i][1].max()), K=K))
    F = pd.DataFrame(filas)
    F["ev"] = np.select([F.E_max < E_MIN, (F.z_E - F.gz).abs() > R_Z, F.dk_E_A > F.K],
                        ["sin evidencia", "evidencia en otra z", "evidencia en z_GT, fuera de la ventana"],
                        "evidencia en z_GT, dentro de la ventana")
    return F


def _fraccion(F, por, bordes, clase_col="clase"):
    b = pd.cut(F[por], bordes)
    return F.groupby(b, observed=False)[clase_col].value_counts(normalize=True).unstack(fill_value=0.0)


def _boot_seq(a, b, f, rng, n=2000):
    """dif f(b) - f(a) con IC 95 % por bootstrap pareado de secuencias (a y b: filas por cuadro con video_id y
    dz_nm; f recibe el arreglo de dz, con NaN donde no hay salida correcta)."""
    va = {v: g.dz_nm.to_numpy(float) for v, g in a.groupby("video_id")}
    vb = {v: g.dz_nm.to_numpy(float) for v, g in b.groupby("video_id")}
    vids = np.array(sorted(set(va) & set(vb)))
    obs = f(np.concatenate([vb[v] for v in vids])) - f(np.concatenate([va[v] for v in vids]))
    bs = []
    for _ in range(n):
        s = rng.choice(vids, len(vids))
        bs.append(f(np.concatenate([vb[v] for v in s])) - f(np.concatenate([va[v] for v in s])))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return obs, lo, hi


def conciliacion_rmse(E, rng):
    """Punto 5: P3 - A45 (y oraculo - single) con cada definicion de RMSE z y cada subconjunto."""
    N = E[E.perturbacion == "natural"] if "perturbacion" in E else E
    sel = lambda mo, me: N[(N.modelo == mo) & (N.metodo == me)][["video_id", "frame", "dz_nm"]]  # noqa: E731
    rmse = lambda x: float(np.sqrt(np.nanmean(x ** 2)))  # noqa: E731
    rmse_c = lambda x: float(np.sqrt(np.nanmean(x[np.abs(x) <= R_Z] ** 2)))  # noqa: E731
    med = lambda x: float(np.nanmedian(np.abs(x)))  # noqa: E731
    gru = lambda x: float((np.abs(x) > R_Z).sum() / np.isfinite(x).sum())  # noqa: E731
    casos = [("P3 − A45, modo single (cada uno su asociación)", sel("a45", "single"), sel("p3", "single")),
             ("P3 − A45, oráculo de asociación", sel("a45", "oraculo"), sel("p3", "oraculo")),
             ("P3 − A45, asociación de A45 fija (solo cambia la z)", sel("a45", "single"), sel("a45", "a45_asoc_p3_z")),
             ("A45: oráculo − single (no es P3)", sel("a45", "single"), sel("a45", "oraculo")),
             ("P3: oráculo − single (no es P3)", sel("p3", "single"), sel("p3", "oraculo"))]
    filas = []
    for nombre, a, b in casos:
        for met, f in (("RMSE z de los correctos en el plano (la del informe)", rmse), ("RMSE z con |dz| ≤ 300 nm (cilindro)", rmse_c),
                       ("mediana de |dz|", med), ("fracción |dz| > 300 nm", gru)):
            o, lo, hi = _boot_seq(a, b, f, rng)
            filas.append(dict(comparacion=nombre, metrica=met, dif=o, ic_lo=lo, ic_hi=hi, a=f(a.dz_nm.to_numpy(float)),
                              b=f(b.dz_nm.to_numpy(float))))
    return pd.DataFrame(filas)


def analisis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"savefig.dpi": 200, "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    SALIDA.mkdir(parents=True, exist_ok=True)
    E, gt, m, P, L = _cargar_todo()
    zp = P["z_planos"]
    F = tabla_cuadros(E, gt, m, P, L)
    F.to_csv(DATOS / "cuadros_clasificados.csv", index=False)
    D = pd.read_csv(DATOS / "distinguibilidad.csv")
    curv = dict(np.load(DATOS / "distinguibilidad_curvas.npz"))
    rng = np.random.default_rng(SEMILLA_CONTROL)

    # ---- tablas
    t_clases = F.groupby("modelo").clase.value_counts().unstack(fill_value=0)[CLASES]
    t_clases_z = {mo: F[F.modelo == mo].groupby(pd.cut(F[F.modelo == mo].gz, BORDES_Z), observed=False).clase.value_counts()
                  .unstack(fill_value=0).reindex(columns=CLASES, fill_value=0) for mo in tss.MODELOS}
    G = F[F.clase.str.startswith("grueso")]
    t_mag = G.assign(tipo=np.where(G.dz.abs() <= SALTO_NM, "moderado 300-600 nm", "salto > 600 nm"),
                     franja=np.where(G.gz < -2000, "z < -2 um", "z >= -2 um"), signo=np.where(G.dz > 0, "hacia arriba", "hacia abajo")) \
        .groupby(["modelo", "franja", "tipo"]).agg(n=("dz", "size"), con_max_secundario=("clase", lambda c: (c == "grueso: maximo secundario").sum()),
                                                   hacia_arriba=("signo", lambda c: (c == "hacia arriba").sum()),
                                                   sin_evidencia_p3=("ev", lambda c: (c == "sin evidencia").sum()),
                                                   fotones_mediana=("photons", "median"))
    t_ev = G.groupby(["modelo", "reflejo"]).ev.value_counts().unstack(fill_value=0)
    cor = F[(F.clase == "correcto")]
    t_ev_cor = cor.groupby(["modelo", "reflejo"]).ev.value_counts(normalize=True).unstack(fill_value=0)
    lat = pd.concat([L[mo].assign(modelo=mo) for mo in tss.MODELOS]).join(m[["reflejo", "ratio_reflejo"]], on="video_id")
    lat["grueso"] = lat.dz_nm.abs() > R_Z
    t_z = lat.groupby(["modelo", "reflejo", pd.cut(lat.z_nm_gt, BORDES_Z)], observed=False).agg(
        n=("dz_nm", "size"), frac_grueso=("grueso", "mean"), sesgo_nm=("dz_nm", "median"),
        mediana_abs_nm=("dz_nm", lambda x: x[x.abs() <= R_Z].abs().median()),
        rmse_cil_nm=("dz_nm", lambda x: np.sqrt((x[x.abs() <= R_Z] ** 2).mean()))).reset_index()
    t_f = lat.groupby(["modelo", pd.cut(lat.photons, BORDES_F), lat.z_nm_gt < -2000], observed=False).agg(
        n=("dz_nm", "size"), frac_grueso=("grueso", "mean")).reset_index().rename(columns={"z_nm_gt": "z_menor_-2um"})
    ev = F[F.modelo == "p3"]
    t_det = ev.groupby([pd.cut(ev.gz, BORDES_Z), pd.cut(ev.photons, [0, 2000, 30001])], observed=False).disponible.mean().unstack()
    C = conciliacion_rmse(pd.read_csv(DSEC / "tracking_single_cuadros.csv.gz"), rng)
    Dg = D[D.tipo == "grueso"].merge(G[G.modelo == "p3"][["video_id", "frame", "clase", "ev", "reflejo"]], on=["video_id", "frame"], how="left")
    Dg = Dg.merge(m[["reflejo"]].rename(columns={"reflejo": "reflejo_m"}), left_on="video_id", right_index=True)
    t_dchi = pd.DataFrame([dict(conjunto=tipo, imagen=im, n=len(d), mediana_dchi2_pred=d[f"dchi2_pred_{im}"].median(),
                                frac_pred_mayor_25=(d[f"dchi2_pred_{im}"] > 25).mean(),
                                mediana_dchi2_min_lejos=d[f"dchi2_min_lejos_{im}"].median(),
                                frac_min_lejos_menor_25=(d[f"dchi2_min_lejos_{im}"] < 25).mean())
                           for tipo, d in (("grueso", D[D.tipo == "grueso"]), ("control", D[D.tipo == "control"]),
                                           ("grueso, z_GT < -2 um", D[(D.tipo == "grueso") & (D.z_gt < -2000)]),
                                           ("grueso, z_GT >= -2 um", D[(D.tipo == "grueso") & (D.z_gt >= -2000)]))
                           for im in ("con", "solo")])
    # a igual informacion: todos los cuadros con deteccion lateral y z_GT < -1.5 um (conjunto completo, sin pesos)
    pr = D[D.z_gt < Z_PROFUNDO].merge(F[F.modelo == "p3"][["video_id", "frame", "dz"]], on=["video_id", "frame"], how="left")
    pr["grueso"] = (pr.dz.abs() > R_Z) | (pr.tipo == "grueso")
    pr["franja"] = pd.cut(pr.z_gt, [-2500, -2000, Z_PROFUNDO], labels=["< −2 µm", "−2 a −1.5 µm"])
    filas_p = []
    for (fr, b), g in pr.groupby(["franja", pd.cut(pr.dchi2_min_lejos_con, B_DCHI)], observed=False):
        k, n = int(g.grueso.sum()), len(g)
        lo, hi = _wilson(k, n)
        filas_p.append(dict(franja=fr, dchi2=str(b), n=n, gruesos=k, p_grueso=k / n if n else np.nan, ic_lo=lo, ic_hi=hi,
                            fotones_mediana=g.photons.median()))
    global T_PROF
    T_PROF = pd.DataFrame(filas_p)
    T_PROF["franja"] = pd.Categorical(T_PROF.franja, ["< −2 µm", "−2 a −1.5 µm"])
    T_PROF.to_csv(SALIDA / "errores_axiales_igual_informacion.csv", index=False)
    # exceso en z < -2 um: gruesos observados frente a los esperados con las tasas de -2 a -1.5 um a igual dchi2
    tp = T_PROF.pivot(index="dchi2", columns="franja", values=["n", "gruesos", "p_grueso"])
    esperado = float(np.nansum(tp[("n", "< −2 µm")] * tp[("p_grueso", "−2 a −1.5 µm")].fillna(0)))
    observado = float(tp[("gruesos", "< −2 µm")].sum())
    t_exceso = pd.Series(dict(observados_z_menor_2um=observado, esperados_con_tasas_de_menos2_a_menos1p5=esperado,
                              exceso=observado - esperado, exceso_frac_de_cuadros_evaluables=(observado - esperado) / (F.modelo == "p3").sum(),
                              exceso_frac_de_gruesos=(observado - esperado) / (G.modelo == "p3").sum()))
    # fiabilidad sin GT: detecciones a <= 150 nm lateral, por z predicha y confianza
    lp = L["p3"].assign(grueso=lambda d: d.dz_nm.abs() > R_Z)
    t_fiab = lp.groupby([pd.cut(lp.z_nm, [-2600, -2000, -1500, 2600]), pd.cut(lp.conf, [0.4, 0.7, 1.0, 10])], observed=False).agg(
        n=("grueso", "size"), frac_grueso=("grueso", "mean"))
    # entrenamiento: distribucion de z de los emisores evaluables del simulador de A45 (test 4: mismo generador)
    g4 = pd.read_csv(RAIZ / "localizacion" / "datos" / "test_celula45fijo_b45_cerca" / "ground_truth.csv")
    z4 = g4[g4.en_fov & g4.en_rango_z].z_nm
    t_entr = (z4.groupby(pd.cut(z4, BORDES_Z), observed=False).size() / len(z4)).rename("fraccion_emisores")
    with open(SALIDA / "tablas.txt", "w") as f:
        for nombre, t in (("clases (cuadros evaluables, modo single, natural)", t_clases),
                          ("clases por z, A45", t_clases_z["a45"]), ("clases por z, P3 fijo", t_clases_z["p3"]),
                          ("errores gruesos por magnitud y franja", t_mag),
                          ("errores gruesos: evidencia de P3 en la columna del GT", t_ev),
                          ("cuadros correctos: evidencia de P3 (fraccion)", t_ev_cor.round(3)),
                          ("detecciones laterales por z y reflejo", t_z.round(3)), ("fraccion gruesa por fotones y z < -2 um", t_f.round(3)),
                          ("cuadros con deteccion del emisor (P3) por z y fotones", t_det.round(3)),
                          ("distinguibilidad (dchi2)", t_dchi.round(3)), ("a igual informacion (z < -1.5 um)", T_PROF.round(3)),
                          ("exceso de gruesos en z < -2 um a igual informacion", t_exceso.round(4)),
                          ("fiabilidad: fraccion gruesa por z predicha y confianza (P3)", t_fiab.round(3)),
                          ("conciliacion de las RMSE z", C.round(2)),
                          ("emisores del simulador de A45 por z (test 4)", t_entr.round(4))):
            f.write(f"== {nombre}\n{t.to_string()}\n\n")
    for nombre, t in (("clases", t_clases), ("magnitud_gruesos", t_mag), ("clases_z_a45", t_clases_z["a45"]), ("clases_z_p3", t_clases_z["p3"]),
                      ("evidencia_gruesos", t_ev), ("por_z", t_z), ("por_fotones", t_f), ("distinguibilidad_resumen", t_dchi),
                      ("conciliacion_rmse", C), ("entrenamiento_z", t_entr),
                      ("exceso_profundo", t_exceso), ("fiabilidad", t_fiab)):
        t.to_csv(SALIDA / f"errores_axiales_{nombre}.csv")
    print(open(SALIDA / "tablas.txt").read())

    # ---- Figura 1: error axial frente a profundidad, fotones y reflejo
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.6))
    zmin = {mo: L[mo].z_nm.min() for mo in tss.MODELOS}
    for ax, mo in zip(axs[0, :2], tss.MODELOS):
        d = L[mo]
        ax.hexbin(d.z_nm_gt / 1000, d.z_nm / 1000, gridsize=60, bins="log", cmap="viridis", mincnt=1, extent=(-2.6, 2.6, -2.6, 2.6))
        t = np.linspace(-2.6, 2.6, 2)
        ax.plot(t, t, "w-", lw=0.8)
        ax.fill_between(t, t - 0.3, t + 0.3, color="w", alpha=0.15)
        ax.axhline(zmin[mo] / 1000, color="r", ls=":", lw=1)
        ax.text(-2.55, zmin[mo] / 1000 - 0.2, f"z predicha mínima {zmin[mo]:.0f} nm", color="r", fontsize=8)
        ax.set_xlabel("z verdadera [µm]  (+ hacia el objetivo)"); ax.set_ylabel("z predicha [µm]")
        ax.set_title(f"({'a' if mo == 'a45' else 'b'}) {NOMBRE_M[mo]}: detecciones a ≤ 150 nm lateral del emisor", fontsize=9.5)
    ax = axs[0, 2]
    zc = (BORDES_Z[:-1] + BORDES_Z[1:]) / 2000
    for mo in tss.MODELOS:
        for rf, ls in (("visible", "-"), ("debil", "--")):
            q = t_z[(t_z.modelo == mo) & (t_z.reflejo == rf)]
            ax.plot(zc, 100 * q.frac_grueso, ls, marker="o", ms=4, color=COL_M[mo], label=f"{NOMBRE_M[mo]}, reflejo {rf}")
    ax.set_xlabel("z verdadera [µm]"); ax.set_ylabel("% de detecciones con |dz| > 300 nm")
    ax.set_title("(c) errores gruesos por profundidad y reflejo", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[1, 0]
    fc = np.sqrt(BORDES_F[:-1] * BORDES_F[1:])
    for mo in tss.MODELOS:
        for lejos, ls in ((True, "-"), (False, "--")):
            q = t_f[(t_f.modelo == mo) & (t_f["z_menor_-2um"] == lejos)]
            ax.plot(fc, 100 * q.frac_grueso, ls, marker="o", ms=4, color=COL_M[mo],
                    label=f"{NOMBRE_M[mo]}, z {'< −2' if lejos else '≥ −2'} µm")
    ax.set_xscale("log"); ax.set_xlabel("fotones del emisor por cuadro"); ax.set_ylabel("% con |dz| > 300 nm")
    ax.set_title("(d) errores gruesos por fotones", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[1, 1]
    for mo in tss.MODELOS:
        for rf, ls in (("visible", "-"), ("debil", "--")):
            q = t_z[(t_z.modelo == mo) & (t_z.reflejo == rf)]
            ax.plot(zc, q.mediana_abs_nm, ls, marker="o", ms=4, color=COL_M[mo], label=f"{NOMBRE_M[mo]}, reflejo {rf}")
    ax.set_xlabel("z verdadera [µm]"); ax.set_ylabel("mediana de |dz| con |dz| ≤ 300 nm [nm]")
    ax.set_title("(e) error típico (sin los gruesos): P3 lo baja solo con reflejo visible", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[1, 2]
    for (fo, q), ls in zip(t_det.items(), ("-", "--")):
        ax.plot(zc, q.to_numpy(), ls, marker="o", ms=4, color="k", label=f"cuadros con detección del emisor, fotones {fo}")
    ax2 = ax.twinx()
    ax2.bar(zc, 100 * t_entr.to_numpy(), width=0.4, color="0.85", zorder=0)
    ax2.set_ylabel("% de emisores del simulador (barras)", color="0.4")
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_ylim(0, 1.05); ax.set_xlabel("z verdadera [µm]"); ax.set_ylabel("fracción de cuadros con detección")
    ax.set_title("(f) detección y densidad de emisores de entrenamiento", fontsize=9.5); ax.legend(fontsize=7.5, loc="lower center")
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_profundidad.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figura 2: clases de fallo por profundidad
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    for ax, mo in zip(axs, tss.MODELOS):
        t = t_clases_z[mo]
        fr = t.div(t.sum(1), axis=0)
        base = np.zeros(len(fr))
        for c in CLASES:
            ax.bar(zc, fr[c], 0.42, bottom=base, color=COL_CLASE[c], label=f"{c} ({int(t[c].sum())})")
            base += fr[c].to_numpy()
        for x, n in zip(zc, t.sum(1)):
            ax.text(x, 1.01, str(int(n)), ha="center", fontsize=7, color="0.4")
        ax.set_xlabel("z verdadera [µm]"); ax.set_ylim(0, 1.06)
        ax.set_title(f"{NOMBRE_M[mo]} + modo single: qué le pasa a cada cuadro evaluable", fontsize=9.5)
    axs[0].set_ylabel("fracción de cuadros"); axs[1].legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_clases.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figura 3: perfiles axiales en la columna del GT (P3 = V', A45 = V)
    idx = _indice_perfiles(P)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    Gp = G[G.modelo == "a45"].sort_values("gz")
    filas = np.array([P["C_V"][idx[(v, f)]] for v, f in zip(Gp.video_id, Gp.frame)])
    ax = axs[0]
    ax.imshow(filas / filas.max(1, keepdims=True), aspect="auto", cmap="magma", origin="lower",
              extent=(zp[0] / 1000, zp[-1] / 1000, 0, len(filas)))
    ax.plot(Gp.gz / 1000, np.arange(len(Gp)) + 0.5, "c.", ms=3, label="z verdadera")
    ax.plot((Gp.gz + Gp.dz) / 1000, np.arange(len(Gp)) + 0.5, "w|", ms=4, label="z elegida por single")
    ax.set_xlabel("z del plano [µm]"); ax.set_ylabel("cuadros con error grueso (A45 + single), ordenados por z verdadera")
    ax.set_title("(a) perfil axial de A45 (confianza «masa», normalizada) en la columna del GT", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left", labelcolor="w")
    ax = axs[1]
    rel = np.arange(-20, 21)
    Ga = G[G.modelo == "a45"]
    for nombre, sub, col in ((f"gruesos moderados, 300–{SALTO_NM:.0f} nm ({(Ga.dz.abs() <= SALTO_NM).sum()})", Ga[Ga.dz.abs() <= SALTO_NM], "#fb6a4a"),
                             (f"saltos, > {SALTO_NM:.0f} nm ({(Ga.dz.abs() > SALTO_NM).sum()})", Ga[Ga.dz.abs() > SALTO_NM], "#a50f15"),
                             ("cuadros correctos (muestra)", cor[cor.modelo == "a45"].sample(min(1000, len(cor)), random_state=0), "0.4")):
        M = []
        for r in sub.itertuples():
            c = P["C_V"][idx[(r.video_id, r.frame)]]
            k = r.k_true + rel
            M.append(np.where((k >= 0) & (k < len(c)), c[np.clip(k, 0, len(c) - 1)], np.nan))
        M = np.array(M)
        ax.plot(rel * 0.1, np.nanmedian(M, 0), color=col, lw=2, label=f"{nombre}: mediana")
        ax.fill_between(rel * 0.1, *np.nanpercentile(M, [25, 75], 0), color=col, alpha=0.2)
    ax.axhline(0.4, color="k", ls=":", lw=1); ax.text(1.2, 0.42, "umbral del postproc (0.4)", fontsize=7.5)
    ax.axvspan(-0.3, 0.3, color="#2ca02c", alpha=0.08)
    ax.set_xlabel("z del plano − z verdadera [µm]"); ax.set_ylabel("confianza «masa» en la columna del GT")
    ax.set_title("(b) ¿hay masa en la z verdadera? (A45)", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[2]
    for mo in tss.MODELOS:
        q = G[G.modelo == mo]
        x = np.sort(q.c_sec.to_numpy())
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COL_M[mo], label=f"{NOMBRE_M[mo]} ({len(x)} cuadros gruesos)")
        for nom_, sub_, ls_ in (("moderados", q[q.dz.abs() <= SALTO_NM], ":"), ("saltos", q[q.dz.abs() > SALTO_NM], "--")):
            if mo == "p3":
                x_ = np.sort(sub_.c_sec.to_numpy())
                ax.plot(x_, np.arange(1, len(x_) + 1) / len(x_), ls_, color=COL_M[mo], label=f"P3 fijo, {nom_} ({len(x_)})")
    ax.axvline(UMBRAL_SEC, color="0.4", ls="--", lw=1); ax.axvline(0.4, color="k", ls=":", lw=1)
    ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 2)
    ax.set_xlabel("confianza del máximo local a ≤ 300 nm de la z verdadera (0 = no hay)")
    ax.set_ylabel("fracción acumulada")
    ax.set_title("(c) máximos secundarios a ≤ 300 nm de la verdad\n(fuera de la ventana de supresión del pico elegido)", fontsize=9.5)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_perfiles.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figura 4: P3 (evidencia epipolar y ventana)
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
    ax = axs[0]
    q = F[(F.modelo == "p3") & F.disponible]
    for rf, col in (("visible", "#2ca02c"), ("debil", "#bcbd22")):
        s = q[(q.reflejo == rf) & (q.E_max >= E_MIN)]
        ax.plot(s.gz / 1000, s.z_E / 1000, ".", ms=2, color=col, alpha=0.4,
                label=f"reflejo {rf}: hay evidencia en {(q[q.reflejo == rf].E_max >= E_MIN).mean():.0%} de los cuadros")
    ax.plot([-2.6, 2.6], [-2.6, 2.6], "k-", lw=0.8)
    ax.set_xlabel("z verdadera [µm]"); ax.set_ylabel("z del máximo de la evidencia epipolar E [µm]")
    ax.set_title("(a) la evidencia del reflejo apunta a la z verdadera", fontsize=9.5); ax.legend(fontsize=7.5, markerscale=5)
    ax = axs[1]
    t = t_ev.groupby(level=0).sum().T if len(t_ev) else pd.DataFrame()
    orden = ["sin evidencia", "evidencia en otra z", "evidencia en z_GT, fuera de la ventana", "evidencia en z_GT, dentro de la ventana"]
    colev = ["#bdbdbd", "#fdae6b", "#de2d26", "#31a354"]
    gg = G.groupby(["modelo", "reflejo"]).ev.value_counts().unstack(fill_value=0).reindex(columns=orden, fill_value=0)
    lab = [f"{NOMBRE_M[a]}\nreflejo {b}" for a, b in gg.index]
    base = np.zeros(len(gg))
    for c, col in zip(orden, colev):
        ax.bar(range(len(gg)), gg[c], bottom=base, color=col, label=c)
        base += gg[c].to_numpy()
    ax.set_xticks(range(len(gg))); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylabel("cuadros con error grueso")
    ax.set_title(f"(b) por qué P3 no corrige los gruesos (ventana ±{int(P['K_p3'])} planos = ±{int(P['K_p3']) * 100} nm)", fontsize=9.5)
    ax.legend(fontsize=7.5)
    ax = axs[2]
    a = F[F.modelo == "a45"].set_index(["video_id", "frame"])
    b = F[F.modelo == "p3"].set_index(["video_id", "frame"])
    j = a[["dz", "reflejo", "etiqueta"]].join(b[["dz", "etiqueta"]], rsuffix="_p3")
    j = j[(j.etiqueta == "correcto") & (j.etiqueta_p3 == "correcto")]
    for rf, col in (("visible", "#2ca02c"), ("debil", "#bcbd22")):
        s = j[j.reflejo == rf]
        ax.plot(s.dz.abs(), s.dz_p3.abs() - s.dz.abs(), ".", ms=2, alpha=0.4, color=col, label=f"reflejo {rf}")
    ax.axhline(0, color="k", lw=0.8); ax.axvline(R_Z, color="0.4", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(1, 5000); ax.set_ylim(-400, 400)
    ax.set_xlabel("|dz| de A45 [nm]"); ax.set_ylabel("|dz| de P3 − |dz| de A45 [nm]")
    ax.set_title("(c) P3 corrige hasta ~300 nm; más allá no mueve la z", fontsize=9.5); ax.legend(fontsize=7.5, markerscale=5)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_p3.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figura 5: distinguibilidad fisica
    fig, axs = plt.subplots(1, 4, figsize=(22, 4.9))
    ax = axs[0]
    g_ = D[D.tipo == "grueso"]
    for lejos, col in ((True, "#a50f15"), (False, "#fb6a4a")):
        s = g_[(g_.z_gt < -2000) == lejos]
        ax.scatter(s.dchi2_pred_solo.clip(1e-2), s.dchi2_pred_con.clip(1e-2), s=12, color=col,
                   label=f"z verdadera {'< −2' if lejos else '≥ −2'} µm ({len(s)})")
    for v in (25,):
        ax.axhline(v, color="0.4", ls="--", lw=0.8); ax.axvline(v, color="0.4", ls="--", lw=0.8)
    lim = [1e-2, 1e6]
    ax.plot(lim, lim, "k-", lw=0.6); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Δχ²(z predicha) con solo el real"); ax.set_ylabel("Δχ²(z predicha) con real + reflejo (la imagen)")
    ax.set_title("(a) ¿la imagen distingue la z predicha de la verdadera?", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[1]
    for tipo, col in (("grueso", "#a50f15"), ("control", "0.4")):
        for im, ls in (("con", "-"), ("solo", "--")):
            x = np.sort(D[D.tipo == tipo][f"dchi2_min_lejos_{im}"].clip(1e-2).to_numpy())
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), ls, color=col, label=f"{tipo}, {'real + reflejo' if im == 'con' else 'solo el real'}")
    ax.axvline(25, color="0.4", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("mín. Δχ² sobre todas las z a ≥ 300 nm de la verdadera"); ax.set_ylabel("fracción acumulada")
    ax.set_title("(b) ambigüedad global: la mejor z alternativa", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[2]
    for (nombre, sub), col in zip(T_PROF.groupby("franja", observed=True), ("#a50f15", "#fb6a4a")):
        ax.errorbar(np.sqrt(B_DCHI[:-1] * B_DCHI[1:])[:len(sub)], sub.p_grueso, yerr=[sub.p_grueso - sub.ic_lo, sub.ic_hi - sub.p_grueso],
                    fmt="o-", color=col, capsize=3, label=f"z verdadera {nombre}")
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("mín. Δχ² (real + reflejo) a ≥ 300 nm de la z verdadera"); ax.set_ylabel("fracción de cuadros con error grueso (P3)")
    ax.set_title("(c) a igual información, ¿falla más la red en z < −2 µm?", fontsize=9.5); ax.legend(fontsize=7.5)
    ax = axs[3]
    gsel = D.reset_index(drop=True)
    ej = gsel[(gsel.tipo == "grueso")].sort_values("z_gt").iloc[np.linspace(0, (gsel.tipo == "grueso").sum() - 1, 5).astype(int)].index
    for i, col in zip(ej, plt.cm.viridis(np.linspace(0, 0.9, len(ej)))):
        r = gsel.loc[i]
        ax.plot(curv["z_alt"] / 1000, curv["dchi2_con"][i].clip(1e-2), "-", color=col, label=f"z_GT {r.z_gt / 1000:+.2f} µm")
        ax.plot(curv["z_alt"] / 1000, curv["dchi2_solo"][i].clip(1e-2), ":", color=col)
        ax.plot(r.z_pred / 1000, max(r.dchi2_pred_con, 1e-2), "x", color=col, ms=8)
    ax.set_yscale("log"); ax.set_xlabel("z hipotética [µm]"); ax.set_ylabel("Δχ² frente a la z verdadera")
    ax.set_title("(d) ejemplos (—: real + reflejo, ···: solo el real; ×: z predicha)", fontsize=9.5); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_distinguibilidad.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figura 6: conciliacion de las RMSE z
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2), sharey=True)
    comps = list(dict.fromkeys(C.comparacion))
    for ax, met in zip(axs, dict.fromkeys(C.metrica)):
        q = C[C.metrica == met].set_index("comparacion").loc[comps]
        y = np.arange(len(q))[::-1]
        ax.errorbar(q.dif, y, xerr=[q.dif - q.ic_lo, q.ic_hi - q.dif], fmt="o", color="k", capsize=3)
        ax.axvline(0, color="0.5", lw=0.8)
        for yy, d_ in zip(y, q.dif):
            ax.text(d_, yy + 0.18, f"{d_:+.3g}", ha="center", fontsize=7.5)
        ax.set_title(met, fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axs[0].set_yticks(np.arange(len(comps))[::-1]); axs[0].set_yticklabels(comps, fontsize=8)
    fig.suptitle("Diferencias pareadas (IC 95 %, bootstrap por secuencia; 80 secuencias de evaluación, detección natural)", fontsize=10)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_errores_axiales_rmse.png", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {SALIDA}/fig_errores_axiales_*.png, tablas en {SALIDA}/")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("partes", nargs="+", choices=("perfiles", "distinguibilidad", "analisis"))
    p.add_argument("--procesos", type=int, default=12)
    a = p.parse_args()
    for parte in a.partes:
        if parte == "perfiles":
            perfiles(a.procesos)
        elif parte == "distinguibilidad":
            distinguibilidad(a.procesos)
        else:
            analisis()


if __name__ == "__main__":
    main()
