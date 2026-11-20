"""
Etapa 1 physics-informed, Paso 0 (sin entrenar). Ver
resultados/resultados_physics_informed_paso0.md.

Partes:
    isometria    P1-GT: la perdida ||M(p_hat) - M(p)||^2 con M la reflexion del espejo
                 (geometria_espejo.GeometriaEspejo) es identica a ||p_hat - p||^2 y tiene el
                 mismo gradiente (autograd, float64); con pesos por eje es una forma cuadratica
                 fija de p_hat - p (otra posicion pesada, sin informacion nueva)
    piso         piso de lectura de la representacion volumetrica de A45 (planos de 100 nm,
                 sigma_z = 1 plano, centro de masa de postproc.detectar): volumenes objetivo
                 perfectos (data/target.py) de emisores aislados (barrido de la fase sub-plano y
                 del ancho de salida) y de las escenas del test de semilla 4
    visibilidad  SNR del pixel pico de cada reflejo (PSF recortada exacta en z', fotones del
                 reflejo, fondo de la muestra, ruido de lectura) y deteccion por el detector
                 clasico fijo de la Etapa 0 (r = 2, k = 4.5); umbral de visibilidad = SNR con
                 P(deteccion) = 0.5 por regresion logistica en 2000 muestras de ENTRENAMIENTO
                 (semilla 1); se aplica al test de semilla 4 (regenerado y comprobado)
    perfiles     A45 s0 y s1 en CPU (fp32, sin entrenar) sobre el test con reflejo de semilla 4:
                 por deteccion, la columna en z (55 planos) sumada en la ventana lateral del
                 centro de masa; se comprueba que reproduce postproc.detectar
    oraculo      fusion epipolar en el dominio del volumen, sin aprendizaje:
                 P'_k = P_k [(1 - pi) + pi E_k], E_k = sum_j G(t'_j - t; sigma_t) G(z_k + s'_j; sigma_R)
                 (a 45 grados el reflejo de un real en (s, t, z_k) esta en s' = -z_k, t' = t) con
                 reflejos idealizados (GT + ruido de 17.7 nm) en tres condiciones (C1 correspondencia
                 GT, C2 reflejos visibles sin correspondencia, categorias de reflejo propio ausente /
                 ambiguo), frente a la fusion puntual con la misma evidencia y frente a la fusion D
                 real; sigma_R y pi se calibran en las imagenes 0-999, todo se reporta en 1000-1999

No modifica el modelo, el postproc, el simulador ni datos existentes. Salidas en
figuras/pinn_paso0/ y crudos en localizacion/datos/pinn_paso0/.

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/pinn_paso0.py isometria piso visibilidad perfiles oraculo
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))
import fusion_espejo as fm  # noqa: E402  (importa simulador y localizacion/metricas)
import fusion_espejo_a45 as fa  # noqa: E402

sim = fm.sim
SALIDA = AQUI / "pinn_paso0"
CRUDOS = RAIZ / "localizacion" / "datos" / "pinn_paso0"
CONFIG_A45 = RAIZ / "localizacion" / "configs" / "celula_b45fijo.yaml"
CERCA = ["datos.simulador.anillos_hacia_objetivo=true"]
TEST = fa.TESTS["con"]
SEMILLA_TEST, SEMILLA_TRAIN = 4, 1
REDES = {"A45_s0": fa.REDES["A45_s0"], "A45_s1": fa.REDES["A45_s1"]}
N_TRAIN_VIS = 2000
DET_R, DET_K = 2, 4.5                     # detector clasico de la Etapa 0 (elegido alli, fijo aqui)
SIGMA_OBS_NM = 17.7                       # sigma robusta de la triangulacion con A45 (fusion_espejo_a45, pares correctos)
SEMILLA = 20261121
CALIB, EVAL = np.arange(0, 1000), np.arange(1000, 2000)
GRID_SIGMA_R = (10.0, 18.0, 25.0, 35.0, 50.0, 70.0, 100.0, 150.0)
GRID_PI = (0.5, 0.9, 0.99, 0.999)
COLOR = {"A45": "#2a78d6", "vol": "#1baf7a", "pt": "#eb6834", "D": "#8a8984", "C1": "#6250d6"}


def _cfg_a45():
    from config import cargar_config
    return cargar_config(CONFIG_A45, CERCA)


def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "savefig.dpi": 300})
    return plt


def _guardar(fig, nombre):
    fig.savefig(SALIDA / f"{nombre}.png", bbox_inches="tight")
    fig.savefig(SALIDA / f"{nombre}.pdf", bbox_inches="tight")


# ============================================================================
# 1. Isometria (P1-GT)
# ============================================================================

def isometria():
    import torch
    sys.path.insert(0, str(RAIZ))
    from geometria_espejo import GeometriaEspejo
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(SEMILLA)
    filas = []
    for caso in range(400):
        beta = 45.0 if caso < 200 else float(rng.uniform(30, 60))
        phi = float(rng.uniform(0, 360))
        p0 = np.r_[rng.uniform(-5000, 5000, 2), 0.0]
        g = GeometriaEspejo(beta, phi, p0, -8000, 3000)
        p = np.c_[rng.uniform(-5000, 5000, (50, 2)), rng.uniform(-2500, 2500, 50)]
        ph = p + rng.normal(0, 80, p.shape)                        # predicciones con error
        n, c = torch.tensor(g.n), torch.tensor(g.p0)

        def M(q):
            return q - 2.0 * ((q - c) @ n)[:, None] * n             # p' = p - 2 [(p - p0) . n] n (torch)

        P, Ph = torch.tensor(p), torch.tensor(ph, requires_grad=True)
        dif_impl = np.abs(M(P).detach().numpy() - g.reflejar_nm(p)).max()
        L_geo = ((M(Ph) - M(P)) ** 2).sum()
        g_geo, = torch.autograd.grad(L_geo, Ph)
        Ph2 = torch.tensor(ph, requires_grad=True)
        L_pos = ((Ph2 - P) ** 2).sum()
        g_pos, = torch.autograd.grad(L_pos, Ph2)
        # pesos por eje (x, y en px, z en nm, o cualquier diagonal): forma cuadratica fija Q = R^T W^2 R
        w = torch.tensor([1 / 98.48, 1 / 98.48, 1 / 100.0])
        Ph3 = torch.tensor(ph, requires_grad=True)
        L_w = (((M(Ph3) - M(P)) * w) ** 2).sum()
        g_w, = torch.autograd.grad(L_w, Ph3)
        R = torch.tensor(g.R)
        Q = R.T @ torch.diag(w ** 2) @ R
        d = (Ph3 - P).detach()
        L_q = torch.einsum("ei,ij,ej->", d, Q, d)
        g_q = 2 * d @ Q
        filas.append(dict(caso=caso, beta=beta, phi=phi, dif_M_vs_geometria_espejo_nm=float(dif_impl),
                          L_geo=float(L_geo), L_pos=float(L_pos),
                          dif_rel_L=float(abs(L_geo - L_pos) / L_pos),
                          dif_max_grad=float((g_geo - g_pos).abs().max()),
                          grad_max=float(g_pos.abs().max()),
                          dif_rel_L_pesada_vs_Q=float(abs(L_w - L_q) / L_q),
                          dif_max_grad_pesada_vs_Q=float((g_w - g_q).abs().max()),
                          Q_distinta_de_W2=float((Q - torch.diag(w ** 2)).abs().max())))
    t = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    t.to_csv(SALIDA / "p0_isometria.csv", index=False)
    r = dict(casos=len(t), M_igual_a_geometria_espejo_max_nm=t.dif_M_vs_geometria_espejo_nm.max(),
             perdida_dif_rel_max=t.dif_rel_L.max(), gradiente_dif_abs_max=t.dif_max_grad.max(),
             gradiente_max=t.grad_max.max(), pesada_dif_rel_max=t.dif_rel_L_pesada_vs_Q.max(),
             pesada_grad_dif_max=t.dif_max_grad_pesada_vs_Q.max(), Q_menos_W2_max=t.Q_distinta_de_W2.max())
    (SALIDA / "p0_isometria_resumen.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
    ok = (r["M_igual_a_geometria_espejo_max_nm"] < 1e-8 and r["perdida_dif_rel_max"] < 1e-12
          and r["gradiente_dif_abs_max"] < 1e-8 and r["pesada_dif_rel_max"] < 1e-12)
    print("isometria:", "PASA" if ok else "FALLA")
    if not ok:
        sys.exit(1)


# ============================================================================
# 2. Piso de la representacion volumetrica
# ============================================================================

def _rejilla(cfg, sigma_z=None, sigma_xy=None):
    from data.target import RejillaVoxeles
    t = cfg.target
    if sigma_z is not None:
        t = replace(t, sigma_z_vox=sigma_z, sigma_xy_vox=sigma_xy)
    H, W = cfg.datos.simulador["H"], cfg.datos.simulador["W"]
    return RejillaVoxeles(t, H, W, tuple(cfg.datos.simulador["z_rango_nm"]))


def _leer(rej, cfg_pp, pos, valido, ids):
    """Volumen objetivo perfecto -> postproc.detectar -> detecciones con video_id."""
    import torch
    from postproc import detectar
    V = rej.target(torch.tensor(pos, dtype=torch.float32), torch.tensor(valido))
    d = detectar(V, rej, cfg_pp)
    d["video_id"] = np.asarray(ids)[d.pop("b").to_numpy()]
    d["frame"] = 0
    return d


def piso():
    import torch
    torch.set_num_threads(14)
    cfg = _cfg_a45()
    pp = cfg.postproc
    px = sim.cargar_config(TEST / "config_simulador.json").pixel_nm
    rng = np.random.default_rng(SEMILLA)
    filas_ais, filas_res = [], []
    # (a) emisores aislados: 4 por imagen, en cuadrantes (separacion > 30 px)
    for sz, sxy, n_img in ((1.0, 1.0, 2500), (1.5, 1.0, 750), (2.0, 1.0, 750), (1.0, 1.5, 750), (1.5, 1.5, 750)):
        rej_t = _rejilla(cfg, sz, sxy)
        gts, dets = [], []
        for i0 in range(0, n_img, 16):
            ids = np.arange(i0, min(i0 + 16, n_img))
            cx = np.array([24.0, 72.0, 24.0, 72.0])
            cy = np.array([24.0, 24.0, 72.0, 72.0])
            pos = np.zeros((len(ids), 4, 3))
            pos[..., 0] = cx + rng.uniform(-6, 6, (len(ids), 4))
            pos[..., 1] = cy + rng.uniform(-6, 6, (len(ids), 4))
            pos[..., 2] = rng.uniform(-2500, 2500, (len(ids), 4))
            dets.append(_leer(rej_t, pp, pos, np.ones((len(ids), 4), bool), ids))
            b, e = np.meshgrid(np.arange(len(ids)), np.arange(4), indexing="ij")
            gts.append(pd.DataFrame({"video_id": ids[b.ravel()], "frame": 0, "particle_id": e.ravel(),
                                     "x_px": pos[..., 0].ravel(), "y_px": pos[..., 1].ravel(),
                                     "z_nm": pos[..., 2].ravel(), "en_fov": True}))
        gt, det = pd.concat(gts, ignore_index=True), pd.concat(dets, ignore_index=True)
        ge, pe = fm.mloc.evaluar(det, gt, px, fm.R_XY, fm.R_Z)
        r = fm.mloc.resumen(ge, pe)
        g = ge[ge.detectado]
        fase = ((g.z_nm - rej_t.z_planos[0]) / rej_t.dz) % 1.0
        sesgo_fase = g.dz_nm.groupby(np.floor(fase * 10) / 10).mean()
        for f, v in sesgo_fase.items():
            filas_ais.append(dict(sigma_z_planos=sz, sigma_xy_vox=sxy, fase=f, sesgo_z_nm=v))
        filas_res.append(dict(conjunto="aislados", sigma_z_planos=sz, sigma_xy_vox=sxy, n=r["n_gt"], recall=r["recall"],
                              fp=r["fp"], rmse_z_nm=r["rmse_z_nm"], rmse_lat_nm=r["rmse_lat_nm"],
                              sesgo_z_nm=r["sesgo_z_nm"], max_abs_sesgo_fase_nm=float(sesgo_fase.abs().max()),
                              p99_abs_dz_nm=float(np.percentile(np.abs(g.dz_nm), 99))))
        print(filas_res[-1], flush=True)
    # (b) escenas del test de semilla 4: objetivo perfecto de los emisores evaluables (como en el entrenamiento)
    gt = pd.read_csv(TEST / "ground_truth.csv")
    gt["en_fov"] = gt.en_fov & gt.en_rango_z
    ev = gt[gt.en_fov]
    rej = _rejilla(cfg)
    dets = []
    for i0 in range(0, 2000, 16):
        ids = np.arange(i0, i0 + 16)
        grupos = [ev[ev.video_id == v][["x_px", "y_px", "z_nm"]].to_numpy() for v in ids]
        E = max(1, max(len(x) for x in grupos))
        pos, val = np.zeros((16, E, 3)), np.zeros((16, E), bool)
        for b, x in enumerate(grupos):
            pos[b, :len(x)], val[b, :len(x)] = x, True
        dets.append(_leer(rej, pp, pos, val, ids))
    det = pd.concat(dets, ignore_index=True)
    ge, pe = fm.mloc.evaluar(det, gt, px, fm.R_XY, fm.R_Z)
    r = fm.mloc.resumen(ge, pe)
    g = ge[ge.en_fov & ge.detectado]
    vec = fm.vecinos(gt.assign(x_reflejo_px=gt.x_reflejo_px, y_reflejo_px=gt.y_reflejo_px), px)[0]
    ge["d_vecino_nm"] = vec
    filas_res.append(dict(conjunto="escenas_test_semilla4", sigma_z_planos=1.0, sigma_xy_vox=1.0, n=r["n_gt"],
                          recall=r["recall"], fp=r["fp"], rmse_z_nm=r["rmse_z_nm"], rmse_lat_nm=r["rmse_lat_nm"],
                          sesgo_z_nm=r["sesgo_z_nm"], max_abs_sesgo_fase_nm=np.nan,
                          p99_abs_dz_nm=float(np.percentile(np.abs(g.dz_nm), 99))))
    gv = ge[ge.en_fov]
    for lo, hi in ((0, 300), (300, 500), (500, 1000), (1000, np.inf)):
        s = gv[(gv.d_vecino_nm >= lo) & (gv.d_vecino_nm < hi)]
        sd = s[s.detectado]
        filas_res.append(dict(conjunto=f"escenas_vecino_{lo}-{hi}nm", sigma_z_planos=1.0, sigma_xy_vox=1.0, n=len(s),
                              recall=len(sd) / max(len(s), 1), fp=np.nan,
                              rmse_z_nm=float(np.sqrt(np.mean(sd.dz_nm ** 2))) if len(sd) else np.nan,
                              rmse_lat_nm=float(np.sqrt(np.mean(sd.dx_nm ** 2 + sd.dy_nm ** 2))) if len(sd) else np.nan,
                              sesgo_z_nm=float(sd.dz_nm.mean()) if len(sd) else np.nan, max_abs_sesgo_fase_nm=np.nan,
                              p99_abs_dz_nm=float(np.percentile(np.abs(sd.dz_nm), 99)) if len(sd) else np.nan))
    print(filas_res[-5:], flush=True)
    pd.DataFrame(filas_res).to_csv(SALIDA / "p0_piso.csv", index=False)
    pd.DataFrame(filas_ais).to_csv(SALIDA / "p0_piso_fase.csv", index=False)


# ============================================================================
# 3. Visibilidad de los reflejos
# ============================================================================

def tabla_pmax(cs, K, zs):
    """p_max(z') de la PSF recortada del reflejo (centrada en un pixel) para phi = 0; se
    comprueba la invariancia en phi aparte."""
    cfg0 = replace(cs, orientacion_espejo_deg=0.0)
    psf = sim.PSFRecortada(cfg0, K)
    return np.array([psf.psf(z).max() for z in zs]), psf.fraccion


def _muestras(cfg, seed, n, banco, tz, tp, detectar_clasico=True):
    """Regenera las muestras 0..n-1 del split de semilla seed (como verificar_tests de
    a45_espejo) y devuelve, por reflejo en el FOV: SNR del pixel pico y si el detector
    clasico lo detecta; ademas las imagenes y el GT para comprobaciones."""
    from data.simulacion import config_simulador, config_muestra
    cs = config_simulador(cfg.datos, seed)
    px = cs.pixel_nm
    filas, imgs, gts = [], [], []
    for idx in range(n):
        cm = config_muestra(cfg.datos, cs, idx, 0)
        vid, gt, ex = sim.generar_video(cm, banco, idx, extra=True)
        assert gt.reflejo_en_banco.all(), f"muestra {idx}: reflejo fuera del banco (habria reintento)"
        imgs.append(vid[0])
        gts.append(gt)
        g = gt[gt.reflejo_en_fov].copy()
        if not len(g):
            continue
        pmax = np.interp(g.z_reflejo_nm.to_numpy(), tz, tp)
        i = np.clip(np.round(g.y_reflejo_px.to_numpy()).astype(int), 0, cs.H - 1)
        j = np.clip(np.round(g.x_reflejo_px.to_numpy()).astype(int), 0, cs.W - 1)
        senal = g.photons_reflejo.to_numpy() * pmax
        fondo = ex["fondo"][i, j]
        g["snr_reflejo"] = senal / np.sqrt(senal + fondo + sim._var_lectura_e2(cm))
        g["senal_pico_reflejo"] = senal
        g["fondo_px"] = fondo
        g["sep_real_reflejo_px"] = np.hypot(g.x_px - g.x_reflejo_px, g.y_px - g.y_reflejo_px)
        g["ratio_reflejo"] = cm.ratio_reflejo
        if detectar_clasico:
            e = sim.adu_a_electrones(vid[0], cm)
            man = pd.DataFrame(fm.refl.detectar_manchas(e, k=3.0, r=DET_R))
            if len(man):
                man = man[man.snr >= DET_K].reset_index(drop=True).assign(video_id=idx, frame=0)
                jj = fm.asociar(g.reset_index(drop=True).assign(video_id=idx), man, px,
                                cols=("x_reflejo_px", "y_reflejo_px", None), gcols=("x_px", "y_px", None))
                g["detectado_clasico"] = jj >= 0
            else:
                g["detectado_clasico"] = False
        filas.append(g)
        if (idx + 1) % 500 == 0:
            print(f"    {idx + 1}/{n}", flush=True)
    return pd.concat(filas, ignore_index=True), np.stack(imgs), pd.concat(gts, ignore_index=True)


def _logistica(x, y):
    """P(y) = 1 / (1 + exp(-(a + b log x))): (a, b) por maxima verosimilitud."""
    from scipy.optimize import minimize
    lx = np.log(x)

    def nll(w):
        z = w[0] + w[1] * lx
        return np.sum(np.logaddexp(0, z) - y * z)
    r = minimize(nll, np.zeros(2), method="BFGS")
    return r.x


def visibilidad():
    from data.simulacion import config_simulador
    cfg = _cfg_a45()
    t0 = time.time()
    cs_tr = config_simulador(cfg.datos, SEMILLA_TRAIN)
    print("construyendo el banco de PSF...", flush=True)
    banco = sim.BancoPSF(cs_tr)
    tz = np.arange(-7700.0, 3000.1, 20.0)
    tp, frac = tabla_pmax(cs_tr, banco.K, tz)
    # invariancia en phi del p_max de la PSF recortada
    inv = []
    for phi in (37.0, 90.0, 145.0, 255.0):
        psf = sim.PSFRecortada(replace(cs_tr, orientacion_espejo_deg=phi), banco.K)
        for z in (-6000.0, -4000.0, -2500.0, -1000.0, 0.0):
            inv.append(dict(phi=phi, z_nm=z, pmax=psf.psf(z).max(), pmax_phi0=np.interp(z, tz, tp)))
    inv = pd.DataFrame(inv).assign(dif_rel=lambda d: (d.pmax - d.pmax_phi0).abs() / d.pmax_phi0)
    inv.to_csv(SALIDA / "p0_visibilidad_invariancia_phi.csv", index=False)
    print(f"p_max invariante en phi: dif. relativa max {inv.dif_rel.max():.3f}; fraccion de pupila {frac:.3f}", flush=True)
    pd.DataFrame({"z_reflejo_nm": tz, "pmax": tp}).to_csv(SALIDA / "p0_visibilidad_pmax.csv", index=False)

    print("entrenamiento (semilla 1), 2000 muestras...", flush=True)
    tr, _, _ = _muestras(cfg, SEMILLA_TRAIN, N_TRAIN_VIS, banco, tz, tp)
    a, b = _logistica(tr.snr_reflejo.to_numpy(), tr.detectado_clasico.to_numpy(float))
    snr50 = float(np.exp(-a / b))
    snr90 = float(np.exp((np.log(9) - a) / b))
    print(f"umbral: SNR50 = {snr50:.3f} (SNR90 = {snr90:.3f}); logistica a = {a:.3f}, b = {b:.3f}", flush=True)

    print("test (semilla 4), regenerado...", flush=True)
    te, imgs, gte = _muestras(cfg, SEMILLA_TEST, 2000, banco, tz, tp)
    img0 = np.load(TEST / "imagenes.npy", mmap_mode="r")
    iguales_img = bool(np.array_equal(imgs, img0[:, 0]))
    gt0 = pd.read_csv(TEST / "ground_truth.csv", float_precision="round_trip")
    cols = [c for c in gt0.columns if c in gte.columns]
    num = [c for c in cols if gte[c].dtype.kind == "f"]
    iguales_gt = (len(gt0) == len(gte) and all(gte[c].equals(gt0[c]) for c in cols if c not in num)
                  and all(np.allclose(gte[c], gt0[c], rtol=1e-12, atol=1e-9) for c in num))
    print(f"test regenerado: imagenes identicas {iguales_img}, GT identico {iguales_gt}", flush=True)
    if not (iguales_img and iguales_gt):
        sys.exit("el test regenerado no coincide con el guardado")
    for d, nombre in ((tr, "train"), (te, "test")):
        d["visible"] = d.snr_reflejo >= snr50
    CRUDOS.mkdir(parents=True, exist_ok=True)
    tr.to_csv(CRUDOS / "visibilidad_train.csv.gz", index=False)
    te.to_csv(CRUDOS / "visibilidad_test.csv.gz", index=False)
    filas = []
    for nombre, d in (("train", tr), ("test", te)):
        filas.append(dict(conjunto=nombre, n_reflejos_fov=len(d), frac_visible=d.visible.mean(),
                          deteccion_clasica=d.detectado_clasico.mean(),
                          deteccion_si_visible=d.detectado_clasico[d.visible].mean(),
                          deteccion_si_no_visible=d.detectado_clasico[~d.visible].mean(),
                          snr50=snr50, snr90=snr90, a=a, b=b))
    res = pd.DataFrame(filas)
    res.to_csv(SALIDA / "p0_visibilidad.csv", index=False)
    print(res.round(3).to_string(index=False))
    # curva empirica y desgloses
    bs = np.geomspace(0.2, 200, 25)
    filas = []
    for nombre, d in (("train", tr), ("test", te)):
        k = np.digitize(d.snr_reflejo, bs)
        for i in range(1, len(bs)):
            s = d[k == i]
            if len(s) >= 10:
                filas.append(dict(conjunto=nombre, snr_lo=bs[i - 1], snr_hi=bs[i], n=len(s), p_det=s.detectado_clasico.mean()))
    curva = pd.DataFrame(filas)
    curva.to_csv(SALIDA / "p0_visibilidad_curva.csv", index=False)
    desg = []
    for var, bordes in (("z_reflejo_nm", [-8000, -6000, -5000, -4000, -3000, -2000, -1000, 0, 3000]),
                        ("photons_reflejo", [0, 1000, 2000, 4000, 8000, 16000, 40000]),
                        ("sep_real_reflejo_px", [0, 3, 7, 15, 30, 200])):
        k = np.digitize(te[var], bordes[1:-1])
        for i in range(len(bordes) - 1):
            s = te[k == i]
            desg.append(dict(variable=var, lo=bordes[i], hi=bordes[i + 1], n=len(s), frac_visible=s.visible.mean(),
                             deteccion_clasica=s.detectado_clasico.mean()))
    pd.DataFrame(desg).to_csv(SALIDA / "p0_visibilidad_desglose.csv", index=False)
    plt = _estilo()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for nombre, mk in (("train", "o"), ("test", "s")):
        c = curva[curva.conjunto == nombre]
        ax.plot(np.sqrt(c.snr_lo * c.snr_hi), c.p_det, mk, ms=4, label=f"empirica ({nombre})",
                color="#2a78d6" if nombre == "train" else "#0b3f7a", mfc="white" if nombre == "test" else None)
    xs = np.geomspace(0.2, 200, 200)
    ax.plot(xs, 1 / (1 + np.exp(-(a + b * np.log(xs)))), color="#eb6834", label="logistica (train)")
    ax.axvline(snr50, color="#52514e", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("SNR del pixel pico del reflejo")
    ax.set_ylabel("P(deteccion clasica, r = 2, k = 4.5)")
    ax.set_title(f"umbral de visibilidad SNR50 = {snr50:.2f}", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1]
    d = pd.DataFrame(desg)
    d = d[d.variable == "z_reflejo_nm"]
    ax.bar(np.arange(len(d)), d.frac_visible, color="#2a78d6", width=0.6)
    ax.set_xticks(np.arange(len(d)), [f"{lo/1000:.0f}..{hi/1000:.0f}" for lo, hi in zip(d.lo, d.hi)], fontsize=7)
    ax.set_xlabel("z' del reflejo [um] (test)")
    ax.set_ylabel("fraccion visible")
    fig.tight_layout()
    _guardar(fig, "fig_p0_visibilidad")
    plt.close(fig)
    print(f"visibilidad lista ({time.time() - t0:.0f} s)")


# ============================================================================
# 4. Perfiles en z de A45 (CPU, sin entrenar)
# ============================================================================

def extraer_perfiles(p, rejilla, cfg_pp):
    """Mismos pasos que postproc.detectar (maximos, empates, centro de masa, umbral) y,
    por deteccion, la columna completa en z sumada en la ventana lateral del centro de masa."""
    import torch
    import torch.nn.functional as F
    from postproc import masa_gaussiana, _empates
    rz, rxy = int(cfg_pp.radio_z_planos), int(cfg_pp.radio_xy_vox)
    cz, cxy = int(cfg_pp.radio_cm_z_planos), int(cfg_pp.radio_cm_xy_vox)
    n_ventana = (2 * cz + 1) * (2 * cxy + 1) ** 2
    masa_ref = masa_gaussiana(rejilla, cfg_pp)
    pico_min = cfg_pp.umbral * masa_ref / n_ventana
    maximo = F.max_pool3d(p[:, None], (2 * rz + 1, 2 * rxy + 1, 2 * rxy + 1), stride=1, padding=(rz, rxy, rxy))[:, 0]
    cand = (p == maximo) & (p > 0) & (p >= pico_min)
    b, k, u, v = cand.nonzero(as_tuple=True)
    pico = p[b, k, u, v]
    queda = ~_empates(b, k, u, v, pico, rz, rxy)
    b, k, u, v = b[queda], k[queda], u[queda], v[queda]
    pp = F.pad(p, (cxy, cxy, cxy, cxy, 0, 0))
    du, dv = torch.meshgrid(torch.arange(-cxy, cxy + 1), torch.arange(-cxy, cxy + 1), indexing="ij")
    du, dv = du.reshape(-1), dv.reshape(-1)
    col = pp[b[:, None], :, u[:, None] + cxy + du, v[:, None] + cxy + dv]      # (n, ventana_xy, Nz)
    perfil = col.sum(1)                                                       # (n, Nz)
    lat = pp[b[:, None], :, u[:, None] + cxy + du, v[:, None] + cxy + dv]      # mismos datos para el cm lateral
    Nz = p.shape[1]
    kk = torch.arange(Nz)
    ventana = (kk[None] - k[:, None]).abs() <= cz
    w = lat * ventana[:, None, :]
    masa = w.sum((1, 2))
    kc = k + (perfil * ventana * (kk[None] - k[:, None])).sum(1) / masa
    uc = u + (w.sum(2) * du[None]).sum(1) / masa
    vc = v + (w.sum(2) * dv[None]).sum(1) / masa
    conf = masa / masa_ref
    q = conf >= cfg_pp.umbral
    x, y, z = rejilla.desde_voxel(vc[q].double(), uc[q].double(), kc[q].double())
    return (b[q].numpy(), x.numpy(), y.numpy(), z.numpy(), conf[q].double().numpy(), k[q].numpy(),
            perfil[q].double().numpy())


def perfiles():
    import torch
    from utils import cargar_modelo
    from infer import leer_entradas, camara_de, predecir
    from postproc import detectar
    torch.set_num_threads(14)
    CRUDOS.mkdir(parents=True, exist_ok=True)
    e = leer_entradas([str(TEST)])[0]
    filas_chk = []
    for red, carpeta in REDES.items():
        t0 = time.time()
        modelo, cfg, rej = cargar_modelo(carpeta / "mejor.pt", "cpu")
        cs = camara_de(e, cfg)
        partes, perf = [], []
        dif_max, n_ref = 0.0, 0
        for i0 in range(0, 2000, 16):
            ids = np.arange(i0, min(i0 + 16, 2000))
            with torch.no_grad():
                V = predecir(modelo, np.asarray(e["imagenes"][ids]), cfg, cs, "cpu", "no", e["geometria"].iloc[ids])
            b, x, y, z, conf, k0, P = extraer_perfiles(V, rej, cfg.postproc)
            ref = detectar(V, rej, cfg.postproc).sort_values(["b", "x_px", "y_px"]).reset_index(drop=True)
            mine = pd.DataFrame({"b": b, "x_px": x, "y_px": y, "z_nm": z, "conf": conf}).sort_values(["b", "x_px", "y_px"])
            assert len(ref) == len(mine), "la extraccion no reproduce postproc.detectar"
            dif_max = max(dif_max, float(np.abs(ref[["x_px", "y_px", "z_nm", "conf"]].to_numpy()
                                                - mine[["x_px", "y_px", "z_nm", "conf"]].to_numpy()).max()) if len(ref) else 0.0)
            n_ref += len(ref)
            partes.append(pd.DataFrame({"video_id": ids[b], "frame": 0, "x_px": x, "y_px": y, "z_nm": z, "conf": conf, "k0": k0}))
            perf.append(P)
            if (i0 // 16) % 25 == 0:
                print(f"  {red}: {i0 + len(ids)}/2000 ({time.time() - t0:.0f} s)", flush=True)
        det = pd.concat(partes, ignore_index=True)
        P = np.concatenate(perf)
        det.to_csv(CRUDOS / f"detecciones_cpu_{red}.csv.gz", index=False)
        np.save(CRUDOS / f"perfiles_{red}.npy", P.astype(np.float32))
        # concordancia con las predicciones de la evaluacion local (GPU, fp16)
        pr = pd.read_csv(carpeta / f"evaluacion_local_{TEST.name}" / "predicciones.csv")
        j = _vecino(det, pr)
        ok = j >= 0
        filas_chk.append(dict(red=red, n_cpu=len(det), n_gpu=len(pr), emparejadas=int(ok.sum()),
                              dif_max_vs_detectar=dif_max,
                              dz_mediana_abs_nm=float(np.median(np.abs(det.z_nm[ok].to_numpy() - pr.z_nm.to_numpy()[j[ok]]))),
                              dz_max_abs_nm=float(np.max(np.abs(det.z_nm[ok].to_numpy() - pr.z_nm.to_numpy()[j[ok]]))),
                              segundos=round(time.time() - t0)))
        print(filas_chk[-1], flush=True)
    pd.DataFrame(filas_chk).to_csv(SALIDA / "p0_perfiles_concordancia.csv", index=False)


def _vecino(a, b, tol_px=0.5):
    """Indice en b de la deteccion del mismo video mas cercana a cada fila de a (lateral
    <= tol_px; -1 si no hay)."""
    out = np.full(len(a), -1)
    gb = b.groupby("video_id").indices
    for v, ia in a.groupby("video_id").indices.items():
        ib = gb.get(v)
        if ib is None:
            continue
        d = np.hypot(a.x_px.to_numpy()[ia, None] - b.x_px.to_numpy()[None, ib],
                     a.y_px.to_numpy()[ia, None] - b.y_px.to_numpy()[None, ib])
        m = d.argmin(1)
        ok = d[np.arange(len(ia)), m] <= tol_px
        out[ia[ok]] = ib[m[ok]]
    return out


# ============================================================================
# 5. Oraculo epipolar en el dominio del volumen
# ============================================================================

def lectura_cm(P, k_centro, cz=2):
    """z por centro de masa del perfil P (n, Nz) en k_centro +- cz (como postproc)."""
    n, Nz = P.shape
    kk = np.arange(Nz)
    vent = np.abs(kk[None] - k_centro[:, None]) <= cz
    w = P * vent
    return k_centro + (w * (kk[None] - k_centro[:, None])).sum(1) / np.maximum(w.sum(1), 1e-30)


class Boot:
    def __init__(self, n_boot=2000, semilla=SEMILLA):
        rng = np.random.default_rng(semilla)
        self.pos = {v: i for i, v in enumerate(EVAL)}
        n = len(EVAL)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def rmse(self, vid, e):
        k = np.fromiter((self.pos[v] for v in vid), int, len(vid))
        s2 = self.W @ np.bincount(k, weights=e ** 2, minlength=len(EVAL))
        s0 = self.W @ np.bincount(k, minlength=len(EVAL)).astype(float)
        return np.sqrt(s2 / np.maximum(s0, 1))


def _ic(v):
    r = v[1:]
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def preparar_oraculo(red):
    """Detecciones CPU de la red con su emisor (asociacion de dos pasos de la Etapa 0),
    perfiles, coordenadas del espejo, reflejos idealizados (GT + ruido) con su visibilidad,
    y la z de la fusion D real de fusion_espejo_a45 en las mismas detecciones."""
    fa.configurar(red)
    cfg = _cfg_a45()
    px = sim.cargar_config(TEST / "config_simulador.json").pixel_nm
    geo = fm.geometria("con")
    gt = fm.cargar_gt("con", px, geo)
    vis = pd.read_csv(CRUDOS / "visibilidad_test.csv.gz")[["video_id", "frame", "particle_id", "snr_reflejo", "visible"]]
    gt = gt.merge(vis, on=["video_id", "frame", "particle_id"], how="left", validate="1:1")
    gt["visible"] = gt.visible.fillna(False).astype(bool) & gt.reflejo_en_fov
    det = pd.read_csv(CRUDOS / f"detecciones_cpu_{red}.csv.gz")
    P = np.load(CRUDOS / f"perfiles_{red}.npy").astype(np.float64)
    i = fm.asociar_dos_pasos(det, gt, px)
    det["ig"] = i
    det["evaluable"] = (i >= 0) & gt.evaluable.to_numpy()[np.maximum(i, 0)]
    det["z_gt"] = np.where(i >= 0, gt.z_nm.to_numpy()[np.maximum(i, 0)], np.nan)
    det["s"], det["t"] = fm.st(det.x_px, det.y_px, det.video_id, geo, px)
    # reflejos idealizados: posicion GT (s', t') + ruido gaussiano de SIGMA_OBS_NM (semilla fija)
    rng = np.random.default_rng(SEMILLA)
    rf = gt[gt.reflejo_en_fov].copy()
    rf["s_obs"] = rf.s_refl_gt + rng.normal(0, SIGMA_OBS_NM, len(rf))
    rf["t_obs"] = rf.t_refl_gt + rng.normal(0, SIGMA_OBS_NM, len(rf))
    # z de la fusion D real (manchas clasicas) en las mismas detecciones
    dD = pd.read_csv(fa.CRUDOS / f"detecciones_{red}.csv.gz")
    j = _vecino(det, dD)
    det["z_D_real"] = np.where(j >= 0, dD.z_D_iv.to_numpy()[np.maximum(j, 0)], np.nan)
    det["cub_D_real"] = (j >= 0) & np.isfinite(np.where(j >= 0, dD.z_tri_D.to_numpy()[np.maximum(j, 0)], np.nan))
    det["z_A_gpu"] = np.where(j >= 0, dD.z_A.to_numpy()[np.maximum(j, 0)], np.nan)
    rej = _rejilla(cfg)
    return det, P, gt, rf, rej, px


def evidencia(det, rf, rej, sigma_R, sigma_t, condicion, margen_nm=0.0):
    """E (n, Nz): evidencia epipolar por plano. C1: solo el reflejo propio (si es visible);
    C2: todos los reflejos visibles de la imagen (sin identidad)."""
    zk = rej.z_planos
    E = np.zeros((len(det), len(zk)))
    rv = rf[rf.visible]
    grupos = rv.groupby("video_id").indices
    pid_refl = rv.particle_id.to_numpy()
    s_o, t_o = rv.s_obs.to_numpy(), rv.t_obs.to_numpy()
    pid_det = np.where(det.ig.to_numpy() >= 0, -2, -1)            # se completa abajo
    for v, idet in det.groupby("video_id").indices.items():
        ir = grupos.get(v)
        if ir is None:
            continue
        s, t = det.s.to_numpy()[idet], det.t.to_numpy()[idet]
        sr, tr_ = s_o[ir], t_o[ir]
        valido = (s[:, None] - sr[None]) > margen_nm                   # lado: s' < s
        if condicion == "C1":
            propio = det._pid.to_numpy()[idet][:, None] == pid_refl[ir][None]
            valido &= propio
        wt = np.exp(-(t[:, None] - tr_[None]) ** 2 / (2 * sigma_t ** 2)) * valido      # (nd, nr)
        gz = np.exp(-(zk[None, :] + sr[:, None]) ** 2 / (2 * sigma_R ** 2))           # (nr, Nz): s' = -z_k
        E[idet] = wt @ gz
    return E


def fusion_volumen(P, E, k0, pi, modo):
    """P' = P [(1 - pi) + pi E]; lectura por centro de masa alrededor del maximo de P'
    (local: dentro de k0 +- 3 planos, el radio de postproc; global: toda la columna).
    Sin evidencia (E = 0 en toda la columna) la lectura queda en k0, como A45."""
    Pf = P * ((1 - pi) + pi * E)
    if modo == "local":
        kk = np.arange(P.shape[1])
        m = np.where(np.abs(kk[None] - k0[:, None]) <= 3, Pf, -np.inf)
        kc = m.argmax(1)
    else:
        kc = Pf.argmax(1)
    kc = np.where(E.max(1) > 0, kc, k0)
    return lectura_cm(Pf, kc)


def oraculo():
    t0 = time.time()
    boot = Boot()
    filas, filas_cal, filas_alias = [], [], []
    for red in REDES:
        det, P, gt, rf, rej, px = preparar_oraculo(red)
        det["_pid"] = np.where(det.ig >= 0, gt.particle_id.to_numpy()[np.maximum(det.ig, 0)], -1)
        k0 = det.k0.to_numpy()
        zk = rej.z_planos
        a_z = lambda kc: zk[0] + kc * rej.dz                              # noqa: E731  plano continuo -> nm
        zA = a_z(lectura_cm(P, k0))
        dif_lectura = float(np.abs(zA - det.z_nm).max())               # perfiles guardados en float32
        print(f"{red}: lectura del perfil frente a la z de la deteccion: max {dif_lectura:.2e} nm", flush=True)
        assert dif_lectura < 1e-3, "la lectura del perfil no reproduce la z de la deteccion"
        vid = det.video_id.to_numpy()
        ev = det.evaluable.to_numpy()
        cal, evl = ev & np.isin(vid, CALIB), ev & np.isin(vid, EVAL)
        zg = det.z_gt.to_numpy()
        nucleo = np.abs(zA - zg) < 300                                   # nucleo: A45 sin error grueso
        # sigma_t: entre la deteccion del real y su reflejo idealizado (pares GT, calibracion)
        pid = det._pid.to_numpy()
        rf_idx = rf.set_index(["video_id", "particle_id"])
        clave = pd.MultiIndex.from_arrays([vid, pid])
        t_ref = rf_idx.t_obs.reindex(clave).to_numpy()
        s_ref = rf_idx.s_obs.reindex(clave).to_numpy()
        vis_prop = rf_idx.visible.reindex(clave).fillna(False).to_numpy(bool) & (pid >= 0)
        sigma_t = fm.sigma_robusta((det.t.to_numpy() - t_ref)[cal & vis_prop])
        # sigma de la red por confianza (calibracion), para la fusion puntual
        tabla_A = fm.tabla_sigma(det.conf[cal], (zA - zg)[cal])
        sigA = fm.evaluar_sigma(tabla_A, det.conf.to_numpy())
        # categorias: reflejo propio visible / ambiguo / ausente
        rv = rf[rf.visible]
        amb = np.zeros(len(det), bool)
        otro_en_linea = np.zeros(len(det), bool)
        g_r = rv.groupby("video_id").indices
        for v, idet in det.groupby("video_id").indices.items():
            ir = g_r.get(v)
            if ir is None:
                continue
            s, t = det.s.to_numpy()[idet], det.t.to_numpy()[idet]
            sr, tr_, pr_ = rv.s_obs.to_numpy()[ir], rv.t_obs.to_numpy()[ir], rv.particle_id.to_numpy()[ir]
            cerca = (np.abs(t[:, None] - tr_[None]) < 3 * sigma_t) & (sr[None] < s[:, None]) \
                & (-sr[None] > rej.z_planos[0]) & (-sr[None] < rej.z_planos[-1]) & (pid[idet][:, None] != pr_[None])
            otro_en_linea[idet] = cerca.any(1)
        amb = vis_prop & otro_en_linea
        categoria = np.where(vis_prop & ~otro_en_linea, "propio_visible_unico",
                             np.where(vis_prop, "propio_visible_ambiguo",
                                      np.where(otro_en_linea, "propio_ausente_con_ajeno", "propio_ausente_sin_ajeno")))
        # aliasing del muestreo epipolar: z leida solo de la evidencia del reflejo propio sin ruido
        for sR in GRID_SIGMA_R:
            m = evl & vis_prop
            rr = rf.copy()
            rr["s_obs"], rr["t_obs"] = rr.s_refl_gt, rr.t_refl_gt
            E0 = evidencia(det[m], rr, rej, sR, sigma_t, "C1")
            ok = E0.sum(1) > 0
            zE = a_z(lectura_cm(E0[ok], E0[ok].argmax(1)))
            e = zE - zg[m][ok]
            dentro = np.abs(zg[m][ok]) < 2400
            filas_alias.append(dict(red=red, sigma_R_nm=sR, n=int(dentro.sum()), rmse_nm=float(np.sqrt(np.mean(e[dentro] ** 2))),
                                    max_abs_nm=float(np.abs(e[dentro]).max())))
        # fusion puntual de referencia con la misma evidencia
        z_pt = {}
        zt_own = np.where(vis_prop, -s_ref, np.nan)                      # a 45 grados z_tri = -s'
        z_pt["C1"] = fm.fusionar(zA, sigA, zt_own, np.full(len(det), SIGMA_OBS_NM))
        jD = np.full(len(det), -1)
        rvi = rv.reset_index(drop=True)
        g_r = rvi.groupby("video_id").indices
        for v, idet in det.groupby("video_id").indices.items():
            ir = g_r.get(v)
            if ir is None:
                continue
            a, c = fm.emparejar_D(det.s.to_numpy()[idet], det.t.to_numpy()[idet], zA[idet], sigA[idet],
                                  rvi.s_obs.to_numpy()[ir], rvi.t_obs.to_numpy()[ir], np.full(len(ir), SIGMA_OBS_NM),
                                  45.0, sigma_t)
            jD[idet[a]] = ir[c]
        zt_D = np.where(jD >= 0, -rvi.s_obs.to_numpy()[np.maximum(jD, 0)], np.nan)
        z_pt["C2"] = fm.fusionar(zA, sigA, zt_D, np.full(len(det), SIGMA_OBS_NM))
        correcto_D = np.where(jD >= 0, rvi.particle_id.to_numpy()[np.maximum(jD, 0)] == pid, np.nan)
        # fusion en el volumen: calibracion de (sigma_R, pi) en 0-999, por condicion y modo
        z_vol, elegido = {}, {}
        for cond in ("C1", "C2"):
            Es = {sR: evidencia(det, rf, rej, sR, sigma_t, cond) for sR in GRID_SIGMA_R}
            for modo in ("local", "global"):
                mejor = None
                for sR in GRID_SIGMA_R:
                    for pi in GRID_PI:
                        z = a_z(fusion_volumen(P[cal], Es[sR][cal], k0[cal], pi, modo))
                        r = float(np.sqrt(np.mean((z - zg[cal]) ** 2)))
                        rn = float(np.sqrt(np.mean(((z - zg[cal]) ** 2)[nucleo[cal]])))
                        filas_cal.append(dict(red=red, condicion=cond, modo=modo, sigma_R_nm=sR, pi=pi, rmse_cal_nm=r,
                                              rmse_cal_nucleo_nm=rn))
                        if mejor is None or r < mejor[0]:
                            mejor = (r, sR, pi)
                elegido[(cond, modo)] = mejor
                z_vol[(cond, modo)] = a_z(fusion_volumen(P, Es[mejor[1]], k0, mejor[2], modo))
                # barrido de sigma_R con el pi elegido, en evaluacion (descriptivo, no se usa para elegir);
                # tambien en el nucleo con reflejo propio visible, donde la geometria puede actuar
                mv = evl & vis_prop & nucleo
                for sR in GRID_SIGMA_R:
                    z = a_z(fusion_volumen(P[evl], Es[sR][evl], k0[evl], mejor[2], modo))
                    zv = a_z(fusion_volumen(P[mv], Es[sR][mv], k0[mv], mejor[2], modo))
                    filas_alias.append(dict(red=red, sigma_R_nm=sR, condicion=cond, modo=modo, pi=mejor[2],
                                            n=int(evl.sum()), rmse_fusion_eval_nm=float(np.sqrt(np.mean((z - zg[evl]) ** 2))),
                                            n_nucleo_visible=int(mv.sum()),
                                            rmse_nucleo_visible_nm=float(np.sqrt(np.mean((zv - zg[mv]) ** 2)))))
        mv = evl & vis_prop & nucleo
        for nombre, zs in (("A45", zA), ("pt_C1", z_pt["C1"]), ("pt_C2", z_pt["C2"])):
            filas_alias.append(dict(red=red, condicion="referencia", modo=nombre, n_nucleo_visible=int(mv.sum()),
                                    rmse_nucleo_visible_nm=float(np.sqrt(np.mean((zs[mv] - zg[mv]) ** 2)))))
        print(red, {k: v for k, v in elegido.items()}, f"sigma_t = {sigma_t:.1f} nm", flush=True)

        # metricas en evaluacion, por condicion y categoria
        sistemas = {"A45": zA, "D_real": det.z_D_real.to_numpy(),
                    "pt_C1": z_pt["C1"], "vol_C1_local": z_vol[("C1", "local")], "vol_C1_global": z_vol[("C1", "global")],
                    "pt_C2": z_pt["C2"], "vol_C2_local": z_vol[("C2", "local")], "vol_C2_global": z_vol[("C2", "global")]}
        conjuntos = {"todas": np.ones(len(det), bool), "cubiertas_D_real": det.cub_D_real.to_numpy(),
                     "cubiertas_D_real_visibles": det.cub_D_real.to_numpy() & vis_prop}
        for c in ("propio_visible_unico", "propio_visible_ambiguo", "propio_ausente_con_ajeno", "propio_ausente_sin_ajeno"):
            conjuntos[c] = categoria == c
        base_ok = evl & np.isfinite(det.z_D_real.to_numpy())
        for nombre_c, mc in conjuntos.items():
            m = base_ok & mc
            if m.sum() < 10:
                continue
            eA = zA[m] - zg[m]
            vA = boot.rmse(vid[m], eA)
            for s_nombre, zs in sistemas.items():
                e = zs[m] - zg[m]
                v = boot.rmse(vid[m], e)
                r, lo, hi = _ic(v)
                d, dlo, dhi = _ic(v - vA)
                filas.append(dict(red=red, conjunto=nombre_c, sistema=s_nombre, n=int(m.sum()), rmse_nm=r, ic_lo=lo, ic_hi=hi,
                                  dif_vs_A45=d, dif_lo=dlo, dif_hi=dhi, mediana_abs_nm=float(np.median(np.abs(e))),
                                  frac_300=float(np.mean(np.abs(e) > 300)),
                                  frac_cambia_5nm=float(np.mean(np.abs(zs[m] - zA[m]) > 5)),
                                  n_nucleo=int(nucleo[m].sum()),
                                  rmse_nucleo_nm=float(np.sqrt(np.mean(e[nucleo[m]] ** 2))),
                                  n_gruesos_A45=int((~nucleo[m]).sum()),
                                  frac_gruesos_corregidos=float(np.mean(np.abs(e[~nucleo[m]]) < 300)) if (~nucleo[m]).any() else np.nan,
                                  nuevos_gruesos=int((np.abs(e[nucleo[m]]) >= 300).sum())))
        # cobertura y errores de emparejamiento de la fusion puntual C2 (D idealizada)
        m = base_ok
        filas.append(dict(red=red, conjunto="todas", sistema="pt_C2_emparejamiento", n=int(m.sum()),
                          rmse_nm=np.nan, cobertura=float(np.mean(jD[m] >= 0)),
                          incorrectos=float(np.nanmean(1 - correcto_D[m][jD[m] >= 0])),
                          frac_categoria_visible_unico=float(np.mean(categoria[m] == "propio_visible_unico")),
                          frac_categoria_visible_ambiguo=float(np.mean(categoria[m] == "propio_visible_ambiguo")),
                          frac_categoria_ausente_con_ajeno=float(np.mean(categoria[m] == "propio_ausente_con_ajeno")),
                          frac_categoria_ausente_sin_ajeno=float(np.mean(categoria[m] == "propio_ausente_sin_ajeno"))))
        # ancho del perfil de A45 (contexto del piso): segundo momento en k0 +- 3
        kk = np.arange(P.shape[1])
        vent = np.abs(kk[None] - k0[:, None]) <= 3
        w = P * vent
        mu = (w * kk[None]).sum(1) / w.sum(1)
        sd = np.sqrt((w * (kk[None] - mu[:, None]) ** 2).sum(1) / w.sum(1))
        filas.append(dict(red=red, conjunto="todas", sistema="ancho_perfil_A45_planos", n=len(sd),
                          rmse_nm=float(np.median(sd)), ic_lo=float(np.percentile(sd, 10)), ic_hi=float(np.percentile(sd, 90))))
        det.assign(categoria=categoria, **{f"z_{k}": v for k, v in sistemas.items()}).to_csv(
            CRUDOS / f"oraculo_{red}.csv.gz", index=False)
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / "p0_oraculo.csv", index=False)
    pd.DataFrame(filas_cal).to_csv(SALIDA / "p0_oraculo_calibracion.csv", index=False)
    pd.DataFrame(filas_alias).to_csv(SALIDA / "p0_oraculo_sigmaR.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.round(2).to_string(index=False))
    print(pd.DataFrame(filas_alias).round(2).to_string(index=False))
    figura_oraculo(t, pd.DataFrame(filas_alias))
    print(f"oraculo listo ({time.time() - t0:.0f} s)")


def figura_oraculo(t, alias):
    plt = _estilo()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    a = alias[alias.condicion.isna()]
    for red, mk in (("A45_s0", "o"), ("A45_s1", "s")):
        s = a[a.red == red]
        ax.plot(s.sigma_R_nm, s.rmse_nm, mk + "-", color=COLOR["C1"], ms=4, label=red)
    ax.axhline(SIGMA_OBS_NM, color="#52514e", ls=":", lw=1)
    ax.text(10, SIGMA_OBS_NM + 1, "ruido de la observacion (17.7 nm)", fontsize=7, color="#52514e")
    ax.set_xscale("log")
    ax.set_xlabel("ancho de la evidencia $\\sigma_R$ [nm]")
    ax.set_ylabel("RMSE z [nm]")
    ax.set_title("a) z leida solo de la evidencia (reflejo propio sin ruido),\nplanos cada 100 nm", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    b = alias[alias.condicion.isin(["C1", "C2"]) & (alias.modo == "local")]
    for red, mk in (("A45_s0", "o"), ("A45_s1", "s")):
        for cond, col in (("C1", COLOR["vol"]), ("C2", "#0d6b4a")):
            s = b[(b.red == red) & (b.condicion == cond)]
            ax.plot(s.sigma_R_nm, s.rmse_nucleo_visible_nm, mk + "-", color=col, ms=4,
                    label=f"volumen {cond}, local" if red == "A45_s0" else None)
    ref = alias[alias.condicion == "referencia"].groupby("modo").rmse_nucleo_visible_nm.mean()
    for nombre, col, ls in (("pt_C1", COLOR["pt"], "--"), ("pt_C2", COLOR["pt"], ":")):
        ax.axhline(ref[nombre], color=col, ls=ls, lw=1.2, label=f"puntual {nombre[-2:]} (media de semillas)")
    ax.set_xscale("log")
    ax.set_xlabel("ancho de la evidencia $\\sigma_R$ [nm]")
    ax.set_ylabel("RMSE z [nm]")
    ax.set_title(f"b) Nucleo con reflejo propio visible (A45: {ref['A45']:.0f} nm)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    sis = ["A45", "D_real", "pt_C1", "vol_C1_local", "pt_C2", "vol_C2_local", "vol_C2_global"]
    for i, red in enumerate(("A45_s0", "A45_s1")):
        s = t[(t.red == red) & (t.conjunto == "cubiertas_D_real_visibles")].set_index("sistema")
        for j, nombre in enumerate(sis):
            f = s.loc[nombre]
            ax.errorbar(j + (i - 0.5) * 0.25, f.rmse_nm, yerr=[[f.rmse_nm - f.ic_lo], [f.ic_hi - f.rmse_nm]],
                        fmt="o" if i == 0 else "s", color="#2a78d6" if i == 0 else "#0b3f7a", ms=5, capsize=2,
                        label=red if j == 0 else None)
    ax.set_xticks(range(len(sis)), sis, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("RMSE z [nm] (IC 95 %)")
    ax.set_title("c) Cubiertas por la fusion D real con reflejo propio visible", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _guardar(fig, "fig_p0_oraculo")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("partes", nargs="+", choices=["isometria", "piso", "visibilidad", "perfiles", "oraculo"])
    a = p.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    for parte in a.partes:
        {"isometria": isometria, "piso": piso, "visibilidad": visibilidad, "perfiles": perfiles,
         "oraculo": oraculo}[parte]()


if __name__ == "__main__":
    main()
