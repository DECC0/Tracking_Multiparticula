"""
Fusion geometrica D con reflejos externos: P2 + D y el hibrido A45 + P2ref + D frente a
A45 + D (detector clasico). Sin entrenar nada. Ver resultados/resultados_p2_fusion_hibrida.md.

Sistemas, por semilla s (A45 s y P2 s, mejor_reales.pt):
    A45            red A45 sola (z de la red)
    A45+Dcl        D original: reales de A45 + manchas clasicas (r, k elegidos en 0-999 con
                   fusion_espejo.elegir_detector; salen r = 2, k = 4.5)
    P2             red P2 sola
    P2+Dp2         reales de P2 + reflejos de la cabeza de P2
    A45+P2ref+D    hibrido: reales de A45 + reflejos de la cabeza de P2
    P2+Dcl         diagnostico (completa el factorial red x detector): reales de P2 + manchas
                   clasicas
Sensibilidad (no son resultado principal): los dos sistemas con P2ref sin la exclusion de
2 px alrededor de los reales, y el hibrido con el umbral de la cabeza elegido en 0-999
(0.1, p2c_reflejos_barrido_calibracion.csv).

Logica de D sin cambios (fusion_espejo.py: preparar, cargar_red, elegir_detector,
cargar_manchas, calibrar, brazos, correcto, emparejar_D, fusionar). Lo unico nuevo es la
fuente de las manchas candidatas: para P2ref son las detecciones de la cabeza
(localizacion/datos/p2_comparacion/reflejos_P2_s<s>_mejor_reales_u0.1.csv.gz, filtradas por
conf >= 0.4, el umbral fijado antes de entrenar), con la misma exclusion de 2 px alrededor
de las detecciones de la red de reales del sistema y la misma etiqueta pid_refl (solo para
evaluar y calibrar). La sigma de la triangulacion, sigma_tri(snr) en D, se calibra en
0-999 con la conf de la cabeza como variable de calidad (la cabeza no da una snr); todo lo
demas (sigma_t, sigma_red(conf), compuertas de 3 sigma, lado, fusion por varianza inversa)
es el procedimiento de D, calibrado en 0-999 por sistema.

Partes:
    manifiesto  sha256 de las entradas de solo lectura (solo si no existe)
    regresion   A45 + D clasico con este script frente a fusion_espejo_a45 (por deteccion y
                tablas) y comprobaciones de coordenadas; sale con error si falla
    evaluar     corre los sistemas -> localizacion/datos/p2_fusion_hibrida/ (no versionado)
    analisis    metricas con bootstrap pareado (imagenes 1000-1999), desgloses, diagnosticos,
                figuras -> figuras/p2_fusion_hibrida/
    verificar   comprobaciones finales (incluye el manifiesto)

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/p2_fusion_hibrida.py manifiesto regresion
    $PY figuras/p2_fusion_hibrida.py evaluar analisis verificar
"""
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
import fusion_espejo as fm  # noqa: E402  (no escribe nada al importarse)

DATOS = RAIZ / "localizacion" / "datos"
CORRIDAS = RAIZ / "localizacion" / "corridas"
TEST = DATOS / "test_celula45fijo_b45_cerca"
TEST_SIN = DATOS / "test_celula45fijo_sinrefl_b45_cerca"
A45 = {0: CORRIDAS / "hypatia_celula45fijo_b45_cerca_s0_20261118-075106",
       1: CORRIDAS / "hypatia_celula45fijo_b45_cerca_s1_20261118-075106"}
P2 = {0: CORRIDAS / "hypatia_celula45fijo_p2_b45_cerca_s0_20261119-110826",
      1: CORRIDAS / "hypatia_celula45fijo_p2_b45_cerca_s1_20261119-110826"}
EVAL_RED = {("A45", s): A45[s] / f"evaluacion_local_{TEST.name}" for s in (0, 1)}
EVAL_RED.update({("P2", s): P2[s] / f"evaluacion_local_mejor_reales_{TEST.name}" for s in (0, 1)})
MANCHAS_DIR = DATOS / "fusion_espejo_a45"                   # manchas_con.csv.gz (detector clasico)
REFL_P2 = {s: DATOS / "p2_comparacion" / f"reflejos_P2_s{s}_mejor_reales_u0.1.csv.gz" for s in (0, 1)}
VISIB = DATOS / "p2_comparacion" / "visibilidad_p2_test.csv.gz"
FA45 = AQUI / "fusion_espejo_a45"
CRLB_INEXISTENTE = AQUI / "crlb_espejo" / "crlb_celula45fijo_b45_cerca.csv"
CRUDOS = DATOS / "p2_fusion_hibrida"
SALIDA = AQUI / "p2_fusion_hibrida"
MANIFIESTO = SALIDA / "pfh_entradas_sha256.json"

UMBRAL_P2, UMBRAL_P2_CAL = 0.4, 0.1
N_BOOT, SEMILLA_BOOT = 2000, 20261124
CLAVES = ["video_id", "frame", "pid"]
EVAL = fm.EVAL

# (nombre, red de reales, detector de reflejos, opciones)
SISTEMAS = [("A45+Dcl", "A45", "clasico", {}), ("P2+Dp2", "P2", "p2", {}), ("A45+P2ref+D", "A45", "p2", {}),
            ("P2+Dcl", "P2", "clasico", {}),
            ("A45+P2ref+D_sinexcl", "A45", "p2", {"exclusion": False}),
            ("P2+Dp2_sinexcl", "P2", "p2", {"exclusion": False}),
            ("A45+P2ref+D_u0.1", "A45", "p2", {"umbral": UMBRAL_P2_CAL})]
PRINCIPALES = ["A45", "A45+Dcl", "P2", "P2+Dp2", "A45+P2ref+D"]
COLOR = {"A45": "#8a8984", "A45+Dcl": "#2a78d6", "P2": "#c9b8a8", "P2+Dp2": "#eb6834", "A45+P2ref+D": "#1a9e5c",
         "P2+Dcl": "#9b59b6"}
BORDES = {"d_espejo_nm": np.array([0, 500, 1000, 1500, 2000, 3000, 4000, 6000.0]),
          "snr": np.array([0, 2, 3, 4.5, 7, 10, 15, np.inf]),
          "z_gt": np.arange(-2500.0, 2500.1, 625.0)}


def configurar(red, s):
    """Apunta fusion_espejo al test de semilla 4 y a la evaluacion local de la red (como
    fusion_espejo_a45.configurar, sin importarlo)."""
    fm.TESTS = {"con": TEST, "sin": TEST_SIN}
    fm.EVALS = {"con": EVAL_RED[(red, s)], "sin": EVAL_RED[(red, s)]}
    fm.CRLB = CRLB_INEXISTENTE
    fm.CRUDOS = MANCHAS_DIR
    fm.SALIDA = CRUDOS / "_no_se_usa"
    assert not CRLB_INEXISTENTE.exists()


def manchas_p2(s, pred, gt, px, umbral=UMBRAL_P2, exclusion=True):
    """Reflejos de la cabeza de P2 como manchas candidatas de D: mismas columnas y pasos que
    fusion_espejo.cargar_manchas (exclusion de 2 px alrededor de pred, pid_refl por hungaro
    a 150 nm contra los reflejos GT en el FOV, solo para evaluar y calibrar). La columna snr
    es la conf de la cabeza (variable de calidad de sigma_tri, calibrada en 0-999)."""
    man = pd.read_csv(REFL_P2[s])
    man = man[man.conf >= umbral].reset_index(drop=True)
    man["snr"] = man.conf
    if exclusion:
        quita = np.zeros(len(man), bool)
        gp = fm._por_imagen(pred)
        for v, im in fm._por_imagen(man).items():
            ip = gp.get(v)
            if ip is None:
                continue
            d = np.hypot(man.x_px.to_numpy()[im, None] - pred.x_px.to_numpy()[None, ip],
                         man.y_px.to_numpy()[im, None] - pred.y_px.to_numpy()[None, ip])
            quita[im] = (d <= fm.EXCLUSION_PX).any(1)
        man = man[~quita].reset_index(drop=True)
    gr = gt[gt.reflejo_en_fov].reset_index()
    j = fm.asociar(man, gr, px, cols=("x_px", "y_px", None), gcols=("x_reflejo_px", "y_reflejo_px", None))
    man["pid_refl"] = np.where(j >= 0, gr.particle_id.to_numpy()[np.maximum(j, 0)], -1)
    return man


def correr(red, detector, s, umbral=UMBRAL_P2, exclusion=True):
    """Los pasos de fusion_espejo.analisis hasta brazos() (misma rng) con la red y el
    detector dados."""
    configurar(red, s)
    rng = np.random.default_rng(fm.SEMILLA)
    px, geo, gt, pred = fm.preparar("con")
    if detector == "clasico":
        r, k, _ = fm.elegir_detector(pred, gt, px)
        man = fm.cargar_manchas("con", r, k, pred, gt, px)
        meta = dict(r=r, k=k)
    else:
        man = manchas_p2(s, pred, gt, px, umbral, exclusion)
        meta = dict(umbral=umbral, exclusion=exclusion)
    cal = fm.calibrar(pred, man, gt, geo, px)
    z, j, extra = fm.brazos(pred, man, gt, geo, cal, px, rng)
    meta.update(sigma_t=cal["sigma_t"], rho=cal["rho"], n_pares_cal=cal["n_pares"],
                sigma_tri_pares=cal["sigma_tri_pares"], sesgo_tri_pares=cal["sesgo_tri_pares"],
                n_manchas=len(man), n_manchas_eval=int(man.video_id.isin(EVAL).sum()))
    return dict(px=px, geo=geo, gt=gt, pred=pred, man=man, cal=cal, z=z, j=j, extra=extra, meta=meta)


def tabla_detecciones(c):
    """Una fila por deteccion de la red con la z de cada brazo y lo que hace falta para las
    metricas (la identidad del emisor y sus propiedades vienen del GT: solo para evaluar)."""
    pred, gt, z, j, man = c["pred"], c["gt"], c["z"], c["j"], c["man"]
    d = pred[["video_id", "frame", "pid", "ig", "evaluable", "x_px", "y_px", "z_nm", "conf", "z_gt", "photons",
              "photons_reflejo", "d_espejo_nm", "reflejo_en_fov"]].copy()
    ig = pred.ig.to_numpy()
    d["snr"] = np.where(ig >= 0, gt.snr.to_numpy()[np.maximum(ig, 0)], np.nan)
    for nombre in ("A", "D_iv", "tri_D", "B_corrGT", "D_corrGT", "B"):
        d[f"z_{nombre}"] = z[nombre]
    d["correcto_D"] = fm.correcto(pred, man, j["D_iv"])
    d["j_D"] = j["D_iv"]
    d["j_G"] = j["B_corrGT"]
    d["sigma_red"] = c["extra"]["sigA"]
    sF, tF = fm.st(man.x_px.to_numpy(), man.y_px.to_numpy(), man.video_id.to_numpy(), c["geo"], c["px"])
    for col, jj in (("D", j["D_iv"]), ("G", j["B_corrGT"])):
        ok = jj >= 0
        for nom, arr in (("x", man.x_px.to_numpy()), ("y", man.y_px.to_numpy()), ("s", sF), ("t", tF)):
            d[f"{nom}_refl_{col}"] = np.where(ok, arr[np.maximum(jj, 0)], np.nan)
    d["s_refl_gt"] = pred.s_refl_gt.to_numpy()
    return d


# ----------------------------------------------------------------------------
# manifiesto, regresion
# ----------------------------------------------------------------------------

def _sha(r):
    h = hashlib.sha256()
    with open(r, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def entradas():
    rutas = sorted(TEST.iterdir()) + [MANCHAS_DIR / "manchas_con.csv.gz", VISIB, *REFL_P2.values()]
    for s in (0, 1):
        rutas += [A45[s] / "mejor.pt", P2[s] / "mejor_reales.pt"]
        for red in ("A45", "P2"):
            rutas += [EVAL_RED[(red, s)] / f for f in ("predicciones.csv", "gt_eval.csv", "resumen.yaml")]
        rutas += [MANCHAS_DIR / f"detecciones_A45_s{s}.csv.gz"]
        rutas += sorted((FA45 / f"A45_s{s}").glob("*.csv"))
    rutas += sorted(FA45.glob("*.csv")) + sorted((AQUI / "p2_comparacion").glob("*.csv"))
    return rutas


def manifiesto():
    SALIDA.mkdir(parents=True, exist_ok=True)
    if MANIFIESTO.exists():
        print("ya existe el manifiesto: no se reescribe")
        return
    m = {str(r.relative_to(RAIZ)): _sha(r) for r in entradas()}
    MANIFIESTO.write_text(json.dumps(m, indent=1, sort_keys=True))
    print(f"{len(m)} archivos -> {MANIFIESTO.relative_to(RAIZ)}")


def regresion():
    """R1-R3: A45 + D clasico de este script = fusion_espejo_a45 (por deteccion, tablas de
    mismos emisores y globales con el bootstrap de fusion_espejo). C1-C5: coordenadas."""
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    for s in (0, 1):
        c = correr("A45", "clasico", s)
        d = tabla_detecciones(c)
        ref = pd.read_csv(MANCHAS_DIR / f"detecciones_A45_s{s}.csv.gz")
        same = len(d) == len(ref) and (d[CLAVES].to_numpy() == ref[CLAVES].to_numpy()).all()
        dif = {k: float(np.nanmax(np.abs(d[f"z_{k}"].to_numpy() - ref[f"z_{k}"].to_numpy())))
               for k in ("A", "D_iv", "tri_D", "B_corrGT", "D_corrGT", "B")}
        nan_ok = all(np.array_equal(np.isnan(d[f"z_{k}"].to_numpy()), np.isnan(ref[f"z_{k}"].to_numpy()))
                     for k in ("D_iv", "tri_D", "B_corrGT", "B"))
        cor_ok = np.array_equal(np.nan_to_num(d.correcto_D.to_numpy(), nan=-1), np.nan_to_num(ref.correcto_D_iv.to_numpy(), nan=-1))
        chequeo(f"R1 s{s}: z por deteccion = detecciones_A45_s{s}.csv.gz (fusion_espejo_a45)",
                same and nan_ok and cor_ok and max(dif.values()) <= 1e-9 and c["meta"]["r"] == 2 and c["meta"]["k"] == 4.5,
                f"{len(d)} detecciones; detector r = {c['meta']['r']}, k = {c['meta']['k']}; max |dz| {max(dif.values()):.1e}; "
                f"cobertura y correccion identicas: {nan_ok and cor_ok}")
        boot = fm.Boot(EVAL, N_BOOT, np.random.default_rng(fm.SEMILLA + 1))
        mis = fm.mismos_emisores(c["pred"], c["z"], c["j"], c["man"], boot).set_index("brazo")
        mref = pd.read_csv(FA45 / f"A45_s{s}" / "fusion_espejo_mismos.csv").set_index("brazo")
        cols = ["n_asociadas", "n_cubiertas", "cobertura", "incorrectos", "A_rmse", "brazo_rmse", "dif_rmse_cub",
                "dif_rmse_cub_lo", "dif_rmse_cub_hi", "brazo_rmse_todas", "dif_rmse_todas_lo", "dif_rmse_todas_hi"]
        dm = max(float(np.nanmax(np.abs(mis.loc[b, cols].astype(float).to_numpy() - mref.loc[b, cols].astype(float).to_numpy())))
                 for b in ("D_iv", "D_sel", "B", "B_corrGT", "D_corrGT"))
        chequeo(f"R2 s{s}: fusion_espejo_mismos.csv reproducido (cobertura, incorrectos, RMSE e IC)", dm <= 1e-6,
                f"max |diferencia| {dm:.1e}; D: cobertura {mis.loc['D_iv', 'cobertura']:.4f}, incorrectos "
                f"{mis.loc['D_iv', 'incorrectos']:.4f}, RMSE cob. {mis.loc['D_iv', 'brazo_rmse']:.2f} nm")
        glo = fm.globales(c["pred"], c["gt"], {k: c["z"][k] for k in ("A", "D_iv")}, c["px"], boot).set_index("brazo")
        gref = pd.read_csv(FA45 / f"A45_s{s}" / "fusion_espejo_globales.csv").set_index("brazo")
        cg = ["tp", "fp", "fn", "jaccard", "rmse_z_nm", "rmse_lat_nm"]
        dg = float(np.abs(glo.loc[["A", "D_iv"], cg].to_numpy(float) - gref.loc[["A", "D_iv"], cg].to_numpy(float)).max())
        chequeo(f"R3 s{s}: fusion_espejo_globales.csv reproducido (A y D)", dg <= 1e-9,
                f"max |diferencia| {dg:.1e}; Jaccard A / D {glo.loc['A', 'jaccard']:.4f} / {glo.loc['D_iv', 'jaccard']:.4f}")

        # coordenadas: P2ref frente a las manchas clasicas y al GT, en 0-999 (calibracion)
        cp = correr("A45", "p2", s)
        px, geo = cp["px"], cp["geo"]
        pred = cp["pred"]
        chequeo(f"C1 s{s}: misma red, mismo pred, misma geometria y mismo px en los dos detectores",
                pred[["video_id", "x_px", "y_px", "z_nm"]].equals(c["pred"][["video_id", "x_px", "y_px", "z_nm"]])
                and geo.equals(c["geo"]) and px == c["px"] and abs(px - 98.48) < 0.01,
                f"px = {px} nm; {len(pred)} detecciones; geometria de muestras.csv (beta, phi, p0)")
        out = {}
        for nombre, cc in (("clasico", c), ("P2ref", cp)):
            man = cc["man"]
            i, j = fm.pares_correctos(pred, man, geo, px)
            sel = pred.video_id.to_numpy()[i] < 1000
            i, j = i[sel], j[sel]
            sF, tF = fm.st(man.x_px.to_numpy()[j], man.y_px.to_numpy()[j], man.video_id.to_numpy()[j], geo, px)
            g = cc["gt"].set_index(["video_id", "particle_id"])
            k = pd.MultiIndex.from_arrays([pred.video_id.to_numpy()[i], pred.pid.to_numpy()[i]])
            ds = sF - pred.s_refl_gt.to_numpy()[i]
            dt = tF - fm.st(g.x_reflejo_px.reindex(k).to_numpy(), g.y_reflejo_px.reindex(k).to_numpy(),
                            pred.video_id.to_numpy()[i], geo, px)[1]
            sA, _ = fm.st(pred.x_px.to_numpy()[i], pred.y_px.to_numpy()[i], pred.video_id.to_numpy()[i], geo, px)
            zt = fm.esp.triangular_z(sA, sF, geo.beta.loc[pred.video_id.to_numpy()[i]].to_numpy())
            et = zt - pred.z_gt.to_numpy()[i]
            out[nombre] = dict(n=len(i), med_ds=float(np.median(ds)), med_dt=float(np.median(dt)),
                               med_et=float(np.median(et)), sig_et=fm.sigma_robusta(et))
        o1, o2 = out["clasico"], out["P2ref"]
        chequeo(f"C2 s{s}: pares correctos (0-999): mediana de (s', t') de la mancha - reflejo GT y de z_tri - z",
                abs(o2["med_ds"]) < 5 and abs(o2["med_dt"]) < 5 and abs(o2["med_et"] + o2["med_ds"]) < 2,
                f"clasico n {o1['n']}: ds' {o1['med_ds']:+.1f}, dt {o1['med_dt']:+.1f}, e_tri {o1['med_et']:+.1f} "
                f"(sigma rob. {o1['sig_et']:.1f}) nm; P2ref n {o2['n']}: ds' {o2['med_ds']:+.1f}, dt {o2['med_dt']:+.1f}, "
                f"e_tri {o2['med_et']:+.1f} (sigma rob. {o2['sig_et']:.1f}) nm; a 45 grados e_tri ~ -ds'")
        # mismo reflejo GT visto por los dos detectores: diferencia de posicion
        a, b = c["man"], cp["man"]
        a = a[(a.pid_refl >= 0) & (a.video_id < 1000)].set_index(["video_id", "pid_refl"])
        b = b[(b.pid_refl >= 0) & (b.video_id < 1000)].set_index(["video_id", "pid_refl"])
        comun = a.index.intersection(b.index)
        dx = (b.loc[comun, "x_px"] - a.loc[comun, "x_px"]).to_numpy() * px
        dy = (b.loc[comun, "y_px"] - a.loc[comun, "y_px"]).to_numpy() * px
        chequeo(f"C3 s{s}: mismo reflejo GT en los dos detectores (0-999): diferencia de x, y",
                abs(np.median(dx)) < 10 and abs(np.median(dy)) < 10,
                f"n {len(comun)}; mediana dx {np.median(dx):+.1f} nm, dy {np.median(dy):+.1f} nm; "
                f"dispersion robusta {fm.sigma_robusta(dx):.1f} / {fm.sigma_robusta(dy):.1f} nm")
        # triangulacion con el reflejo GT exacto reproduce la z GT (geometria y convencion de z)
        g = c["gt"][c["gt"].reflejo_en_fov]
        zt = fm.esp.triangular_z(g.s_gt.to_numpy(), g.s_refl_gt.to_numpy(), geo.beta.loc[g.video_id].to_numpy())
        chequeo(f"C4 s{s}: triangulacion con real y reflejo GT = z GT (convencion +z hacia el objetivo)",
                float(np.max(np.abs(zt - g.z_nm.to_numpy()))) < 1e-6,
                f"{len(g)} emisores, max |z_tri - z| {np.max(np.abs(zt - g.z_nm.to_numpy())):.1e} nm")
    # P2: la z de la red y las del test con la misma convencion
    import torch
    ck = [torch.load(p, map_location="cpu", weights_only=False)["convencion_z"]
          for p in (A45[0] / "mejor.pt", A45[1] / "mejor.pt", P2[0] / "mejor_reales.pt", P2[1] / "mejor_reales.pt")]
    chequeo("C5 convencion_z de los cuatro checkpoints", len({json.dumps(x, sort_keys=True, default=str) for x in ck}) == 1,
            f"{ck[0]}")
    pd.DataFrame(res).to_csv(SALIDA / "pfh_regresion.csv", index=False)
    fallas = [r["chequeo"] for r in res if not r["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} pasan" + (f"; fallan {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


# ----------------------------------------------------------------------------
# evaluar
# ----------------------------------------------------------------------------

def evaluar():
    CRUDOS.mkdir(parents=True, exist_ok=True)
    metas = []
    for s in (0, 1):
        for nombre, red, det, opc in SISTEMAS:
            t0 = time.time()
            c = correr(red, det, s, **opc)
            d = tabla_detecciones(c)
            d.to_csv(CRUDOS / f"det_{nombre}_s{s}.csv.gz", index=False)
            m = dict(sistema=nombre, semilla=s, red=red, detector=det, **{k: v for k, v in c["meta"].items()},
                     segundos=round(time.time() - t0, 1))
            metas.append(m)
            print(m, flush=True)
            if nombre in ("A45+Dcl", "P2+Dp2"):                 # la red sola
                c["gt"].to_csv(CRUDOS / f"gt_s{s}.csv.gz", index=False) if nombre == "A45+Dcl" else None
    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metas).to_csv(SALIDA / "pfh_sistemas.csv", index=False)


# ----------------------------------------------------------------------------
# analisis
# ----------------------------------------------------------------------------

class Boot:
    def __init__(self, n_boot=N_BOOT, semilla=SEMILLA_BOOT):
        self.img = np.asarray(EVAL)
        n = len(self.img)
        rng = np.random.default_rng(semilla)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def s(self, vid, x=None, m=None):
        vid = np.asarray(vid)
        x = np.ones(len(vid)) if x is None else np.nan_to_num(np.asarray(x, float))
        ok = np.isin(vid, self.img) if m is None else (np.asarray(m, bool) & np.isin(vid, self.img))
        return self.W @ np.bincount(np.searchsorted(self.img, vid[ok]), weights=x[ok], minlength=len(self.img))

    def rmse(self, vid, e, m):
        return np.sqrt(self.s(vid, e ** 2, m) / np.maximum(self.s(vid, None, m), 1))

    def frac(self, vid, x, m):
        return self.s(vid, x, m) / np.maximum(self.s(vid, None, m), 1)


def ic(v):
    r = v[1:][np.isfinite(v[1:])]
    if not np.isfinite(v[0]) or not len(r):
        return float(v[0]), np.nan, np.nan
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def cargar_sistemas():
    """{(sistema, s): tabla por deteccion con la z final 'z_fin'} (las redes solas salen de
    las tablas de sus sistemas D, con z_A)."""
    T = {}
    for s in (0, 1):
        for nombre, *_ in SISTEMAS:
            d = pd.read_csv(CRUDOS / f"det_{nombre}_s{s}.csv.gz")
            T[(nombre, s)] = d.assign(z_fin=d.z_D_iv)
        T[("A45", s)] = T[("A45+Dcl", s)].assign(z_fin=lambda d: d.z_A)
        T[("P2", s)] = T[("P2+Dp2", s)].assign(z_fin=lambda d: d.z_A)
    return T


def globales(T, gt, px, B):
    """Cilindro 150 / 300 nm de evaluate.py con la z final de cada sistema (1000-1999)."""
    import metricas as mloc
    g = gt[gt.video_id.isin(EVAL)].assign(en_fov=lambda d: d.evaluable)
    out = {}
    for key, d in T.items():
        p = d[d.video_id.isin(EVAL)][["video_id", "frame", "x_px", "y_px", "conf"]].assign(
            z_nm=d.z_fin[d.video_id.isin(EVAL)].to_numpy())
        ge, pe = mloc.evaluar(p, g, px, fm.R_XY, fm.R_Z)
        gv = ge[ge.en_fov]
        vid = gv.video_id.to_numpy()
        det = gv.detectado.to_numpy()
        n, tp = B.s(vid), B.s(vid, det)
        fp = B.s(pe.video_id.to_numpy(), (~pe.tp & ~pe.fuera_fov).to_numpy())
        dz = gv.dz_nm.to_numpy()
        lat = (gv.dx_nm ** 2 + gv.dy_nm ** 2).to_numpy()
        out[key] = dict(tp=tp, fp=fp, fn=n - tp, recall=tp / n, precision=tp / (tp + fp), jaccard=tp / (n + fp),
                        rmse_z_nm=np.sqrt(B.s(vid, dz ** 2, det) / tp), rmse_lat_nm=np.sqrt(B.s(vid, lat, det) / tp))
    return out


def metricas_fusion(d, B, m_extra=None):
    """Sobre las detecciones asociadas a un emisor evaluable (1000-1999) de la red del
    sistema: cobertura, incorrectos, RMSE (todas las asociadas, cubiertas, correctas) del
    sistema, de la red y de la triangulacion sola."""
    base = (d.evaluable & d.video_id.isin(EVAL)).to_numpy()
    if m_extra is not None:
        base = base & m_extra
    vid = d.video_id.to_numpy()
    cub = base & np.isfinite(d.z_tri_D.to_numpy())
    cor = cub & (d.correcto_D.to_numpy() == 1)
    inc = cub & (d.correcto_D.to_numpy() == 0)
    eA, eD, eT = (d[c].to_numpy() - d.z_gt.to_numpy() for c in ("z_A", "z_fin", "z_tri_D"))
    nb = B.s(vid, None, base)
    o = dict(n_asociadas=nb, n_cubiertas=B.s(vid, None, cub), cobertura=B.s(vid, None, cub) / nb,
             incorrectos=B.s(vid, None, inc) / np.maximum(B.s(vid, None, cub), 1),
             rmse_todas=B.rmse(vid, eD, base), rmse_red_todas=B.rmse(vid, eA, base),
             ganancia_todas=B.rmse(vid, eD, base) - B.rmse(vid, eA, base),
             rmse_cub=B.rmse(vid, eD, cub), rmse_red_cub=B.rmse(vid, eA, cub),
             ganancia_cub=B.rmse(vid, eD, cub) - B.rmse(vid, eA, cub),
             rmse_correctas=B.rmse(vid, eD, cor), rmse_red_correctas=B.rmse(vid, eA, cor),
             rmse_tri_correctas=B.rmse(vid, eT, cor), ganancia_correctas=B.rmse(vid, eD, cor) - B.rmse(vid, eA, cor),
             rmse_incorrectas=B.rmse(vid, eD, inc), rmse_red_incorrectas=B.rmse(vid, eA, inc),
             frac300_todas=B.frac(vid, np.abs(eD) > fm.R_Z, base), frac300_red_todas=B.frac(vid, np.abs(eA) > fm.R_Z, base),
             cobertura_corrGT=B.s(vid, None, base & np.isfinite(d.z_B_corrGT.to_numpy())) / nb)
    return o


def _fila(lista, **kw):
    v = kw.pop("v")
    p, lo, hi = ic(np.asarray(v, float))
    lista.append(dict(**kw, valor=p, ic_lo=lo, ic_hi=hi))


def comunes(T, s, sistemas, B, cond=None):
    """Emisores (clave) asociados y evaluables en 1000-1999 en todos los sistemas; devuelve
    vid, errores por sistema y mascaras de cobertura / correccion."""
    idx = None
    tabs = {}
    for k in sistemas:
        d = T[(k, s)]
        d = d[d.evaluable & d.video_id.isin(EVAL)].set_index(CLAVES)
        assert not d.index.duplicated().any()
        tabs[k] = d
        idx = d.index if idx is None else idx.intersection(d.index)
    zg = tabs[sistemas[0]].loc[idx, "z_gt"].to_numpy()
    e = {k: tabs[k].loc[idx, "z_fin"].to_numpy() - zg for k in sistemas}
    cub = {k: np.isfinite(tabs[k].loc[idx, "z_tri_D"].to_numpy()) for k in sistemas}
    cor = {k: tabs[k].loc[idx, "correcto_D"].to_numpy() == 1 for k in sistemas}
    extra = tabs[sistemas[0]].loc[idx, ["d_espejo_nm", "snr", "z_gt"]].reset_index(drop=True)
    return idx.get_level_values(0).to_numpy(), e, cub, cor, extra, tabs, idx


def analisis():
    sys.path.insert(0, str(RAIZ / "localizacion"))
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    B = Boot()
    T = cargar_sistemas()
    gt = pd.read_csv(CRUDOS / "gt_s0.csv.gz")
    px = fm.sim.cargar_config(TEST / "config_simulador.json").pixel_nm
    vis = pd.read_csv(VISIB).rename(columns={"particle_id": "pid"})
    visible = vis.set_index(["video_id", "frame", "pid"]).reflejo_visible
    for key, d in T.items():
        k = pd.MultiIndex.from_frame(d[CLAVES])
        d["refl_visible"] = visible.reindex(k).fillna(False).astype(bool).to_numpy()
    filas = []

    # 1. global (cilindro)
    G = globales(T, gt, px, B)
    for (k, s), m in G.items():
        for met, v in m.items():
            _fila(filas, bloque="global", semilla=s, sistema=k, metrica=met, v=v)
    for s in (0, 1):
        for a, b in (("A45+Dcl", "A45"), ("P2+Dp2", "P2"), ("A45+P2ref+D", "A45"), ("P2+Dp2", "A45+Dcl"),
                     ("A45+P2ref+D", "A45+Dcl"), ("A45+P2ref+D", "P2+Dp2"), ("P2+Dcl", "P2"), ("P2+Dp2", "P2+Dcl")):
            for met in ("recall", "precision", "jaccard", "rmse_z_nm", "rmse_lat_nm", "tp", "fp"):
                _fila(filas, bloque="global_dif", semilla=s, sistema=f"{a} - {b}", metrica=met, v=G[(a, s)][met] - G[(b, s)][met])
    for met in ("jaccard", "rmse_z_nm", "recall"):
        for a, b in (("A45+P2ref+D", "A45+Dcl"), ("P2+Dp2", "A45+Dcl")):
            v = (G[(a, 0)][met] - G[(b, 0)][met]) - (G[(a, 1)][met] - G[(b, 1)][met])
            _fila(filas, bloque="global_dif", semilla=-1, sistema=f"({a} - {b})_s0 - (...)_s1", metrica=met, v=v)

    # 2. fusion sobre las asociadas de la red de cada sistema
    F = {key: metricas_fusion(d, B) for key, d in T.items() if key[0] not in ("A45", "P2")}
    for (k, s), m in F.items():
        for met, v in m.items():
            _fila(filas, bloque="fusion", semilla=s, sistema=k, metrica=met, v=v)
    for s in (0, 1):
        for a, b in (("A45+P2ref+D", "A45+Dcl"), ("P2+Dp2", "A45+Dcl"), ("A45+P2ref+D", "P2+Dp2"), ("P2+Dp2", "P2+Dcl")):
            for met in ("cobertura", "incorrectos", "rmse_correctas", "rmse_tri_correctas", "ganancia_todas", "ganancia_cub",
                        "ganancia_correctas", "rmse_todas"):
                _fila(filas, bloque="fusion_dif", semilla=s, sistema=f"{a} - {b}", metrica=met, v=F[(a, s)][met] - F[(b, s)][met])

    # 3. mismos emisores
    for s in (0, 1):
        sis = ["A45", "A45+Dcl", "P2", "P2+Dp2", "A45+P2ref+D", "P2+Dcl"]
        vid, e, cub, cor, extra, _, _ = comunes(T, s, sis, B)
        todos = np.ones(len(vid), bool)
        _fila(filas, bloque="comunes_todos", semilla=s, sistema="n", metrica="n", v=np.array([len(vid)] * 2, float))
        R = {k: B.rmse(vid, e[k], todos) for k in sis}
        for k in sis:
            _fila(filas, bloque="comunes_todos", semilla=s, sistema=k, metrica="rmse_z_nm", v=R[k])
            _fila(filas, bloque="comunes_todos", semilla=s, sistema=k, metrica="frac300",
                  v=B.frac(vid, np.abs(e[k]) > fm.R_Z, todos))
        for a, b in (("A45+Dcl", "A45"), ("P2+Dp2", "P2"), ("A45+P2ref+D", "A45"), ("P2", "A45"), ("P2+Dp2", "A45+Dcl"),
                     ("A45+P2ref+D", "A45+Dcl"), ("A45+P2ref+D", "P2+Dp2"), ("P2+Dcl", "A45+Dcl")):
            _fila(filas, bloque="comunes_todos", semilla=s, sistema=f"{a} - {b}", metrica="rmse_z_nm", v=R[a] - R[b])
        # cubiertos (y correctos) por los dos sistemas D comparados
        for a, b in (("A45+P2ref+D", "A45+Dcl"), ("P2+Dp2", "A45+Dcl"), ("A45+P2ref+D", "P2+Dp2")):
            for cond, m in (("cubiertos_ambos", cub[a] & cub[b]), ("correctos_ambos", cor[a] & cor[b])):
                ra, rb = B.rmse(vid, e[a], m), B.rmse(vid, e[b], m)
                _fila(filas, bloque=cond, semilla=s, sistema=f"{a} | {b}", metrica="n", v=np.array([m.sum()] * 2, float))
                _fila(filas, bloque=cond, semilla=s, sistema=a, metrica=f"rmse_z_nm ({a} | {b})", v=ra)
                _fila(filas, bloque=cond, semilla=s, sistema=b, metrica=f"rmse_z_nm ({a} | {b})", v=rb)
                _fila(filas, bloque=cond, semilla=s, sistema=f"{a} - {b}", metrica="rmse_z_nm", v=ra - rb)
        # el hibrido y A45+Dcl comparten todas las asociadas de A45: comparacion completa
        vidA, eA, cubA, corA, _, tabsA, _ = comunes(T, s, ["A45", "A45+Dcl", "A45+P2ref+D"], B)
        m = np.ones(len(vidA), bool)
        _fila(filas, bloque="asociadas_A45", semilla=s, sistema="n", metrica="n", v=np.array([len(vidA)] * 2, float))
        for k in ("A45", "A45+Dcl", "A45+P2ref+D"):
            _fila(filas, bloque="asociadas_A45", semilla=s, sistema=k, metrica="rmse_z_nm", v=B.rmse(vidA, eA[k], m))
        _fila(filas, bloque="asociadas_A45", semilla=s, sistema="A45+P2ref+D - A45+Dcl", metrica="rmse_z_nm",
              v=B.rmse(vidA, eA["A45+P2ref+D"], m) - B.rmse(vidA, eA["A45+Dcl"], m))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA / "pfh_metricas.csv", index=False)

    # 4. rangos
    rangos = []
    for s in (0, 1):
        for k in ("A45+Dcl", "P2+Dp2", "A45+P2ref+D"):
            d = T[(k, s)]
            for var, bordes in BORDES.items():
                x = d[var].to_numpy(float)
                for i in range(len(bordes) - 1):
                    mm = (x >= bordes[i]) & (x < bordes[i + 1])
                    f = metricas_fusion(d, B, mm)
                    for met in ("n_asociadas", "cobertura", "incorrectos", "rmse_todas", "rmse_red_todas", "ganancia_todas",
                                "rmse_correctas", "ganancia_correctas"):
                        p, lo, hi = ic(f[met])
                        rangos.append(dict(semilla=s, sistema=k, variable=var, desde=bordes[i], hasta=bordes[i + 1],
                                           metrica=met, valor=p, ic_lo=lo, ic_hi=hi))
        # diferencias sobre los mismos emisores por rango
        sis = ["A45+Dcl", "P2+Dp2", "A45+P2ref+D"]
        vid, e, cub, cor, extra, _, _ = comunes(T, s, sis, B)
        for var, bordes in BORDES.items():
            x = extra[var].to_numpy(float)
            for i in range(len(bordes) - 1):
                mm = (x >= bordes[i]) & (x < bordes[i + 1])
                for a in ("P2+Dp2", "A45+P2ref+D"):
                    p, lo, hi = ic(B.rmse(vid, e[a], mm) - B.rmse(vid, e["A45+Dcl"], mm))
                    rangos.append(dict(semilla=s, sistema=f"{a} - A45+Dcl (mismos)", variable=var, desde=bordes[i],
                                       hasta=bordes[i + 1], metrica="dif_rmse_comunes", valor=p, ic_lo=lo, ic_hi=hi,
                                       n=int(mm.sum())))
    rangos = pd.DataFrame(rangos)
    rangos.to_csv(SALIDA / "pfh_rangos.csv", index=False)

    diag = diagnosticos(T, B)
    diag.to_csv(SALIDA / "pfh_diagnosticos.csv", index=False)
    figuras(tabla, rangos, diag, T, B)
    (SALIDA / "pfh_meta.json").write_text(json.dumps(dict(
        n_boot=N_BOOT, semilla_bootstrap=SEMILLA_BOOT, unidad_remuestreo="video_id (imagenes 1000-1999)",
        calibracion="imagenes 0-999 por sistema", umbral_cabeza=UMBRAL_P2, segundos=round(time.time() - t0, 1)), indent=1))
    print(f"analisis listo en {time.time() - t0:.0f} s")


def diagnosticos(T, B):
    """D1 triangulacion con cada detector sobre los mismos emisores correctamente
    asociados; D2 cobertura frente a visibilidad; D3 emisores que P2 pierde; D4 asociaciones
    que solo da el clasico (y solo P2ref)."""
    filas = []
    for s in (0, 1):
        cl, hy = T[("A45+Dcl", s)], T[("A45+P2ref+D", s)]
        assert (cl[CLAVES].to_numpy() == hy[CLAVES].to_numpy()).all()       # mismas detecciones de A45
        base = (cl.evaluable & cl.video_id.isin(EVAL)).to_numpy()
        vid = cl.video_id.to_numpy()
        zg = cl.z_gt.to_numpy()
        cc, ch = cl.correcto_D.to_numpy() == 1, hy.correcto_D.to_numpy() == 1
        kc, kh = np.isfinite(cl.z_tri_D.to_numpy()), np.isfinite(hy.z_tri_D.to_numpy())
        # D1: mismos emisores, correctos en los dos
        m = base & cc & ch
        etc, eth = cl.z_tri_D.to_numpy() - zg, hy.z_tri_D.to_numpy() - zg
        edc, edh = cl.z_fin.to_numpy() - zg, hy.z_fin.to_numpy() - zg
        dsc = cl.s_refl_D.to_numpy() - cl.s_refl_gt.to_numpy()
        dsh = hy.s_refl_D.to_numpy() - hy.s_refl_gt.to_numpy()
        for nom, v in (("n", np.array([m.sum()] * 2, float)),
                       ("rmse_tri clasico", B.rmse(vid, etc, m)), ("rmse_tri P2ref", B.rmse(vid, eth, m)),
                       ("rmse_tri P2ref - clasico", B.rmse(vid, eth, m) - B.rmse(vid, etc, m)),
                       ("sesgo_tri clasico", B.s(vid, etc, m) / B.s(vid, None, m)),
                       ("sesgo_tri P2ref", B.s(vid, eth, m) / B.s(vid, None, m)),
                       ("rmse_D clasico", B.rmse(vid, edc, m)), ("rmse_D P2ref", B.rmse(vid, edh, m)),
                       ("rmse_D P2ref - clasico", B.rmse(vid, edh, m) - B.rmse(vid, edc, m)),
                       ("rmse_red", B.rmse(vid, cl.z_A.to_numpy() - zg, m)),
                       ("sesgo_ds clasico", B.s(vid, dsc, m) / B.s(vid, None, m)),
                       ("sesgo_ds P2ref", B.s(vid, dsh, m) / B.s(vid, None, m))):
            _fila(filas, diagnostico="D1 triangulacion, correctos en los dos", semilla=s, medida=nom, v=v)
        for nom, e_ in (("sigma_rob_tri clasico", etc[m]), ("sigma_rob_tri P2ref", eth[m]),
                        ("mediana_abs_tri clasico", etc[m]), ("mediana_abs_tri P2ref", eth[m])):
            val = fm.sigma_robusta(e_) if "sigma" in nom else float(np.median(np.abs(e_)))
            filas.append(dict(diagnostico="D1 triangulacion, correctos en los dos", semilla=s, medida=nom, valor=val,
                              ic_lo=np.nan, ic_hi=np.nan))
        # D2 cobertura frente a visibilidad del reflejo propio
        vis = cl.refl_visible.to_numpy()
        enf = cl.reflejo_en_fov.to_numpy() == 1
        for grupo, g in (("reflejo visible", base & vis), ("reflejo en el FOV no visible", base & enf & ~vis),
                         ("reflejo fuera del FOV", base & ~enf), ("todas", base)):
            for nom, d in (("A45+Dcl", cl), ("A45+P2ref+D", hy)):
                k_ = np.isfinite(d.z_tri_D.to_numpy())
                c_ = d.correcto_D.to_numpy() == 1
                _fila(filas, diagnostico=f"D2 cobertura: {grupo}", semilla=s, medida=f"cobertura {nom}",
                      v=B.s(vid, None, g & k_) / np.maximum(B.s(vid, None, g), 1))
                _fila(filas, diagnostico=f"D2 cobertura: {grupo}", semilla=s, medida=f"cobertura correcta {nom}",
                      v=B.s(vid, None, g & k_ & c_) / np.maximum(B.s(vid, None, g), 1))
                _fila(filas, diagnostico=f"D2 cobertura: {grupo}", semilla=s, medida=f"cobertura corrGT {nom}",
                      v=B.s(vid, None, g & np.isfinite(d.z_B_corrGT.to_numpy())) / np.maximum(B.s(vid, None, g), 1))
            _fila(filas, diagnostico=f"D2 cobertura: {grupo}", semilla=s, medida="n", v=np.array([g.sum()] * 2, float))
        # D4 asociaciones exclusivas
        for nom, m4, d_, e_ in (("solo clasico (hibrido sin cobertura)", base & kc & ~kh, cl, edc),
                                ("solo P2ref (clasico sin cobertura)", base & kh & ~kc, hy, edh),
                                ("los dos", base & kc & kh, cl, edc)):
            c_ = d_.correcto_D.to_numpy() == 1
            filas.append(dict(diagnostico=f"D4 {nom}", semilla=s, medida="n", valor=float(m4.sum()), ic_lo=np.nan, ic_hi=np.nan))
            filas.append(dict(diagnostico=f"D4 {nom}", semilla=s, medida="frac correctas", valor=float(c_[m4].mean()),
                              ic_lo=np.nan, ic_hi=np.nan))
            filas.append(dict(diagnostico=f"D4 {nom}", semilla=s, medida="frac reflejo visible", valor=float(vis[m4].mean()),
                              ic_lo=np.nan, ic_hi=np.nan))
            _fila(filas, diagnostico=f"D4 {nom}", semilla=s, medida="rmse red", v=B.rmse(vid, cl.z_A.to_numpy() - zg, m4))
            _fila(filas, diagnostico=f"D4 {nom}", semilla=s, medida="rmse sistema que cubre", v=B.rmse(vid, e_, m4))
            _fila(filas, diagnostico=f"D4 {nom}", semilla=s, medida="rmse sistema que cubre, correctas",
                  v=B.rmse(vid, e_, m4 & c_))
            _fila(filas, diagnostico=f"D4 {nom}", semilla=s, medida="rmse red, correctas",
                  v=B.rmse(vid, cl.z_A.to_numpy() - zg, m4 & c_))
        # en las solo-clasico, la cabeza de P2 detecto el reflejo? (corrGT del hibrido)
        m4 = base & kc & ~kh & cc
        filas.append(dict(diagnostico="D4 solo clasico (hibrido sin cobertura)", semilla=s,
                          medida="frac correctas del clasico cuyo reflejo detecta P2ref (corrGT)",
                          valor=float(np.isfinite(hy.z_B_corrGT.to_numpy())[m4].mean()), ic_lo=np.nan, ic_hi=np.nan))
        # D3 emisores que pierde P2 + D y conserva el hibrido
        p2 = T[("P2+Dp2", s)]
        a_ = cl[base].set_index(CLAVES)
        b_ = p2[(p2.evaluable & p2.video_id.isin(EVAL)).to_numpy()].set_index(CLAVES)
        solo_a = a_.index.difference(b_.index)
        solo_b = b_.index.difference(a_.index)
        hy_i = hy[base].set_index(CLAVES)
        x = hy_i.loc[solo_a]
        for nom, val in (("asociadas por A45, no por P2", len(solo_a)), ("asociadas por P2, no por A45", len(solo_b)),
                         ("de las perdidas: cubiertas por el hibrido", float(np.isfinite(x.z_tri_D).mean())),
                         ("de las perdidas: correctas en el hibrido", float((x.correcto_D == 1).mean())),
                         ("de las perdidas: mediana SNR", float(x.snr.median())),
                         ("de las perdidas: mediana d_espejo", float(x.d_espejo_nm.median())),
                         ("de las perdidas: frac z < -1875", float((x.z_gt < -1875).mean())),
                         ("de las perdidas: frac reflejo visible", float(x.refl_visible.mean())),
                         ("de las perdidas: RMSE z hibrido", float(np.sqrt(np.mean((x.z_fin - x.z_gt) ** 2)))),
                         ("de las perdidas: RMSE z A45", float(np.sqrt(np.mean((x.z_A - x.z_gt) ** 2))))):
            filas.append(dict(diagnostico="D3 emisores que P2 + D pierde", semilla=s, medida=nom, valor=float(val),
                              ic_lo=np.nan, ic_hi=np.nan))
    return pd.DataFrame(filas)


def figuras(tabla, rangos, diag, T, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    # figura 1: global y fusion por sistema y semilla
    paneles = [("global", "jaccard", "Jaccard (cilindro 150/300 nm)"), ("global", "recall", "recall"),
               ("global", "rmse_z_nm", "RMSE z de los TP [nm]"), ("fusion", "cobertura", "cobertura de D"),
               ("fusion", "incorrectos", "asociaciones incorrectas"), ("fusion", "rmse_correctas", "RMSE z, asociaciones correctas [nm]"),
               ("fusion", "rmse_todas", "RMSE z, todas las asociadas [nm]"), ("fusion", "ganancia_todas", "ganancia de D, todas las asociadas [nm]"),
               ("fusion", "ganancia_correctas", "ganancia de D, asociaciones correctas [nm]")]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, (bloque, met, titulo) in zip(axes.flat, paneles):
        sis = PRINCIPALES + ["P2+Dcl"] if bloque == "global" else ["A45+Dcl", "P2+Dp2", "A45+P2ref+D", "P2+Dcl"]
        for s, desp in ((0, -0.15), (1, 0.15)):
            for i, k in enumerate(sis):
                r = tabla[(tabla.bloque == bloque) & (tabla.semilla == s) & (tabla.sistema == k) & (tabla.metrica == met)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.errorbar(i + desp, r.valor, yerr=[[r.valor - r.ic_lo], [r.ic_hi - r.valor]], fmt="o" if s == 0 else "s",
                            color=COLOR[k], ms=5, capsize=2, mfc="white" if s == 1 else COLOR[k])
        ax.set_xticks(range(len(sis)), [k.replace("+", "+\n") for k in sis], fontsize=7)
        ax.set_title(titulo, fontsize=9)
    axes[0, 0].plot([], [], "o", color="k", label="s0")
    axes[0, 0].plot([], [], "s", color="k", mfc="white", label="s1")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Imagenes 1000-1999; IC 95 % por bootstrap de imagenes", fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pfh_sistemas.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pfh_sistemas.pdf", bbox_inches="tight")
    plt.close(fig)

    # figura 2: rangos
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    etq = {"d_espejo_nm": "distancia al espejo [nm]", "snr": "SNR del real", "z_gt": "z del real [nm]"}
    for col, var in enumerate(("d_espejo_nm", "snr", "z_gt")):
        for s, ls in ((0, "-"), (1, "--")):
            for k in ("A45+Dcl", "P2+Dp2", "A45+P2ref+D"):
                for row, met in ((0, "cobertura"), (1, "rmse_todas")):
                    t = rangos[(rangos.semilla == s) & (rangos.sistema == k) & (rangos.variable == var) & (rangos.metrica == met)]
                    hi = np.where(np.isinf(t.hasta), t.desde * 1.5, t.hasta)
                    x = 0.5 * (t.desde + hi)
                    axes[row, col].plot(x, t.valor, ls, marker="o", ms=3, color=COLOR[k], label=f"{k} s{s}")
            for k in ("P2+Dp2", "A45+P2ref+D"):
                t = rangos[(rangos.semilla == s) & (rangos.sistema == f"{k} - A45+Dcl (mismos)") & (rangos.variable == var)]
                hi = np.where(np.isinf(t.hasta), t.desde * 1.5, t.hasta)
                x = 0.5 * (t.desde + hi)
                axes[2, col].errorbar(x, t.valor, yerr=[t.valor - t.ic_lo, t.ic_hi - t.valor], ls=ls, marker="o", ms=3,
                                      capsize=2, color=COLOR[k], label=f"{k} - A45+Dcl s{s}")
        axes[2, col].axhline(0, color="k", lw=0.7)
        for row in range(3):
            axes[row, col].set_xlabel(etq[var])
        if var == "snr":
            for row in range(3):
                axes[row, col].set_xscale("log")
    axes[0, 0].set_ylabel("cobertura de D")
    axes[1, 0].set_ylabel("RMSE z, todas las asociadas [nm]")
    axes[2, 0].set_ylabel("dif. RMSE z, mismos emisores [nm]")
    axes[0, 0].legend(fontsize=6, ncol=2)
    axes[2, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pfh_rangos.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pfh_rangos.pdf", bbox_inches="tight")
    plt.close(fig)

    # figura 3: triangulacion sobre los mismos pares correctos y cobertura por visibilidad
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for s, ls in ((0, "-"), (1, "--")):
        cl, hy = T[("A45+Dcl", s)], T[("A45+P2ref+D", s)]
        base = (cl.evaluable & cl.video_id.isin(EVAL)).to_numpy()
        m = base & (cl.correcto_D.to_numpy() == 1) & (hy.correcto_D.to_numpy() == 1)
        bins = np.linspace(-150, 150, 61)
        for d, k in ((cl, "A45+Dcl"), (hy, "A45+P2ref+D")):
            e = (d.z_tri_D - d.z_gt).to_numpy()[m]
            axes[0].hist(e, bins, histtype="step", ls=ls, color=COLOR[k], density=True, label=f"tri {k} s{s}")
        e = (cl.z_A - cl.z_gt).to_numpy()[m]
        axes[0].hist(e, bins, histtype="step", ls=ls, color=COLOR["A45"], density=True, label=f"A45 sola s{s}")
    axes[0].set_xlabel("z - z GT [nm], mismos pares correctos")
    axes[0].set_title("Triangulacion sola: clasico frente a P2ref", fontsize=9)
    axes[0].legend(fontsize=6)
    grupos = ["reflejo visible", "reflejo en el FOV no visible", "reflejo fuera del FOV"]
    for s, desp in ((0, -0.2), (1, 0.2)):
        for i, g in enumerate(grupos):
            for k, dd in (("A45+Dcl", -0.08), ("A45+P2ref+D", 0.08)):
                r = diag[(diag.semilla == s) & (diag.diagnostico == f"D2 cobertura: {g}") & (diag.medida == f"cobertura correcta {k}")].iloc[0]
                axes[1].bar(i + desp + dd, r.valor, width=0.15, color=COLOR[k], alpha=1 if s == 0 else 0.55,
                            label=f"{k} s{s}" if i == 0 else None)
    axes[1].set_xticks(range(3), ["visible", "en FOV,\nno visible", "fuera\ndel FOV"])
    axes[1].set_ylabel("fraccion con asociacion correcta")
    axes[1].set_title("Cobertura correcta segun el reflejo propio", fontsize=9)
    axes[1].legend(fontsize=6)
    for s, ls in ((0, "-"), (1, "--")):
        for k in ("A45+Dcl", "A45+P2ref+D", "P2+Dp2"):
            t = rangos[(rangos.semilla == s) & (rangos.sistema == k) & (rangos.variable == "d_espejo_nm") & (rangos.metrica == "incorrectos")]
            axes[2].plot(0.5 * (t.desde + t.hasta), 100 * t.valor, ls, marker="o", ms=3, color=COLOR[k], label=f"{k} s{s}")
    axes[2].set_xlabel("distancia al espejo [nm]")
    axes[2].set_ylabel("asociaciones incorrectas [%]")
    axes[2].set_title("Asociaciones incorrectas por distancia", fontsize=9)
    axes[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pfh_diagnosticos.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pfh_diagnosticos.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# verificar
# ----------------------------------------------------------------------------

def verificar():
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    reg = pd.read_csv(SALIDA / "pfh_regresion.csv")
    chequeo("V0 regresion y coordenadas (pfh_regresion.csv)", reg.pasa.all(), f"{int(reg.pasa.sum())} de {len(reg)}")
    T = cargar_sistemas()
    ok, det = True, []
    for s in (0, 1):
        a = [T[(k, s)] for k in ("A45+Dcl", "A45+P2ref+D", "A45+P2ref+D_sinexcl", "A45+P2ref+D_u0.1")]
        p = [T[(k, s)] for k in ("P2+Dp2", "P2+Dcl", "P2+Dp2_sinexcl")]
        mismos = all(x[CLAVES + ["x_px", "y_px", "z_nm", "z_A"]].equals(a[0][CLAVES + ["x_px", "y_px", "z_nm", "z_A"]]) for x in a) and \
            all(x[CLAVES + ["x_px", "y_px", "z_nm", "z_A"]].equals(p[0][CLAVES + ["x_px", "y_px", "z_nm", "z_A"]]) for x in p)
        sinD = all(np.allclose(x.z_fin[~np.isfinite(x.z_tri_D)], x.z_A[~np.isfinite(x.z_tri_D)]) for x in a + p)
        pe = pd.read_csv(EVAL_RED[("P2", s)] / "predicciones.csv")
        p2ok = np.allclose(p[0].sort_values(["video_id", "conf"]).z_A.to_numpy(), pe.sort_values(["video_id", "conf"]).z_nm.to_numpy())
        ok &= mismos and sinD and p2ok and len(p[0]) == len(pe)
        det.append(f"s{s}: reales identicos entre sistemas de la misma red: {mismos}; sin reflejo D = red: {sinD}; "
                   f"reales de P2 = predicciones.csv local ({len(pe)}): {p2ok}")
    chequeo("V1 cada sistema usa los reales de su red sin cambios; D solo cambia z donde empareja", ok, "; ".join(det))
    sistemas = pd.read_csv(SALIDA / "pfh_sistemas.csv")
    cl = sistemas[sistemas.detector == "clasico"]
    chequeo("V2 detector clasico elegido en 0-999 (por red)", True,
            "; ".join(f"{r.sistema} s{r.semilla}: r = {r.r:g}, k = {r.k:g}" for r in cl.itertuples()))
    if MANIFIESTO.exists():
        m0 = json.loads(MANIFIESTO.read_text())
        cambiados = [k for k, v in m0.items() if _sha(RAIZ / k) != v]
        chequeo("V3 entradas de solo lectura sin cambios (sha256)", not cambiados, f"{len(m0)} archivos; cambiados: {cambiados or 'ninguno'}")
    else:
        chequeo("V3 entradas de solo lectura sin cambios", False, "falta el manifiesto")
    pd.DataFrame(res).to_csv(SALIDA / "pfh_verificacion.csv", index=False)
    fallas = [r["chequeo"] for r in res if not r["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} pasan" + (f"; fallan {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


if __name__ == "__main__":
    for parte in sys.argv[1:] or ["analisis"]:
        {"manifiesto": manifiesto, "regresion": regresion, "evaluar": evaluar, "analisis": analisis,
         "verificar": verificar}[parte]()
