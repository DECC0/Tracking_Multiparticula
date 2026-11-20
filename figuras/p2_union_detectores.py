"""
Union de detectores de reflejos para la fusion D: A45 (reales) + {cabeza de P2 U detector
clasico} (reflejos) + D, frente a A45, A45 + D clasico y A45 + P2ref + D. Sin entrenar nada.
Ver resultados/resultados_p2_union_detectores.md.

Candidatos de reflejo (sin GT):
    1. cada fuente con su punto de operacion ya fijado: cabeza de P2 con conf >= 0.4 (fijado
       antes de entrenar) y manchas clasicas r = 2, k = 4.5 (elegidas en 0-999 en
       fusion_espejo_a45); a cada una se le quitan las detecciones a <= 2 px de un real de A45
       (la exclusion de D)
    2. desduplicacion: por imagen, emparejamiento hungaro P2 <-> clasico con distancia lateral
       <= R_DUP = 150 nm (la tolerancia de correspondencia de todo el analisis, fijada a
       priori; su efecto se comprueba en 0-999). Un par -> un candidato en la posicion de P2,
       origen "ambos"; sin par -> el candidato de su fuente, origen "p2" o "clasico"
Incertidumbre separada por origen, calibrada en 0-999 con fusion_espejo.calibrar sobre los
candidatos de cada origen: "p2" y "ambos" usan la posicion de P2 y su sigma_tri(conf) y
sigma_t; "clasico" usa sigma_tri(snr) y sigma_t del clasico. La red (sigma_A(conf)) es la de D.
Asociacion: emparejar_D de fusion_espejo generalizado a un sigma_t por candidato (compuerta
|dt| < 3 sigma_t,j, chi2 con sigma_t,j); con sigma_t constante es identico (comprobado), la
asignacion hungara (_asignar), las compuertas en z, el lado s' < s y la fusion por varianza
inversa son los de D.

Partes:
    manifiesto   sha256 de las entradas de solo lectura (solo si no existe)
    regresion    sistemas de referencia (fusion_espejo) = archivos guardados de
                 fusion_espejo_a45 / p2_fusion_hibrida; la D reimplementada con una sola fuente =
                 fusion_espejo.brazos; coordenadas y ausencia de duplicados en la union
    evaluar      corre los sistemas -> localizacion/datos/p2_union_detectores/
    analisis     metricas (1000-1999), bootstrap pareado, errores gruesos, desgloses, figuras
                 -> figuras/p2_union_detectores/
    verificar    comprobaciones finales

Uso:
    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/p2_union_detectores.py manifiesto regresion
    $PY figuras/p2_union_detectores.py evaluar analisis verificar
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "localizacion"))
import fusion_espejo as fm  # noqa: E402
import p2_fusion_hibrida as pfh  # noqa: E402  (solo definiciones; no se modifica)

DATOS = pfh.DATOS
CRUDOS = DATOS / "p2_union_detectores"
SALIDA = AQUI / "p2_union_detectores"
MANIFIESTO = SALIDA / "pud_entradas_sha256.json"
PFH_CRUDOS = DATOS / "p2_fusion_hibrida"
R_DET, K_DET = 2, 4.5
R_DUP_NM = 150.0                        # valor a priori (sensibilidad); el usado se calibra en 0-999
R_DUP_GRID = tuple(float(r) for r in range(25, 301, 25))
N_BOOT, SEMILLA_BOOT = 2000, 20261125
CLAVES = pfh.CLAVES
EVAL, CALIB = fm.EVAL, fm.CALIB
SISTEMAS = ["A45", "A45+Dcl", "A45+P2ref+D", "A45+union+D"]
SISTEMAS_D = ["A45+Dcl", "A45+P2ref+D", "A45+union+D"]
COLOR = {"A45": "#8a8984", "A45+Dcl": "#2a78d6", "A45+P2ref+D": "#1a9e5c", "A45+union+D": "#b5179e"}
BORDES = {"snr": np.array([0, 2, 3, 4.5, 7, 10, 15, np.inf]),
          "d_espejo_nm": np.array([0, 500, 1000, 1500, 2000, 3000, 4000, 6000.0])}


# ----------------------------------------------------------------------------
# candidatos y D
# ----------------------------------------------------------------------------

def preparar(s):
    pfh.configurar("A45", s)
    px, geo, gt, pred = fm.preparar("con")
    return px, geo, gt, pred


def clasicas(pred, gt, px):
    return fm.cargar_manchas("con", R_DET, K_DET, pred, gt, px)


def unir(p2, cl, px, r_dup=R_DUP_NM):
    """Union desduplicada (sin GT): hungaro por imagen P2 <-> clasico a <= r_dup; el par toma la
    posicion y la conf de P2 (origen "ambos"); los demas conservan su fuente. Columna snr =
    variable de calidad de su modelo de incertidumbre (conf de P2 o snr de la mancha)."""
    import metricas as mloc
    filas = []
    gp, gc = fm._por_imagen(p2), fm._por_imagen(cl)
    for v in sorted(set(gp) | set(gc)):
        ip = gp.get(v, np.zeros(0, int))
        ic_ = gc.get(v, np.zeros(0, int))
        P = np.c_[p2.x_px.to_numpy()[ip] * px, p2.y_px.to_numpy()[ip] * px, np.zeros(len(ip))]
        C = np.c_[cl.x_px.to_numpy()[ic_] * px, cl.y_px.to_numpy()[ic_] * px, np.zeros(len(ic_))]
        a, b = mloc.emparejar(P, C, r_dup, np.inf)
        par_p, par_c = set(a.tolist()), set(b.tolist())
        for ia, ib in zip(a, b):
            k, q = ip[ia], ic_[ib]
            filas.append(dict(video_id=v, frame=0, x_px=p2.x_px.iat[k], y_px=p2.y_px.iat[k], snr=p2.conf.iat[k],
                              origen="ambos", i_p2=k, i_cl=q, d_dup_nm=float(np.hypot(*(P[ia, :2] - C[ib, :2])))))
        for ia in range(len(ip)):
            if ia not in par_p:
                k = ip[ia]
                filas.append(dict(video_id=v, frame=0, x_px=p2.x_px.iat[k], y_px=p2.y_px.iat[k], snr=p2.conf.iat[k],
                                  origen="p2", i_p2=k, i_cl=-1, d_dup_nm=np.nan))
        for ib in range(len(ic_)):
            if ib not in par_c:
                q = ic_[ib]
                filas.append(dict(video_id=v, frame=0, x_px=cl.x_px.iat[q], y_px=cl.y_px.iat[q], snr=cl.snr.iat[q],
                                  origen="clasico", i_p2=-1, i_cl=q, d_dup_nm=np.nan))
    return pd.DataFrame(filas)


def etiquetar(man, gt, px):
    """pid_refl (solo para evaluar y calibrar): como fusion_espejo.cargar_manchas."""
    gr = gt[gt.reflejo_en_fov].reset_index()
    j = fm.asociar(man, gr, px, cols=("x_px", "y_px", None), gcols=("x_reflejo_px", "y_reflejo_px", None))
    man = man.copy()
    man["pid_refl"] = np.where(j >= 0, gr.particle_id.to_numpy()[np.maximum(j, 0)], -1)
    return man


def emparejar_D_vec(sA, tA, zA, sigA, sF, tF, sigF, sigT, beta, k=fm.K_SIGMA):
    """fusion_espejo.emparejar_D con un sigma_t por candidato (columna)."""
    if len(sA) == 0 or len(sF) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    zt = fm.esp.triangular_z(sA[:, None], sF[None, :], beta)
    dt = tA[:, None] - tF[None, :]
    var = sigA[:, None] ** 2 + sigF[None, :] ** 2
    chi = (dt / sigT[None, :]) ** 2 + (zt - zA[:, None]) ** 2 / var
    ok = (np.abs(dt) < k * sigT[None, :]) & ((zt - zA[:, None]) ** 2 < k * k * var) & (sF[None, :] < sA[:, None])
    return fm._asignar(2 * k * k - chi, ok)


def calibrar_por_origen(pred, man, gt, geo, px, grupos):
    """{grupo: cal de fusion_espejo.calibrar con los candidatos de esos origenes} y, por
    candidato, (sigma_tri, sigma_t) de su modelo."""
    cals, sigF, sigT = {}, np.full(len(man), np.nan), np.full(len(man), np.nan)
    for nombre, origenes in grupos.items():
        m = man.origen.isin(origenes).to_numpy()
        sub = man[m].reset_index(drop=True)
        cal = fm.calibrar(pred, sub, gt, geo, px)
        cals[nombre] = cal
        sigF[m] = fm.evaluar_sigma(cal["tabla_tri"], sub.snr.to_numpy())
        sigT[m] = cal["sigma_t"]
    return cals, sigF, sigT


def brazos_D(pred, man, geo, px, tabla_A, sigF_all, sigT_all):
    """Solo el brazo D_iv (y tri_D) de fusion_espejo.brazos, con incertidumbre por candidato."""
    n = len(pred)
    vid = pred.video_id.to_numpy()
    sA, tA = fm.st(pred.x_px.to_numpy(), pred.y_px.to_numpy(), vid, geo, px)
    zA = pred.z_nm.to_numpy()
    sigA = fm.evaluar_sigma(tabla_A, pred.conf.to_numpy())
    sF, tF = fm.st(man.x_px.to_numpy(), man.y_px.to_numpy(), man.video_id.to_numpy(), geo, px)
    beta_d = geo.beta.loc[vid].to_numpy()
    jD = np.full(n, -1)
    gm = fm._por_imagen(man)
    for v, ip in fm._por_imagen(pred).items():
        im = gm.get(v)
        if im is None:
            continue
        a, c = emparejar_D_vec(sA[ip], tA[ip], zA[ip], sigA[ip], sF[im], tF[im], sigF_all[im], sigT_all[im], geo.beta.at[v])
        jD[ip[a]] = im[c]
    ok = jD >= 0
    zt, st_ = np.full(n, np.nan), np.full(n, np.nan)
    zt[ok] = fm.esp.triangular_z(sA[ok], sF[jD[ok]], beta_d[ok])
    st_[ok] = sigF_all[jD[ok]]
    jG = np.full(n, -1)
    i, j = fm.pares_correctos(pred, man, geo, px)
    jG[i] = j
    zG = np.full(n, np.nan)
    zG[jG >= 0] = 0.0                                          # solo marca la cobertura con correspondencia GT
    return dict(z_A=zA, z_D_iv=fm.fusionar(zA, sigA, zt, st_), z_tri_D=zt, j_D=jD, z_B_corrGT=zG, sigA=sigA)


def tabla(pred, gt, man, b, origen=None):
    d = pred[["video_id", "frame", "pid", "ig", "evaluable", "x_px", "y_px", "z_nm", "conf", "z_gt", "photons",
              "photons_reflejo", "d_espejo_nm", "reflejo_en_fov"]].copy()
    ig = pred.ig.to_numpy()
    d["snr"] = np.where(ig >= 0, gt.snr.to_numpy()[np.maximum(ig, 0)], np.nan)
    for k in ("z_A", "z_D_iv", "z_tri_D", "z_B_corrGT"):
        d[k] = b[k]
    d["correcto_D"] = fm.correcto(pred, man, b["j_D"])
    d["j_D"] = b["j_D"]
    if origen is not None:
        d["origen"] = np.where(b["j_D"] >= 0, man.origen.to_numpy()[np.maximum(b["j_D"], 0)], "")
    d["z_fin"] = d.z_D_iv
    return d


def barrido_rdup(p2, cl, gt, px):
    """Calibracion del radio de desduplicacion en las imagenes 0-999: para cada radio, pares
    fusionados de reflejos GT distintos + mismo reflejo GT visto por P2 y clasico sin fusionar."""
    p2c = p2[p2.video_id.isin(CALIB)].reset_index(drop=True)
    clc = cl[cl.video_id.isin(CALIB)].reset_index(drop=True)
    p2l = etiquetar(p2c, gt, px).pid_refl.to_numpy()
    cll = clc.pid_refl.to_numpy()
    filas = []
    for r in R_DUP_GRID:
        uc = unir(p2c, clc, px, r)
        a = uc[uc.origen == "ambos"]
        lp, lc = p2l[a.i_p2], cll[a.i_cl]
        sp, sc = uc[uc.origen == "p2"], uc[uc.origen == "clasico"]
        kp = {k for k in zip(sp.video_id, p2l[sp.i_p2]) if k[1] >= 0}
        kc = {k for k in zip(sc.video_id, cll[sc.i_cl]) if k[1] >= 0}
        filas.append(dict(r_dup_nm=r, ambos=len(a), mismo_reflejo=int(((lp == lc) & (lp >= 0)).sum()),
                          distintos_fusionados=int(((lp >= 0) & (lc >= 0) & (lp != lc)).sum()),
                          mismo_sin_fusionar=len(kp & kc), d_mediana_nm=float(a.d_dup_nm.median()),
                          d_p99_nm=float(a.d_dup_nm.quantile(0.99))))
    bd = pd.DataFrame(filas)
    bd["errores"] = bd.distintos_fusionados + bd.mismo_sin_fusionar
    return bd, float(bd.r_dup_nm[bd.errores.idxmin()])          # el menor radio con el minimo


def correr_union(s, r_dup=None):
    """r_dup None: el calibrado en 0-999."""
    px, geo, gt, pred = preparar(s)
    cl = clasicas(pred, gt, px)
    p2 = pfh.manchas_p2(s, pred, gt, px)
    bd, r_cal = barrido_rdup(p2, cl, gt, px)
    r_dup = r_cal if r_dup is None else r_dup
    man = etiquetar(unir(p2, cl, px, r_dup), gt, px)
    cals, sigF, sigT = calibrar_por_origen(pred, man, gt, geo, px, {"p2": ["p2", "ambos"], "clasico": ["clasico"]})
    tA = cals["p2"]["tabla_A"]
    assert all(np.array_equal(tA[0], c["tabla_A"][0]) and np.array_equal(tA[1], c["tabla_A"][1]) for c in cals.values())
    b = brazos_D(pred, man, geo, px, tA, sigF, sigT)
    meta = {f"{g}_{k}": v for g, c in cals.items() for k, v in
            (("sigma_t", c["sigma_t"]), ("n_pares_cal", c["n_pares"]), ("sigma_tri_pares", c["sigma_tri_pares"]),
             ("sesgo_tri_pares", c["sesgo_tri_pares"]))}
    meta.update({f"n_{o}": int((man.origen == o).sum()) for o in ("ambos", "p2", "clasico")})
    meta.update(r_dup_nm=r_dup, r_dup_calibrado_nm=r_cal)
    return dict(px=px, geo=geo, gt=gt, pred=pred, man=man, b=b, cl=cl, p2=p2, meta=meta, barrido=bd, r_dup=r_dup)


# ----------------------------------------------------------------------------
# manifiesto y regresion
# ----------------------------------------------------------------------------

def entradas():
    rutas = pfh.entradas() + sorted(PFH_CRUDOS.glob("det_*.csv.gz")) + sorted((AQUI / "p2_fusion_hibrida").glob("*.csv"))
    return sorted(set(rutas))


def manifiesto():
    SALIDA.mkdir(parents=True, exist_ok=True)
    if MANIFIESTO.exists():
        print("ya existe el manifiesto: no se reescribe")
        return
    m = {str(r.relative_to(RAIZ)): pfh._sha(r) for r in entradas()}
    MANIFIESTO.write_text(json.dumps(m, indent=1, sort_keys=True))
    print(f"{len(m)} archivos -> {MANIFIESTO.relative_to(RAIZ)}")


def regresion():
    SALIDA.mkdir(parents=True, exist_ok=True)
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    for s in (0, 1):
        # R1: referencias por la via de fusion_espejo = archivos guardados
        for nombre, det in (("A45+Dcl", "clasico"), ("A45+P2ref+D", "p2")):
            c = pfh.correr("A45", det, s)
            d = pfh.tabla_detecciones(c)
            ref = pd.read_csv(PFH_CRUDOS / f"det_{nombre}_s{s}.csv.gz")
            dz = max(float(np.nanmax(np.abs(d[k].to_numpy() - ref[k].to_numpy()))) for k in ("z_A", "z_D_iv", "z_tri_D"))
            nan_ok = np.array_equal(np.isnan(d.z_tri_D.to_numpy()), np.isnan(ref.z_tri_D.to_numpy()))
            extra = ""
            if nombre == "A45+Dcl":
                fa = pd.read_csv(pfh.MANCHAS_DIR / f"detecciones_A45_s{s}.csv.gz")
                dz = max(dz, float(np.nanmax(np.abs(d.z_D_iv.to_numpy() - fa.z_D_iv.to_numpy()))))
                extra = " y detecciones_A45 de fusion_espejo_a45"
            chequeo(f"R1 s{s} {nombre} (fusion_espejo) = det_{nombre}_s{s} de p2_fusion_hibrida{extra}",
                    dz <= 1e-9 and nan_ok and len(d) == len(ref), f"{len(d)} detecciones, max |dz| {dz:.1e}")
            # R2: D reimplementada con una sola fuente = fusion_espejo.brazos
            pred, man, geo, px = c["pred"], c["man"].assign(origen="unica"), c["geo"], c["px"]
            cals, sigF, sigT = calibrar_por_origen(pred, man, c["gt"], geo, px, {"unica": ["unica"]})
            b = brazos_D(pred, man, geo, px, cals["unica"]["tabla_A"], sigF, sigT)
            dz2 = float(np.nanmax(np.abs(b["z_D_iv"] - c["z"]["D_iv"])))
            same_j = np.array_equal(b["j_D"], c["j"]["D_iv"])
            chequeo(f"R2 s{s} {nombre}: brazos_D con sigma_t por candidato (constante) = fusion_espejo.brazos",
                    same_j and dz2 <= 1e-9 and np.isclose(cals["unica"]["sigma_t"], c["cal"]["sigma_t"]),
                    f"mismas asignaciones: {same_j}; max |dz| {dz2:.1e}; sigma_t {cals['unica']['sigma_t']:.2f} nm")
        # C: union
        u = correr_union(s)
        man, px, geo, gt, pred = u["man"], u["px"], u["geo"], u["gt"], u["pred"]
        n_cl, n_p2 = len(u["cl"]), len(u["p2"])
        n = man.origen.value_counts()
        cons = (n.get("ambos", 0) + n.get("p2", 0) == n_p2) and (n.get("ambos", 0) + n.get("clasico", 0) == n_cl)
        usados_p = man.i_p2[man.i_p2 >= 0]
        usados_c = man.i_cl[man.i_cl >= 0]
        chequeo(f"C1 s{s}: conservacion de candidatos (cada deteccion de cada fuente aparece una vez)",
                cons and usados_p.is_unique and usados_c.is_unique,
                f"P2 {n_p2}, clasico {n_cl} -> ambos {n.get('ambos', 0)}, solo P2 {n.get('p2', 0)}, solo clasico {n.get('clasico', 0)}")
        # duplicados: entre fuentes no quedan pares a <= R_DUP; dos candidatos con el mismo reflejo GT (evaluacion)
        cruz = 0
        for v, idx in man.groupby("video_id").indices.items():
            mp = man.origen.to_numpy()[idx] == "p2"
            mc = man.origen.to_numpy()[idx] == "clasico"
            if mp.any() and mc.any():
                x, y = man.x_px.to_numpy()[idx], man.y_px.to_numpy()[idx]
                d = np.hypot(x[mp][:, None] - x[mc][None], y[mp][:, None] - y[mc][None]) * px
                cruz += int((d <= u["r_dup"]).sum())
        # con pid_refl unico por construccion (hungaro), mirar cuantos candidatos estan a <= 150 nm del mismo reflejo GT
        gr = gt[gt.reflejo_en_fov]
        dobles = 0
        for v, idx in man.groupby("video_id").indices.items():
            g = gr[gr.video_id == v]
            if not len(g):
                continue
            d = np.hypot(man.x_px.to_numpy()[idx][:, None] - g.x_reflejo_px.to_numpy()[None],
                         man.y_px.to_numpy()[idx][:, None] - g.y_reflejo_px.to_numpy()[None]) * px
            dobles += int(((d <= R_DUP_NM).sum(0) >= 2).sum())
        chequeo(f"C2 s{s}: sin duplicados entre fuentes tras la union", cruz == 0,
                f"pares P2-clasico residuales a <= {u['r_dup']:g} nm: {cruz}; reflejos GT con >= 2 candidatos a <= 150 nm "
                f"(evaluacion, informativo): {dobles}")
        # C3: radio de desduplicacion calibrado en 0-999
        bd = u["barrido"].assign(semilla=s)
        bd.to_csv(SALIDA / f"pud_dedup_calibracion_s{s}.csv", index=False)
        x = bd[bd.r_dup_nm == u["r_dup"]].iloc[0]
        x150 = bd[bd.r_dup_nm == R_DUP_NM].iloc[0]
        interior = R_DUP_GRID[0] < u["r_dup"] < R_DUP_GRID[-1]
        chequeo(f"C3 s{s}: radio de desduplicacion calibrado en 0-999 (minimo interior de la rejilla 25-300 nm)", interior,
                f"r_dup = {u['r_dup']:g} nm: errores {int(x.errores)} (distintos fusionados {int(x.distintos_fusionados)}, "
                f"mismo sin fusionar {int(x.mismo_sin_fusionar)}, de {int(x.ambos)} pares); a {R_DUP_NM:g} nm (a priori): "
                f"{int(x150.errores)}; a 25 nm: {int(bd.errores.iloc[0])}; distancia P2-clasico de los pares: mediana "
                f"{x.d_mediana_nm:.1f} nm, p99 {x.d_p99_nm:.1f} nm")
        # C4: coordenadas: las de la union son las de la fuente (sin transformar)
        okx = (np.allclose(man.x_px[man.i_p2 >= 0], u["p2"].x_px.to_numpy()[man.i_p2[man.i_p2 >= 0]]) and
               np.allclose(man[man.origen == "clasico"].x_px, u["cl"].x_px.to_numpy()[man.i_cl[man.origen == "clasico"]]))
        sP, _ = fm.st(u["p2"].x_px.to_numpy(), u["p2"].y_px.to_numpy(), u["p2"].video_id.to_numpy(), geo, px)
        chequeo(f"C4 s{s}: posiciones de la union = las de su fuente; mismo px y geometria", okx and abs(px - 98.48) < 0.01,
                f"px {px:.4f} nm; posiciones identicas: {okx}")
    pd.DataFrame(res).to_csv(SALIDA / "pud_regresion.csv", index=False)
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
        for nombre, det in (("A45+Dcl", "clasico"), ("A45+P2ref+D", "p2")):
            c = pfh.correr("A45", det, s)
            pfh.tabla_detecciones(c).assign(z_fin=lambda d: d.z_D_iv).to_csv(CRUDOS / f"det_{nombre}_s{s}.csv.gz", index=False)
            if nombre == "A45+Dcl":
                c["gt"].to_csv(CRUDOS / f"gt_s{s}.csv.gz", index=False)
        for nombre, r in (("A45+union+D", None), ("A45+union+D_r150", R_DUP_NM)):
            u = correr_union(s, r)
            tabla(u["pred"], u["gt"], u["man"], u["b"], origen=True).to_csv(CRUDOS / f"det_{nombre}_s{s}.csv.gz", index=False)
            u["man"].to_csv(CRUDOS / f"candidatos_{nombre}_s{s}.csv.gz", index=False)
            metas.append(dict(sistema=nombre, semilla=s, **u["meta"]))
            print(metas[-1], flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metas).to_csv(SALIDA / "pud_calibracion.csv", index=False)


# ----------------------------------------------------------------------------
# analisis
# ----------------------------------------------------------------------------

def cargar():
    T = {}
    vis = pd.read_csv(pfh.VISIB).rename(columns={"particle_id": "pid"}).set_index(CLAVES).reflejo_visible
    for s in (0, 1):
        for k in SISTEMAS_D + ["A45+union+D_r150"]:
            d = pd.read_csv(CRUDOS / f"det_{k}_s{s}.csv.gz")
            T[(k, s)] = d.assign(z_fin=d.z_D_iv)
        T[("A45", s)] = T[("A45+Dcl", s)].assign(z_fin=lambda d: d.z_A)
        for d in [T[(k, s)] for k in SISTEMAS]:
            d["refl_visible"] = vis.reindex(pd.MultiIndex.from_frame(d[CLAVES])).fillna(False).astype(bool).to_numpy()
    return T


def analisis():
    SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    B = pfh.Boot(N_BOOT, SEMILLA_BOOT)
    T = cargar()
    px = fm.sim.cargar_config(pfh.TEST / "config_simulador.json").pixel_nm
    filas = []
    F = pfh._fila

    for s in (0, 1):
        gt = pd.read_csv(CRUDOS / f"gt_s{s}.csv.gz")
        G = pfh.globales({k: T[(k, s)] for k in SISTEMAS}, gt, px, B)
        for k, m in G.items():
            for met, v in m.items():
                F(filas, bloque="global", semilla=s, sistema=k, metrica=met, v=v)
        for a, b in (("A45+union+D", "A45+Dcl"), ("A45+union+D", "A45+P2ref+D"), ("A45+union+D", "A45"),
                     ("A45+P2ref+D", "A45+Dcl"), ("A45+Dcl", "A45")):
            for met in ("recall", "precision", "jaccard", "rmse_z_nm", "rmse_lat_nm", "tp", "fp"):
                F(filas, bloque="global_dif", semilla=s, sistema=f"{a} - {b}", metrica=met, v=G[a][met] - G[b][met])
        Fm = {k: pfh.metricas_fusion(T[(k, s)], B) for k in SISTEMAS_D + ["A45+union+D_r150"]}
        Gs = pfh.globales({"A45+union+D_r150": T[("A45+union+D_r150", s)]}, gt, px, B)["A45+union+D_r150"]
        for met in ("rmse_z_nm", "jaccard"):
            F(filas, bloque="global", semilla=s, sistema="A45+union+D_r150", metrica=met, v=Gs[met])
        for k, m in Fm.items():
            for met, v in m.items():
                F(filas, bloque="fusion", semilla=s, sistema=k, metrica=met, v=v)
            d = T[(k, s)]
            base = (d.evaluable & d.video_id.isin(EVAL)).to_numpy()
            vid = d.video_id.to_numpy()
            cub = base & np.isfinite(d.z_tri_D.to_numpy())
            for nom, mm in (("correctas", cub & (d.correcto_D.to_numpy() == 1)), ("incorrectas", cub & (d.correcto_D.to_numpy() == 0))):
                F(filas, bloque="fusion", semilla=s, sistema=k, metrica=f"n_{nom}", v=B.s(vid, None, mm))
                F(filas, bloque="fusion", semilla=s, sistema=k, metrica=f"frac_{nom}_de_asociadas",
                  v=B.s(vid, None, mm) / B.s(vid, None, base))
        for a, b in (("A45+union+D", "A45+Dcl"), ("A45+union+D", "A45+P2ref+D"), ("A45+P2ref+D", "A45+Dcl"),
                     ("A45+union+D_r150", "A45+union+D")):
            for met in ("cobertura", "incorrectos", "rmse_correctas", "rmse_tri_correctas", "rmse_todas", "ganancia_todas",
                        "ganancia_cub", "ganancia_correctas", "frac300_todas"):
                F(filas, bloque="fusion_dif", semilla=s, sistema=f"{a} - {b}", metrica=met, v=Fm[a][met] - Fm[b][met])

        # mismos emisores: los cuatro sistemas comparten las asociadas de A45
        tabs = {k: T[(k, s)] for k in SISTEMAS}
        for k in SISTEMAS[1:]:
            assert (tabs[k][CLAVES].to_numpy() == tabs["A45"][CLAVES].to_numpy()).all()
        d0 = tabs["A45"]
        base = (d0.evaluable & d0.video_id.isin(EVAL)).to_numpy()
        vid, zg = d0.video_id.to_numpy(), d0.z_gt.to_numpy()
        e = {k: tabs[k].z_fin.to_numpy() - zg for k in SISTEMAS}
        cub = {k: np.isfinite(tabs[k].z_tri_D.to_numpy()) for k in SISTEMAS_D}
        cor = {k: tabs[k].correcto_D.to_numpy() == 1 for k in SISTEMAS_D}
        conj = {"todas las asociadas": base, "cubiertas por los tres D": base & cub["A45+Dcl"] & cub["A45+P2ref+D"] & cub["A45+union+D"],
                "correctas en los tres D": base & cor["A45+Dcl"] & cor["A45+P2ref+D"] & cor["A45+union+D"],
                "cubiertas por union y P2ref": base & cub["A45+P2ref+D"] & cub["A45+union+D"],
                "cubiertas por union y clasico": base & cub["A45+Dcl"] & cub["A45+union+D"],
                "cubiertas solo por la union (ni P2ref)": base & cub["A45+union+D"] & ~cub["A45+P2ref+D"]}
        for nom, m in conj.items():
            F(filas, bloque="mismos", semilla=s, sistema="n", metrica=nom, v=np.array([m.sum()] * 2, float))
            R = {k: B.rmse(vid, e[k], m) for k in SISTEMAS}
            for k in SISTEMAS:
                F(filas, bloque="mismos", semilla=s, sistema=k, metrica=nom, v=R[k])
            for a, b in (("A45+union+D", "A45+Dcl"), ("A45+union+D", "A45+P2ref+D"), ("A45+union+D", "A45")):
                F(filas, bloque="mismos", semilla=s, sistema=f"{a} - {b}", metrica=nom, v=R[a] - R[b])
    tabla_m = pd.DataFrame(filas)
    tabla_m.to_csv(SALIDA / "pud_metricas.csv", index=False)

    ori = origenes(T, B)
    ori.to_csv(SALIDA / "pud_origen.csv", index=False)
    gru = gruesos(T)
    gru.to_csv(SALIDA / "pud_gruesos.csv", index=False)
    rang = rangos(T, B)
    rang.to_csv(SALIDA / "pud_rangos.csv", index=False)
    figuras(tabla_m, rang, ori, gru)
    (SALIDA / "pud_meta.json").write_text(json.dumps(dict(
        n_boot=N_BOOT, semilla_bootstrap=SEMILLA_BOOT, unidad_remuestreo="video_id (imagenes 1000-1999)",
        r_dup_a_priori_nm=R_DUP_NM, r_dup="calibrado en 0-999 por semilla (pud_calibracion.csv)", detector_clasico=dict(r=R_DET, k=K_DET), umbral_cabeza=pfh.UMBRAL_P2,
        calibracion="imagenes 0-999, por origen", segundos=round(time.time() - t0, 1)), indent=1))
    print(f"analisis listo en {time.time() - t0:.0f} s")


def origenes(T, B):
    """Asociaciones de la union por origen del reflejo emparejado; recuperadas solo por el
    clasico; asociaciones incorrectas nuevas frente al hibrido y frente a A45 + Dcl."""
    filas = []
    for s in (0, 1):
        u, h, c = T[("A45+union+D", s)], T[("A45+P2ref+D", s)], T[("A45+Dcl", s)]
        base = (u.evaluable & u.video_id.isin(EVAL)).to_numpy()
        vid, zg = u.video_id.to_numpy(), u.z_gt.to_numpy()
        cub = base & np.isfinite(u.z_tri_D.to_numpy())
        cor = u.correcto_D.to_numpy()
        for o in ("ambos", "p2", "clasico"):
            m = cub & (u.origen.to_numpy() == o)
            e_u, e_a = u.z_fin.to_numpy() - zg, u.z_A.to_numpy() - zg
            for nom, v in (("n", np.array([m.sum()] * 2, float)), ("frac correctas", B.frac(vid, cor == 1, m)),
                           ("frac reflejo visible", B.frac(vid, u.refl_visible.to_numpy(), m)),
                           ("rmse red", B.rmse(vid, e_a, m)), ("rmse union", B.rmse(vid, e_u, m)),
                           ("rmse union, correctas", B.rmse(vid, e_u, m & (cor == 1))),
                           ("rmse red, correctas", B.rmse(vid, e_a, m & (cor == 1)))):
                pfh._fila(filas, bloque=f"origen {o}", semilla=s, medida=nom, v=v)
        # asociaciones que la union agrega frente al hibrido
        ch = np.isfinite(h.z_tri_D.to_numpy())
        nuevas = cub & ~ch
        for nom, m in (("union cubre, hibrido no", nuevas),
                       ("union cubre, hibrido no, origen clasico", nuevas & (u.origen.to_numpy() == "clasico"))):
            pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida=f"{nom}: n", v=np.array([m.sum()] * 2, float))
            pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida=f"{nom}: frac correctas", v=B.frac(vid, cor == 1, m))
            pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida=f"{nom}: rmse red",
                      v=B.rmse(vid, u.z_A.to_numpy() - zg, m))
            pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida=f"{nom}: rmse union",
                      v=B.rmse(vid, u.z_fin.to_numpy() - zg, m))
        perdidas = base & ch & ~np.isfinite(u.z_tri_D.to_numpy())
        pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida="hibrido cubre, union no: n",
                  v=np.array([perdidas.sum()] * 2, float))
        cambia = base & ch & np.isfinite(u.z_tri_D.to_numpy()) & (np.abs(u.z_fin.to_numpy() - h.z_fin.to_numpy()) > 1e-6)
        pfh._fila(filas, bloque="frente al hibrido", semilla=s, medida="los dos cubren, z distinta: n",
                  v=np.array([cambia.sum()] * 2, float))
        # incorrectas nuevas
        for ref, d in (("hibrido", h), ("A45+Dcl", c)):
            cr = d.correcto_D.to_numpy()
            nueva = base & (cor == 0) & (cr != 0)                # incorrecta en la union, no incorrecta en la referencia
            quitada = base & (cr == 0) & (cor != 0)
            for nom, m in (("incorrectas nuevas", nueva), ("incorrectas corregidas o quitadas", quitada)):
                pfh._fila(filas, bloque=f"incorrectas frente a {ref}", semilla=s, medida=f"{nom}: n", v=np.array([m.sum()] * 2, float))
            for o in ("ambos", "p2", "clasico"):
                pfh._fila(filas, bloque=f"incorrectas frente a {ref}", semilla=s, medida=f"incorrectas nuevas, origen {o}: n",
                          v=np.array([(nueva & (u.origen.to_numpy() == o)).sum()] * 2, float))
            pfh._fila(filas, bloque=f"incorrectas frente a {ref}", semilla=s, medida="incorrectas nuevas: rmse union",
                      v=B.rmse(vid, u.z_fin.to_numpy() - zg, nueva))
        # reflejos GT recuperados solo por el clasico (candidatos de la union, evaluacion)
        man = pd.read_csv(CRUDOS / f"candidatos_A45+union+D_s{s}.csv.gz")
        me = man[man.video_id.isin(EVAL)]
        for o in ("ambos", "p2", "clasico"):
            x = me[me.origen == o]
            filas.append(dict(bloque="candidatos (1000-1999)", semilla=s, medida=f"origen {o}: n", valor=float(len(x)),
                              ic_lo=np.nan, ic_hi=np.nan))
            filas.append(dict(bloque="candidatos (1000-1999)", semilla=s, medida=f"origen {o}: asociados a un reflejo GT",
                              valor=float((x.pid_refl >= 0).sum()), ic_lo=np.nan, ic_hi=np.nan))
    return pd.DataFrame(filas)


def gruesos(T):
    """Errores gruesos (|e| > 300 nm) sobre las asociadas de A45: corregidos, mejorados,
    sin cambio, empeorados y nuevos, por sistema D."""
    filas = []
    for s in (0, 1):
        d0 = T[("A45", s)]
        base = (d0.evaluable & d0.video_id.isin(EVAL)).to_numpy()
        eA = np.abs(d0.z_A.to_numpy() - d0.z_gt.to_numpy())
        g = base & (eA > fm.R_Z)
        for k in SISTEMAS_D:
            d = T[(k, s)]
            e = np.abs(d.z_fin.to_numpy() - d.z_gt.to_numpy())
            cub = np.isfinite(d.z_tri_D.to_numpy())
            cor = d.correcto_D.to_numpy() == 1
            f = dict(semilla=s, sistema=k, gruesos_A45=int(g.sum()),
                     gruesos_cubiertos=int((g & cub).sum()), gruesos_cubiertos_correctos=int((g & cub & cor).sum()),
                     corregidos=int((g & (e <= fm.R_Z)).sum()),
                     mejorados_siguen_gruesos=int((g & (e > fm.R_Z) & (e < eA - 1e-6)).sum()),
                     sin_cambio=int((g & (np.abs(e - eA) <= 1e-6)).sum()),
                     empeorados=int((g & (e > eA + 1e-6)).sum()),
                     nuevos_gruesos=int((base & (eA <= fm.R_Z) & (e > fm.R_Z)).sum()),
                     gruesos_finales=int((base & (e > fm.R_Z)).sum()),
                     no_gruesos_empeorados_mas_50nm=int((base & (eA <= fm.R_Z) & (e > eA + 50)).sum()),
                     no_gruesos_mejorados_mas_50nm=int((base & (eA <= fm.R_Z) & (e < eA - 50)).sum()))
            gv = g & ~cub
            f["gruesos_sin_reflejo_visible_frac"] = float((~d0.refl_visible.to_numpy()[g]).mean())
            f["gruesos_no_cubiertos"] = int(gv.sum())
            filas.append(f)
    return pd.DataFrame(filas)


def rangos(T, B):
    filas = []
    for s in (0, 1):
        d0 = T[("A45", s)]
        base = (d0.evaluable & d0.video_id.isin(EVAL)).to_numpy()
        vid, zg = d0.video_id.to_numpy(), d0.z_gt.to_numpy()
        e = {k: T[(k, s)].z_fin.to_numpy() - zg for k in SISTEMAS}
        for var, bordes in BORDES.items():
            x = d0[var].to_numpy(float)
            for i in range(len(bordes) - 1):
                mm = (x >= bordes[i]) & (x < bordes[i + 1])
                for k in SISTEMAS_D:
                    f = pfh.metricas_fusion(T[(k, s)], B, mm)
                    for met in ("cobertura", "incorrectos", "rmse_correctas", "rmse_todas"):
                        p, lo, hi = pfh.ic(f[met])
                        filas.append(dict(semilla=s, variable=var, desde=bordes[i], hasta=bordes[i + 1], sistema=k,
                                          metrica=met, valor=p, ic_lo=lo, ic_hi=hi, n=int((base & mm).sum())))
                m = base & mm
                for a, b in (("A45+union+D", "A45+Dcl"), ("A45+union+D", "A45+P2ref+D")):
                    p, lo, hi = pfh.ic(B.rmse(vid, e[a], m) - B.rmse(vid, e[b], m))
                    filas.append(dict(semilla=s, variable=var, desde=bordes[i], hasta=bordes[i + 1], sistema=f"{a} - {b}",
                                      metrica="dif_rmse_mismos", valor=p, ic_lo=lo, ic_hi=hi, n=int(m.sum())))
    return pd.DataFrame(filas)


def figuras(tabla_m, rang, ori, gru):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
    paneles = [("fusion", "cobertura", "cobertura de D"), ("fusion", "incorrectos", "asociaciones incorrectas"),
               ("fusion", "rmse_correctas", "RMSE z, asociaciones correctas [nm]"),
               ("global", "rmse_z_nm", "RMSE z de los TP (cilindro) [nm]"),
               ("fusion", "rmse_todas", "RMSE z, todas las asociadas [nm]"),
               ("fusion", "ganancia_todas", "ganancia de D, todas las asociadas [nm]")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    for ax, (bloque, met, tit) in zip(axes.flat, paneles):
        sis = SISTEMAS if bloque == "global" else SISTEMAS_D
        for s, desp in ((0, -0.12), (1, 0.12)):
            for i, k in enumerate(sis):
                r = tabla_m[(tabla_m.bloque == bloque) & (tabla_m.semilla == s) & (tabla_m.sistema == k) & (tabla_m.metrica == met)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.errorbar(i + desp, r.valor, yerr=[[r.valor - r.ic_lo], [r.ic_hi - r.valor]], fmt="o" if s == 0 else "s",
                            mfc=COLOR[k] if s == 0 else "white", color=COLOR[k], ms=5, capsize=2)
        ax.set_xticks(range(len(sis)), [k.replace("+", "+\n") for k in sis], fontsize=7)
        ax.set_title(tit, fontsize=9)
    axes[0, 0].plot([], [], "o", color="k", label="s0")
    axes[0, 0].plot([], [], "s", mfc="white", color="k", label="s1")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Imagenes 1000-1999; IC 95 % por bootstrap de imagenes", fontsize=9)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pud_sistemas.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pud_sistemas.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    etq = {"snr": "SNR del real", "d_espejo_nm": "distancia al espejo [nm]"}
    for row, var in enumerate(("snr", "d_espejo_nm")):
        for s, ls in ((0, "-"), (1, "--")):
            for k in SISTEMAS_D:
                for col, met in ((0, "cobertura"), (1, "rmse_correctas")):
                    t = rang[(rang.semilla == s) & (rang.variable == var) & (rang.sistema == k) & (rang.metrica == met)]
                    hi = np.where(np.isinf(t.hasta), t.desde * 1.5, t.hasta)
                    axes[row, col].plot(0.5 * (t.desde + hi), t.valor, ls, marker="o", ms=3, color=COLOR[k], label=f"{k} s{s}")
            for k, col in (("A45+union+D - A45+Dcl", COLOR["A45+Dcl"]), ("A45+union+D - A45+P2ref+D", COLOR["A45+P2ref+D"])):
                t = rang[(rang.semilla == s) & (rang.variable == var) & (rang.sistema == k)]
                hi = np.where(np.isinf(t.hasta), t.desde * 1.5, t.hasta)
                axes[row, 2].errorbar(0.5 * (t.desde + hi), t.valor, yerr=[t.valor - t.ic_lo, t.ic_hi - t.valor], ls=ls,
                                      marker="o", ms=3, capsize=2, color=col, label=f"union - {k.split(' - ')[1]} s{s}")
        axes[row, 2].axhline(0, color="k", lw=0.7)
        for col in range(3):
            axes[row, col].set_xlabel(etq[var])
            if var == "snr":
                axes[row, col].set_xscale("log")
        axes[row, 0].set_ylabel("cobertura de D")
        axes[row, 1].set_ylabel("RMSE z, correctas [nm]")
        axes[row, 2].set_ylabel("dif. RMSE z, mismos emisores [nm]")
    axes[0, 0].legend(fontsize=6, ncol=2)
    axes[0, 2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pud_rangos.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pud_rangos.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for s, desp in ((0, -0.2), (1, 0.2)):
        for i, o in enumerate(("ambos", "p2", "clasico")):
            r = ori[(ori.semilla == s) & (ori.bloque == f"origen {o}")].set_index("medida")
            axes[0].bar(i + desp - 0.09, r.loc["rmse red, correctas", "valor"], 0.18, color=COLOR["A45"], alpha=1 if s == 0 else 0.6,
                        label="A45 sola" if i == 0 and s == 0 else None)
            axes[0].bar(i + desp + 0.09, r.loc["rmse union, correctas", "valor"], 0.18, color=COLOR["A45+union+D"],
                        alpha=1 if s == 0 else 0.6, label="union + D" if i == 0 and s == 0 else None)
            axes[0].text(i + desp, 2, f"n={int(r.loc['n', 'valor'])}", ha="center", fontsize=6, rotation=90, color="white")
    axes[0].set_xticks(range(3), ["ambos\n(posicion P2)", "solo P2", "solo clasico"])
    axes[0].set_ylabel("RMSE z, asociaciones correctas [nm]")
    axes[0].set_title("Por origen del reflejo emparejado (s0 opaco, s1 claro)", fontsize=9)
    axes[0].legend(fontsize=7)
    cats = ["corregidos", "mejorados_siguen_gruesos", "sin_cambio", "empeorados", "nuevos_gruesos"]
    for s, desp in ((0, -0.2), (1, 0.2)):
        for j, k in enumerate(SISTEMAS_D):
            r = gru[(gru.semilla == s) & (gru.sistema == k)].iloc[0]
            x = np.arange(len(cats)) + desp + (j - 1) * 0.12
            axes[1].bar(x, [r[c] for c in cats], 0.12, color=COLOR[k], alpha=1 if s == 0 else 0.6,
                        label=k if s == 0 else None)
    axes[1].set_xticks(range(len(cats)), ["corregidos", "mejorados\n(> 300)", "sin cambio", "empeorados", "nuevos\ngruesos"])
    axes[1].set_ylabel("emisores")
    axes[1].set_title("Errores gruesos de A45 (|e| > 300 nm, 1000-1999)", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_pud_origen_gruesos.png", dpi=200, bbox_inches="tight")
    fig.savefig(SALIDA / "fig_pud_origen_gruesos.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# verificar
# ----------------------------------------------------------------------------

def verificar():
    res = []

    def chequeo(nombre, ok, detalle):
        res.append(dict(chequeo=nombre, pasa=bool(ok), detalle=detalle))
        print(f"[{'PASA' if ok else 'FALLA'}] {nombre}: {detalle}", flush=True)

    reg = pd.read_csv(SALIDA / "pud_regresion.csv")
    chequeo("V0 regresion, coordenadas y duplicados (pud_regresion.csv)", reg.pasa.all(), f"{int(reg.pasa.sum())} de {len(reg)}")
    T = cargar()
    ok, det = True, []
    for s in (0, 1):
        x = [T[(k, s)] for k in SISTEMAS]
        mismos = all(d[CLAVES + ["x_px", "y_px", "z_nm", "z_A"]].equals(x[0][CLAVES + ["x_px", "y_px", "z_nm", "z_A"]]) for d in x)
        sinD = all(np.allclose(d.z_fin[~np.isfinite(d.z_tri_D)], d.z_A[~np.isfinite(d.z_tri_D)]) for d in x[1:])
        for k in ("A45+Dcl", "A45+P2ref+D"):
            ref = pd.read_csv(PFH_CRUDOS / f"det_{k}_s{s}.csv.gz")
            mismos &= np.allclose(T[(k, s)].z_D_iv, ref.z_D_iv, equal_nan=True)
        ok &= mismos and sinD
        det.append(f"s{s}: mismas detecciones de A45 en los 4 sistemas y referencias = p2_fusion_hibrida: {mismos}; sin reflejo = A45: {sinD}")
    chequeo("V1 sistemas", ok, "; ".join(det))
    if MANIFIESTO.exists():
        m0 = json.loads(MANIFIESTO.read_text())
        cambiados = [k for k, v in m0.items() if pfh._sha(RAIZ / k) != v]
        chequeo("V2 entradas de solo lectura sin cambios (sha256)", not cambiados, f"{len(m0)} archivos; cambiados: {cambiados or 'ninguno'}")
    else:
        chequeo("V2 entradas de solo lectura", False, "falta el manifiesto")
    pd.DataFrame(res).to_csv(SALIDA / "pud_verificacion.csv", index=False)
    fallas = [r["chequeo"] for r in res if not r["pasa"]]
    print(f"\n{len(res) - len(fallas)} de {len(res)} pasan" + (f"; fallan {fallas}" if fallas else ""))
    if fallas:
        sys.exit(1)


if __name__ == "__main__":
    for parte in sys.argv[1:] or ["analisis"]:
        {"manifiesto": manifiesto, "regresion": regresion, "evaluar": evaluar, "analisis": analisis,
         "verificar": verificar}[parte]()
