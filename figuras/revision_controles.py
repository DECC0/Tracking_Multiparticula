"""
Controles complementarios de la revision metodologica (resultados/revision_metodologica_final.md).
No entrena, no cambia ningun parametro ni umbral, no toca A45/P2/P3 ni sus checkpoints y no
reemplaza ninguna metrica anterior: solo lee predicciones guardadas (y, para el control A, la
salida de localizacion/infer_p3.py --modo fijo sobre el test gemelo sin luz de reflejo).

    # control A (EXPLORATORIO): P3 fijo en las 2000 imagenes del test 4 sin luz de reflejo
    for s in 0 1; do LD_PRELOAD=... $PY localizacion/infer_p3.py localizacion/datos/test_celula45fijo_sinrefl_b45_cerca \\
        --modo fijo --semilla $s --dispositivo cuda --procesos 12 --salida localizacion/datos/revision/p3fijo_test4sin_s$s_gpu.csv; done
    $PY figuras/revision_controles.py sin_reflejo
    # control B: A45, A45 + union + D y P3 fijo sobre exactamente los mismos emisores (tests 5 y 6, imagenes 1000-1999)
    $PY figuras/revision_controles.py mismos
    # verificacion de que las cifras de union + D de cada test salen de su propio CSV
    $PY figuras/revision_controles.py procedencia
-> figuras/revision/*.csv
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import p3_evaluacion as pe  # noqa: E402  (rutas, EVAL, PX, N_BOOT, SEMILLA_BOOT)
import fusion_espejo as fm  # noqa: E402
from metricas import evaluar  # noqa: E402

SALIDA = AQUI / "revision"
REV = pe.DATOS / "revision"
FIJO = pe.EVD / "fijo"
R_Z = 300.0


class Boot:
    """Bootstrap pareado por imagen (multinomial, fila 0 = muestra original), como
    p2_fusion_hibrida.Boot pero sobre un conjunto de imagenes cualquiera."""

    def __init__(self, imgs, n_boot=pe.N_BOOT, semilla=pe.SEMILLA_BOOT):
        self.img = np.asarray(imgs)
        n = len(self.img)
        rng = np.random.default_rng(semilla)
        self.W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=n_boot)])

    def s(self, vid, x=None, m=None):
        vid = np.asarray(vid)
        x = np.ones(len(vid)) if x is None else np.nan_to_num(np.asarray(x, float))
        ok = np.isin(vid, self.img) if m is None else (np.asarray(m, bool) & np.isin(vid, self.img))
        return self.W @ np.bincount(np.searchsorted(self.img, vid[ok]), weights=x[ok], minlength=len(self.img))

    def rmse(self, vid, e):
        return np.sqrt(self.s(vid, np.asarray(e) ** 2) / np.maximum(self.s(vid), 1))

    def frac(self, vid, x):
        return self.s(vid, x) / np.maximum(self.s(vid), 1)

    def mediana(self, vid, x):
        """Mediana ponderada por los pesos de cada replica (peso de un elemento = peso de su imagen)."""
        vid, x = np.asarray(vid), np.asarray(x, float)
        o = np.argsort(x, kind="stable")
        w = self.W[:, np.searchsorted(self.img, vid[o])]
        c = np.cumsum(w, 1)
        k = (c >= c[:, -1:] / 2).argmax(1)
        return x[o][k]


def ic(v):
    v = np.asarray(v, float)
    r = v[1:][np.isfinite(v[1:])]
    return float(v[0]), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def fila(lista, v, **kw):
    p, lo, hi = ic(v)
    lista.append(dict(**kw, valor=p, ic_lo=lo, ic_hi=hi))


def gt_de(t, imgs):
    gt = pd.read_csv(pe.TESTS[t] / "ground_truth.csv")
    gt["evaluable"] = gt.en_fov & gt.en_rango_z
    return gt[gt.video_id.isin(imgs)].assign(en_fov=lambda d: d.evaluable).reset_index(drop=True)


def tabla_errores(p, g):
    """Por emisor evaluable: TP del cilindro 150/300 (dz del emparejamiento de evaluate.py) y
    asociacion en dos pasos (fusion_espejo.asociar_dos_pasos: el cilindro y despues solo lateral
    <= 150 nm entre lo que queda libre), que admite |dz| > 300 nm. Los duplicados no se asocian."""
    ge, pe_ = evaluar(p, g, pe.PX, 150.0, R_Z)
    tp = ge[ge.en_fov & ge.detectado][["video_id", "particle_id", "dz_nm"]].rename(columns={"dz_nm": "dz_tp"})
    i = fm.asociar_dos_pasos(p, g, pe.PX)
    ok = (i >= 0) & g.evaluable.to_numpy()[np.maximum(i, 0)]
    a = pd.DataFrame({"video_id": g.video_id.to_numpy()[i[ok]], "particle_id": g.particle_id.to_numpy()[i[ok]],
                      "dz_asoc": p.z_nm.to_numpy()[ok] - g.z_nm.to_numpy()[i[ok]]}).drop_duplicates(["video_id", "particle_id"])
    n_fp = int((~pe_.tp & ~pe_.fuera_fov).sum())
    return ge, pe_, tp, a, n_fp


def metricas_base(B, ge, pe_, tp, a):
    gv = ge[ge.en_fov]
    vid, det = gv.video_id.to_numpy(), gv.detectado.to_numpy()
    n, ntp = B.s(vid), B.s(vid, det)
    fp = B.s(pe_.video_id.to_numpy(), (~pe_.tp & ~pe_.fuera_fov).to_numpy())
    return dict(n_detecciones=B.s(pe_.video_id.to_numpy()), tp=ntp, fp=fp, recall=ntp / n, precision=ntp / (ntp + fp),
                jaccard=ntp / (n + fp), rmse_z_tp=B.rmse(tp.video_id, tp.dz_tp),
                rmse_lat_tp=np.sqrt(B.s(vid, (gv.dx_nm ** 2 + gv.dy_nm ** 2).to_numpy(), det) / ntp),
                gruesos_300=B.s(a.video_id, np.abs(a.dz_asoc.to_numpy()) > R_Z), n_asociados=B.s(a.video_id))


# ---------------------------------------------------------------- control A
def sin_reflejo():
    SALIDA.mkdir(parents=True, exist_ok=True)
    t = "test4sin"
    imgs = np.arange(2000)
    # mismas imagenes que las precalculadas de P3 (de ahi salen los candidatos por imagen)
    base = np.load(pe.P3D / "test4sin_base.npz")["imagenes"]
    carpeta = np.load(pe.TESTS[t] / "imagenes.npy", mmap_mode="r")
    assert np.array_equal(np.asarray(carpeta)[:, 0], base), "las imagenes precalculadas no son las del test"
    g = gt_de(t, imgs)
    filas, casos, resumen_casos = [], [], []
    for subconj, ims in (("0-1999", imgs), ("1000-1999", pe.EVAL)):
        B = Boot(ims)
        for s in (0, 1):
            a45 = pd.read_csv(pe.eval_a45(t, s) / "predicciones.csv", float_precision="round_trip").assign(frame=0)
            p3 = pd.read_csv(REV / f"p3fijo_test4sin_s{s}_gpu.csv", float_precision="round_trip")
            S = {k: d[d.video_id.isin(ims)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]].reset_index(drop=True)
                 for k, d in (("A45", a45), ("P3 fijo", p3))}
            gs = g[g.video_id.isin(ims)].reset_index(drop=True)
            M, A = {}, {}
            for k, p in S.items():
                ge, pe_, tp, a, _ = tabla_errores(p, gs)
                M[k] = metricas_base(B, ge, pe_, tp, a)
                A[k] = a
            comun = A["A45"][["video_id", "particle_id"]].merge(A["P3 fijo"][["video_id", "particle_id"]])
            for k in S:
                e = comun.merge(A[k]).dz_asoc.to_numpy()
                M[k]["rmse_z_asociados_mismos"] = B.rmse(comun.video_id, e)
                M[k]["gruesos_300_mismos"] = B.s(comun.video_id, np.abs(e) > R_Z)
                M[k]["mediana_abs_dz_mismos"] = B.mediana(comun.video_id, np.abs(e))
            for k, m in M.items():
                for met, v in m.items():
                    fila(filas, v, subconjunto=subconj, semilla=s, sistema=k, metrica=met)
            for met in M["A45"]:
                fila(filas, M["P3 fijo"][met] - M["A45"][met], subconjunto=subconj, semilla=s, sistema="P3 fijo - A45", metrica=met)
            if subconj != "0-1999":
                continue
            # casos por imagen: candidatos (todos espurios: no hay luz de reflejo) y cambio de la prediccion
            n = np.load(pe.P3D / f"test4sin_s{s}.npz")
            assert len(n["det_video_id"]) == len(a45)
            cand = pd.DataFrame({"video_id": n["cand_video_id"], "origen": np.where(n["cand_origen_id"] == 0, "p2", "clasico"),
                                 "snr": n["cand_snr"]})
            nc = cand.groupby("video_id").size().reindex(imgs, fill_value=0)
            ncl = cand[cand.origen == "clasico"].groupby("video_id").size().reindex(imgs, fill_value=0)
            pa, pp = S["A45"], S["P3 fijo"]
            # empareja detecciones A45 <-> P3 por imagen (hungaro lateral 150 nm, como p3_ablacion.comparar)
            ia = fm.asociar(pp, pa.assign(z_nm=0.0), pe.PX, 150.0, np.inf, cols=("x_px", "y_px", None))
            dzp = np.full(len(pp), np.nan)
            dzp[ia >= 0] = pp.z_nm.to_numpy()[ia >= 0] - pa.z_nm.to_numpy()[ia[ia >= 0]]
            pp2 = pp.assign(dz_vs_a45=dzp, emparejada=ia >= 0)
            por_img = pp2.groupby("video_id").agg(max_abs_dz=("dz_vs_a45", lambda x: np.nanmax(np.abs(x)) if np.isfinite(x).any() else 0.0),
                                                 n_p3=("x_px", "size"), sin_par=("emparejada", lambda x: int((~x).sum())))
            por_img = por_img.reindex(imgs).fillna({"max_abs_dz": 0.0, "n_p3": 0, "sin_par": 0})
            por_img["n_a45"] = pa.groupby("video_id").size().reindex(imgs, fill_value=0)
            por_img["n_cand"] = nc.to_numpy()
            por_img["n_cand_clasico"] = ncl.to_numpy()
            por_img["cambia"] = (por_img.max_abs_dz > 0) | (por_img.n_p3 != por_img.n_a45) | (por_img.sin_par > 0)
            # errores gruesos por emisor que aparecen o desaparecen
            ea = A["A45"].rename(columns={"dz_asoc": "e_a45"}).merge(A["P3 fijo"].rename(columns={"dz_asoc": "e_p3"}), how="outer")
            ea["g_a45"], ea["g_p3"] = np.abs(ea.e_a45) > R_Z, np.abs(ea.e_p3) > R_Z
            nuevos = ea[~ea.g_a45 & ea.g_p3 & ea.e_a45.notna()]
            quitados = ea[ea.g_a45 & ~ea.g_p3 & ea.e_p3.notna()]
            ea["dabs"] = np.abs(ea.e_p3) - np.abs(ea.e_a45)
            cambiados = ea[np.isfinite(ea.dabs) & (ea.dabs != 0)]
            c = por_img
            resumen_casos.append(dict(
                semilla=s, imagenes=len(imgs), imagenes_con_candidatos=int((c.n_cand > 0).sum()),
                candidatos=int(c.n_cand.sum()), candidatos_clasico=int(c.n_cand_clasico.sum()),
                candidatos_p2=int(c.n_cand.sum() - c.n_cand_clasico.sum()),
                imagenes_que_cambian=int(c.cambia.sum()), cambian_sin_candidatos=int((c.cambia & (c.n_cand == 0)).sum()),
                cambian_con_solo_clasico=int((c.cambia & (c.n_cand > 0) & (c.n_cand == c.n_cand_clasico)).sum()),
                imagenes_n_detecciones_distinto=int((c.n_p3 != c.n_a45).sum()),
                detecciones_con_dz_distinto=int(np.nansum(np.abs(dzp) > 0)),
                dz_vs_a45_abs_mediana_nm=float(np.nanmedian(np.abs(dzp[np.abs(dzp) > 0]))) if np.nansum(np.abs(dzp) > 0) else 0.0,
                dz_vs_a45_abs_max_nm=float(np.nanmax(np.abs(dzp))),
                emisores_error_cambia=len(cambiados), emisores_error_mejora=int((cambiados.dabs < 0).sum()),
                emisores_error_empeora=int((cambiados.dabs > 0).sum()),
                gruesos_nuevos=len(nuevos), gruesos_corregidos=len(quitados)))
            casos.append(c.reset_index().rename(columns={"index": "video_id"}).assign(semilla=s))
    tab = pd.DataFrame(filas)
    tab.to_csv(SALIDA / "control_a_sin_reflejo.csv", index=False)
    rc = pd.DataFrame(resumen_casos)
    rc.to_csv(SALIDA / "control_a_casos_resumen.csv", index=False)
    pd.concat(casos).to_csv(SALIDA / "control_a_casos_por_imagen.csv.gz", index=False)
    _imprimir(tab, ["subconjunto", "semilla"])
    print(rc.T.to_string())


# ---------------------------------------------------------------- control B
SIST_B = ["A45", "A45+union+D", "P3 fijo"]
PARES_B = [("P3 fijo", "A45"), ("P3 fijo", "A45+union+D"), ("A45+union+D", "A45")]


def sistemas_b(t, s):
    a45 = pd.read_csv(pe.eval_a45(t, s) / "predicciones.csv", float_precision="round_trip").assign(frame=0)
    u = pd.read_csv(pe.EVD / f"union_{t}_s{s}.csv.gz")
    p3 = pd.read_csv(FIJO / f"p3fijo_{t}_s{s}_gpu.csv", float_precision="round_trip")
    S = {"A45": a45, "A45+union+D": u.assign(z_nm=u.z_D_iv), "P3 fijo": p3}
    return {k: d[d.video_id.isin(pe.EVAL)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]].reset_index(drop=True)
            for k, d in S.items()}


def mismos():
    SALIDA.mkdir(parents=True, exist_ok=True)
    B = Boot(pe.EVAL)
    filas, ns = [], []
    for t in ("test5", "test6"):
        g = gt_de(t, pe.EVAL)
        for s in (0, 1):
            S = sistemas_b(t, s)
            TP, AS, M = {}, {}, {}
            for k, p in S.items():
                ge, pe_, tp, a, _ = tabla_errores(p, g)
                TP[k], AS[k] = tp, a
                M[k] = {"rmse_z_tp_original": B.rmse(tp.video_id, tp.dz_tp), "n_tp_propios": B.s(tp.video_id)}
            claves = ["video_id", "particle_id"]
            ctp, cas = TP["A45"][claves], AS["A45"][claves]
            for k in SIST_B[1:]:
                ctp, cas = ctp.merge(TP[k][claves]), cas.merge(AS[k][claves])
            ns.append(dict(test=t, semilla=s, tp_comunes=len(ctp), asociados_comunes=len(cas),
                           **{f"tp_{k}": len(TP[k]) for k in SIST_B}, **{f"asociados_{k}": len(AS[k]) for k in SIST_B}))
            E = {}
            for k in SIST_B:
                etp = ctp.merge(TP[k]).dz_tp.to_numpy()
                eas = cas.merge(AS[k]).dz_asoc.to_numpy()
                E[k] = eas
                M[k].update(rmse_z_tp_comunes=B.rmse(ctp.video_id, etp), rmse_z_asociados_comunes=B.rmse(cas.video_id, eas),
                            mediana_abs_dz_asociados_comunes=B.mediana(cas.video_id, np.abs(eas)),
                            frac_gt300_asociados_comunes=B.frac(cas.video_id, np.abs(eas) > R_Z),
                            n_gt300_asociados_comunes=B.s(cas.video_id, np.abs(eas) > R_Z),
                            rmse_z_asociados_comunes_sin_gruesos=np.sqrt(B.s(cas.video_id, eas ** 2, np.abs(eas) <= R_Z)
                                                                         / B.s(cas.video_id, None, np.abs(eas) <= R_Z)))
            for k, m in M.items():
                for met, v in m.items():
                    fila(filas, v, test=t, semilla=s, sistema=k, metrica=met)
            for a_, b_ in PARES_B:
                for met in M[a_]:
                    if met.startswith("n_tp"):
                        continue
                    fila(filas, M[a_][met] - M[b_][met], test=t, semilla=s, sistema=f"{a_} - {b_}", metrica=met)
            print(f"{t} s{s} listo", flush=True)
    tab = pd.DataFrame(filas)
    tab.to_csv(SALIDA / "control_b_mismos_emisores.csv", index=False)
    nn = pd.DataFrame(ns)
    nn.to_csv(SALIDA / "control_b_conteos.csv", index=False)
    _imprimir(tab, ["test", "semilla"])
    print(nn.T.to_string())


# ---------------------------------------------------------------- procedencia de union + D
def procedencia():
    """Cada test tiene su propio CSV de union + D (hash distinto) y las cifras de
    p3_fijo_evaluacion.csv se reproducen leyendo ese CSV."""
    SALIDA.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(pe.SALIDA / "p3_fijo_evaluacion.csv")
    B = Boot(pe.EVAL)
    filas = []
    for t in ("test5", "test6"):
        g = gt_de(t, pe.EVAL)
        for s in (0, 1):
            f = pe.EVD / f"union_{t}_s{s}.csv.gz"
            u = pd.read_csv(f)
            p = u.assign(z_nm=u.z_D_iv)
            p = p[p.video_id.isin(pe.EVAL)][["video_id", "frame", "x_px", "y_px", "z_nm", "conf"]].reset_index(drop=True)
            ge, pe_, tp, a, _ = tabla_errores(p, g)
            m = metricas_base(B, ge, pe_, tp, a)
            r = ref[(ref.bloque == "global") & (ref.test == t) & (ref.semilla == s) & (ref.sistema == "A45+union+D")].set_index("metrica").valor
            fila_ = dict(test=t, semilla=s, archivo=str(f.relative_to(pe.RAIZ)), sha256=hashlib.sha256(f.read_bytes()).hexdigest()[:16],
                         filas=len(u), filas_1000_1999=len(p))
            for met in ("tp", "fp", "rmse_z_tp", "gruesos_300"):
                fila_[f"{met}_recalculado"] = float(m[met][0])
                fila_[f"{met}_tabla"] = float(r[met])
            # el z de union + D difiere del de A45 (no es una copia de A45)
            a45 = pd.read_csv(pe.eval_a45(t, s) / "predicciones.csv")
            a45 = a45[a45.video_id.isin(pe.EVAL)]
            fila_["frac_z_distinto_de_A45"] = float(np.mean(np.abs(np.sort(p.z_nm.to_numpy()) - np.sort(a45.z_nm.to_numpy())) > 1e-6)) \
                if len(a45) == len(p) else np.nan
            filas.append(fila_)
    tab = pd.DataFrame(filas)
    tab.to_csv(SALIDA / "procedencia_union_D.csv", index=False)
    print(tab.T.to_string())


def _imprimir(tab, cols):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    tab = tab.copy()
    tab["v"] = [f"{v:.4f} [{a:.4f}, {b:.4f}]" if abs(v) < 2 else f"{v:.2f} [{a:.2f}, {b:.2f}]"
                for v, a, b in zip(tab.valor, tab.ic_lo, tab.ic_hi)]
    print(tab.pivot_table(index=["metrica", "sistema"], columns=cols, values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    {"sin_reflejo": sin_reflejo, "mismos": mismos, "procedencia": procedencia}[sys.argv[1]]()
