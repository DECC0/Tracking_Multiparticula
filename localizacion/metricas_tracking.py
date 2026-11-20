"""
Evaluacion del tracking con GT temporal (solo evaluacion: nada de aqui entra
en tracking_3d.rastrear).

Por secuencia (evaluar_secuencia):
  1. Emparejamiento por cuadro de las detecciones con TODO el GT (hungaro,
     cilindro r_xy / r_z = 150 / 300 nm, metricas.emparejar). Como en
     evaluate.py: GT evaluable = en_fov & en_rango_z; una deteccion emparejada
     con un emisor no evaluable se ignora (no es TP ni FP), y el GT no
     evaluable no cuenta como FN.
  2. Localizacion: TP / FP / FN y errores dx, dy, dz de los TP.
  3. Tracking (tracking/metricas.py), en el espacio (x, y, z r_xy / r_z) nm con
     eps = r_xy, como resultados_tracking_base.md: alpha, beta, JSC, JSC de
     pistas (ISBI), cambios de identidad (idsw), fragmentacion (frag) y numero
     de ids por pista real. Mas:
       seguida   pista GT con >= largo_min_gt cuadros evaluables, idsw = 0 y una
                 sola pista estimada que la cubre en >= cobertura_min de sus
                 cuadros evaluables
       cobertura fraccion de los cuadros evaluables de la pista GT emparejados
                 con su pista estimada mayoritaria (continuidad)
       errores de los puntos "bien asociados": TP cuya pista estimada es la
                 mayoritaria de su particula (RMSE 3D y axial a lo largo de las pistas)
  4. Encuentros: un cuadro de la particula k esta "en encuentro" si otra
     particula evaluable esta a menos de d_encuentro_nm lateral (400 nm ~ 4 px:
     en 2D serian casi indistinguibles); se separan los encuentros con
     |dz| < dz_encuentro_nm (cercanos tambien en z) de los separados en z.
     Cada idsw se atribuye al cuadro donde aparece el id nuevo y se cuenta como
     de encuentro si la particula estuvo en encuentro entre su ultimo cuadro
     emparejado anterior y ese cuadro (+-1).

Todas las cantidades son sumas por secuencia, para agregarlas entre
secuencias (agregar) y hacer bootstrap por secuencia.

oraculo_identidad: control que asigna a cada deteccion la identidad GT de su
emparejamiento (cota superior del tracking con esas mismas detecciones: separa
los errores de localizacion de los de asociacion).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from metricas import emparejar  # noqa: E402
from tracking_3d import _modulo_tracking, coordenadas_nm  # noqa: E402

mt = _modulo_tracking("metricas")

R_XY, R_Z = 150.0, 300.0
D_ENCUENTRO_NM = 400.0
DZ_ENCUENTRO_NM = 500.0


def evaluable(gt):
    m = gt.en_fov.to_numpy(bool) if "en_fov" in gt else np.ones(len(gt), bool)
    if "en_rango_z" in gt:
        m = m & gt.en_rango_z.to_numpy(bool)
    return m


def emparejar_detecciones(gt, det, pixel_nm, r_xy=R_XY, r_z=R_Z):
    """det de una secuencia + pid_gt (particle_id emparejado, -1 si ninguno), tp, ignorada y
    dx_nm, dy_nm, dz_nm (deteccion - GT, NaN si no es TP)."""
    det = det.copy()
    n = len(det)
    pid = -np.ones(n, int)
    ev = np.zeros(n, bool)
    err = np.full((n, 3), np.nan)
    gev = evaluable(gt)
    gpos = coordenadas_nm(gt, pixel_nm)
    dpos = coordenadas_nm(det, pixel_nm)
    gfr, dfr = gt.frame.to_numpy(), det.frame.to_numpy()
    for t in np.unique(dfr):
        i_d = np.flatnonzero(dfr == t)
        i_g = np.flatnonzero(gfr == t)
        ip, ig = emparejar(dpos[i_d], gpos[i_g], r_xy, r_z)
        pid[i_d[ip]] = gt.particle_id.to_numpy()[i_g[ig]]
        ev[i_d[ip]] = gev[i_g[ig]]
        err[i_d[ip]] = dpos[i_d[ip]] - gpos[i_g[ig]]
    det["pid_gt"] = pid
    det["tp"] = (pid >= 0) & ev
    det["ignorada"] = (pid >= 0) & ~ev
    err[~det.tp.to_numpy()] = np.nan
    det["dx_nm"], det["dy_nm"], det["dz_nm"] = err.T
    return det


def oraculo_identidad(det_emp):
    """track_id = identidad GT de cada TP; las FP quedan como pistas de un punto (ids negativos
    distintos, luego renumerados); las ignoradas, -1."""
    t = np.where(det_emp.tp, det_emp.pid_gt, -1).astype(int)
    fp = ~det_emp.tp.to_numpy() & ~det_emp.ignorada.to_numpy()
    base = int(det_emp.pid_gt.max()) + 1 if len(det_emp) else 0
    t[fp] = base + np.arange(fp.sum())
    return t


def _espacio(df, pixel_nm, r_xy=R_XY, r_z=R_Z):
    p = coordenadas_nm(df, pixel_nm)
    p[:, 2] *= r_xy / r_z
    return p


def _encuentros(gt_ev, pixel_nm, T, pids, d_enc, dz_enc):
    """(n_x, T) bool: en encuentro cercano en z y separado en z."""
    cerca = np.zeros((len(pids), T), bool)
    sep = np.zeros((len(pids), T), bool)
    k = np.searchsorted(pids, gt_ev.particle_id.to_numpy())
    p = coordenadas_nm(gt_ev, pixel_nm)
    fr = gt_ev.frame.to_numpy()
    for t in np.unique(fr):
        i = np.flatnonzero(fr == t)
        if len(i) < 2:
            continue
        q = p[i]
        dl = np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1])
        dz = np.abs(q[:, None, 2] - q[None, :, 2])
        np.fill_diagonal(dl, np.inf)
        en = dl < d_enc
        cerca[k[i], t] = (en & (dz < dz_enc)).any(1)
        sep[k[i], t] = (en & (dz >= dz_enc)).any(1)
    return cerca, sep


def evaluar_secuencia(gt, det, pixel_nm, T, largo_min_gt=10, cobertura_min=0.8,
                      d_encuentro_nm=D_ENCUENTRO_NM, dz_encuentro_nm=DZ_ENCUENTRO_NM):
    """Sumas de una secuencia. gt: GT de la secuencia (todas las filas, con en_fov / en_rango_z);
    det: detecciones de la secuencia con track_id (-1 = sin pista). Devuelve (sumas dict, det emparejado)."""
    de = emparejar_detecciones(gt, det, pixel_nm)
    gev = gt[evaluable(gt)]
    tp, fp = int(de.tp.sum()), int((~de.tp & ~de.ignorada).sum())
    fn = len(gev) - tp
    e = de.loc[de.tp, ["dx_nm", "dy_nm", "dz_nm"]].to_numpy()
    s = dict(tp=tp, fp=fp, fn=fn, n_err=len(e), se_x=float((e[:, 0] ** 2).sum()), se_y=float((e[:, 1] ** 2).sum()),
             se_z=float((e[:, 2] ** 2).sum()), n_det=len(de))
    # pistas: GT evaluable y detecciones enlazadas no ignoradas
    pids = np.unique(gev.particle_id.to_numpy())
    X, _ = mt.a_arreglo(gev.particle_id.to_numpy(), gev.frame.to_numpy(), _espacio(gev, pixel_nm), T) \
        if len(gev) else (np.zeros((0, T, 3)), pids)
    usa = (de.track_id.to_numpy() >= 0) & ~de.ignorada.to_numpy()
    du = de[usa]
    if len(du):
        Y, tids = mt.a_arreglo(du.track_id.to_numpy(), du.frame.to_numpy(), _espacio(du, pixel_nm), T)
    else:
        Y, tids = np.zeros((0, T, 3)), np.zeros(0, int)
    s.update(mt.isbi(X, Y, R_XY))
    idsw, frag, n_ids, m = mt.identidades(X, Y, R_XY, emparejamiento=True)
    defin = np.isfinite(X[..., 0])
    largo = defin.sum(1)
    larga = largo >= largo_min_gt
    seguida = np.zeros(len(X), bool)
    cubiertos = np.zeros(len(X), int)
    mayor = -np.ones(len(X), int)
    for k in range(len(X)):
        e_k = m[k][defin[k]]
        e_k = e_k[e_k >= 0]
        if len(e_k):
            v, c = np.unique(e_k, return_counts=True)
            mayor[k], cubiertos[k] = v[c.argmax()], c.max()
        seguida[k] = larga[k] and idsw[k] == 0 and cubiertos[k] >= cobertura_min * largo[k]
    s.update(idsw=int(idsw.sum()), frag=int(frag.sum()), n_ids=int(n_ids.sum()), n_pistas_largas=int(larga.sum()),
             seguidas=int(seguida.sum()), cuadros_gt=int(largo.sum()), cuadros_cubiertos=int(cubiertos.sum()),
             idsw_largas=int(idsw[larga].sum()), frag_largas=int(frag[larga].sum()))
    # errores a lo largo de las pistas bien asociadas: TP cuya pista es la mayoritaria de su particula
    tid_mayor = {int(pids[k]): int(tids[mayor[k]]) for k in range(len(X)) if mayor[k] >= 0}
    bien = de.tp.to_numpy() & (de.track_id.to_numpy() >= 0) & \
        (de.track_id.to_numpy() == de.pid_gt.map(tid_mayor).fillna(-2).to_numpy().astype(int))
    eb = de.loc[bien, ["dx_nm", "dy_nm", "dz_nm"]].to_numpy()
    s.update(n_err_pista=len(eb), se_pista_xyz=float((eb ** 2).sum()), se_pista_z=float((eb[:, 2] ** 2).sum()))
    # encuentros y cambios de identidad
    cerca, sep = _encuentros(gev, pixel_nm, T, pids, d_encuentro_nm, dz_encuentro_nm)
    sw_c = sw_s = sw_o = 0
    for k in range(len(X)):
        t_emp = np.flatnonzero(m[k] >= 0)
        for a, b in zip(t_emp[:-1], t_emp[1:]):
            if m[k, a] == m[k, b]:
                continue
            ventana = slice(max(a - 1, 0), min(b + 2, T))
            if cerca[k, ventana].any():
                sw_c += 1
            elif sep[k, ventana].any():
                sw_s += 1
            else:
                sw_o += 1
    s.update(cuadros_enc_cerca=int((cerca & defin).sum()), cuadros_enc_sep=int((sep & defin).sum()),
             idsw_enc_cerca=sw_c, idsw_enc_sep=sw_s, idsw_sin_enc=sw_o)
    return s, de


def agregar(t):
    """Metricas de una tabla de sumas (filas = secuencias) o de un dict de sumas."""
    s = t.sum(numeric_only=True) if isinstance(t, pd.DataFrame) else pd.Series(t)
    div = lambda a, b: float(a) / float(b) if b else np.nan  # noqa: E731
    out = dict(recall=div(s.tp, s.tp + s.fn), precision=div(s.tp, s.tp + s.fp), jaccard=div(s.tp, s.tp + s.fp + s.fn),
               rmse_x_nm=np.sqrt(div(s.se_x, s.n_err)), rmse_y_nm=np.sqrt(div(s.se_y, s.n_err)),
               rmse_z_nm=np.sqrt(div(s.se_z, s.n_err)),
               rmse_3d_nm=np.sqrt(div(s.se_x + s.se_y + s.se_z, s.n_err)),
               rmse_3d_pista_nm=np.sqrt(div(s.se_pista_xyz, s.n_err_pista)), rmse_z_pista_nm=np.sqrt(div(s.se_pista_z, s.n_err_pista)))
    out.update(mt.de_sumas(s))
    out.update(idsw_por_pista=div(s.idsw, s.n_pistas_gt), frag_por_pista=div(s.frag, s.n_pistas_gt),
               ids_por_pista=div(s.n_ids, s.n_pistas_gt), seguidas=div(s.seguidas, s.n_pistas_largas),
               cobertura=div(s.cuadros_cubiertos, s.cuadros_gt), idsw_por_pista_larga=div(s.idsw_largas, s.n_pistas_largas),
               frag_por_pista_larga=div(s.frag_largas, s.n_pistas_largas),
               idsw_enc_cerca_100=100 * div(s.idsw_enc_cerca, s.cuadros_enc_cerca),
               idsw_enc_sep_100=100 * div(s.idsw_enc_sep, s.cuadros_enc_sep),
               idsw_sin_enc_100=100 * div(s.idsw_sin_enc, s.cuadros_gt - s.cuadros_enc_cerca - s.cuadros_enc_sep),
               pistas_est_por_gt=div(s.n_pistas_est, s.n_pistas_gt))
    return out
