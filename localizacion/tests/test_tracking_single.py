"""Tests del modo single (tracking_single.py) y de su integracion en infer_tracking_p3.py (sin
redes): Viterbi y forward-backward exactos frente a la enumeracion de todos los caminos, una
particula entre espurias, hueco en un cuadro ambiguo, cuadro sin la deteccion real, no seguir
al reflejo (rasgos del espejo con la geometria de geometria_espejo.py), inicializacion por ROI,
sin detecciones, independencia del orden de las filas, como mucho una posicion por cuadro y un
unico track_id, y que --modo-tracking multi sigue igual."""
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import infer_tracking_p3 as itp
import tracking_single as ts
from tracking_3d import ParametrosTracking, rastrear_tabla

RAIZ = Path(__file__).resolve().parents[2]
PX = 98.48
A = (96 * PX) ** 2


def _escena(T=80, n_esp=5, paso=80.0, sigma=(20.0, 20.0, 60.0), p_det=0.9, seed=0, x0=(4000.0, 4000.0, 0.0)):
    """Un emisor browniano + n_esp espurias uniformes por cuadro (Poisson). frames, pos, es_real, x real (T, 3)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x0) + np.cumsum(rng.normal(0, paso, (T, 3)), 0)
    fr, pos, es = [], [], []
    for t in range(T):
        if rng.uniform() < p_det:
            fr.append(t)
            pos.append(x[t] + rng.normal(0, sigma))
            es.append(True)
        for _ in range(rng.poisson(n_esp)):
            fr.append(t)
            pos.append([rng.uniform(0, 96 * PX), rng.uniform(0, 96 * PX), rng.uniform(-2500, 2500)])
            es.append(False)
    return np.array(fr), np.array(pos), np.array(es), x


def _puntaje(c, fr, pos, e, T, p, eps_z, p_det, f0):
    """Puntaje de un camino c (indices por cuadro creciente) con las formulas del docstring."""
    l1m = np.log1p(-p_det)
    if not len(c):
        return T * l1m
    s = fr[c[0]] * l1m + f0[c[0]] + e[c[0]]
    Z = p.z_rango_nm[1] - p.z_rango_nm[0]
    for i, j in zip(c[:-1], c[1:]):
        g = fr[j] - fr[i]
        if g > p.max_gap + 1:
            return -np.inf
        v = 2 * np.asarray(p.sigma_loc_nm) ** 2 + g * p.paso_nm ** 2
        d = pos[j] - pos[i]
        chi = d[0] ** 2 / v[0] + d[1] ** 2 / v[1]
        if chi >= p.r_chi_xy ** 2:
            return -np.inf
        lz = -0.5 * np.log(2 * np.pi * v[2]) - 0.5 * d[2] ** 2 / v[2]
        s += (g - 1) * l1m - np.log(2 * np.pi) - 0.5 * np.log(v[0] * v[1]) - 0.5 * chi \
            + np.log((1 - eps_z) * np.exp(lz) + eps_z / Z) + e[j]
    return s + (T - 1 - fr[c[-1]]) * l1m


def test_viterbi_y_posterior_exactos():
    """_cadena = enumeracion de todos los caminos (como mucho una deteccion por cuadro)."""
    rng = np.random.default_rng(3)
    T = 5
    fr = np.repeat(np.arange(T), [2, 1, 3, 0, 2])
    pos = np.c_[rng.normal(0, 150, (len(fr), 2)), rng.normal(0, 300, len(fr))]
    e = rng.normal(2.0, 2.0, len(fr))
    f0 = rng.normal(-3.0, 1.0, len(fr))
    p = ts.ParametrosSingle(sigma_loc_nm=(30, 30, 80), paso_nm=100.0, max_gap=1, r_chi_xy=3.0)
    eps_z, p_det = 0.1, 0.7
    r = ts._cadena(fr, pos, e, T, p, eps_z, p_det, f0)
    por_cuadro = [[None] + list(np.flatnonzero(fr == t)) for t in range(T)]
    caminos, punt = [], []
    for elec in itertools.product(*por_cuadro):
        c = [j for j in elec if j is not None]
        caminos.append(c)
        punt.append(_puntaje(c, fr, pos, e, T, p, eps_z, p_det, f0))
    punt = np.array(punt)
    logZ = np.logaddexp.reduce(punt)
    assert np.isclose(r["logZ"], logZ) and np.isclose(r["puntaje"], punt.max())
    assert list(r["camino"]) == caminos[int(np.argmax(punt))]
    post = np.array([np.exp(np.logaddexp.reduce(punt[[j in c for c in caminos]]) - logZ) for j in range(len(fr))])
    assert np.allclose(r["posterior"], post)
    assert np.isinf(punt).any()                                   # la compuerta y max_gap prohiben caminos


def test_una_particula_entre_espurias():
    fr, pos, es, _ = _escena(T=100, n_esp=6, seed=1)
    conf = np.where(es, 1.0, 0.7) * np.random.default_rng(1).uniform(0.6, 1.2, len(es))
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=80.0)
    r = ts.rastrear_single(fr, pos, 100, A, p, conf=conf)
    s = r["seleccion"]
    assert es[s].mean() == 1.0 and (s & es).sum() >= 0.95 * es.sum()
    assert np.bincount(fr[s], minlength=100).max() <= 1              # como mucho una por cuadro
    assert r["diag"]["margen"] > 20                                 # sin ambiguedad de inicializacion


def test_hueco_en_cuadro_ambiguo():
    """En un cuadro sin la deteccion real hay dos espurias simetricas respecto de la prediccion:
    las dos son posibles, ninguna domina -> hueco ambiguo (no un emisor falso)."""
    T, paso = 30, 60.0
    x = np.c_[np.full(T, 4000.0), np.full(T, 4000.0), np.zeros(T)]
    fr = list(range(T))
    pos = [list(v) for v in x]
    fr.remove(15)
    pos.pop(15)
    fr += [15, 15]
    pos += [[4000.0 + 150, 4000.0, 0.0], [4000.0 - 150, 4000.0, 0.0]]
    rng = np.random.default_rng(0)
    for t in range(T):                                               # espurias lejanas e incoherentes (C con datos)
        fr.append(t)
        pos.append([rng.uniform(0, 3000), rng.uniform(6000, 9000), rng.uniform(-2500, 2500)])
    fr, pos = np.array(fr), np.array(pos)
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=paso, radio_ambiguedad_nm=100.0, umbral_posterior=0.7)
    r = ts.rastrear_single(fr, pos, T, A, p)
    assert r["estado"][15] == "ambiguo"
    assert 0.3 < r["posterior_loc"][15] < 0.7
    otros = [t for t in range(T) if t != 15]
    assert (r["estado"][otros] == "aceptado").all()
    assert not r["seleccion"][fr == 15].any()


def test_cuadro_sin_deteccion_real_y_sin_detecciones():
    """Sin la deteccion real (solo una espuria fuera de compuerta): sin_asignar; sin nada:
    sin_detecciones; el camino sigue despues (identidad unica)."""
    T = 40
    fr, pos, es, x = _escena(T=T, n_esp=0, p_det=1.0, seed=2)
    quitar = (fr == 10) | (fr == 20)
    fr, pos, es = fr[~quitar], pos[~quitar], es[~quitar]
    fr = np.r_[fr, 10]
    pos = np.r_[pos, [x[10] + [3000.0, 0, 0]]]
    es = np.r_[es, False]
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=80.0)
    r = ts.rastrear_single(fr, pos, T, A, p)
    assert r["estado"][10] == "sin_asignar" and r["estado"][20] == "sin_detecciones"
    assert es[r["seleccion"]].all() and r["seleccion"].sum() == T - 2


def _real_y_reflejo(T=60, seed=4, beta=45.0, phi=0.0):
    """Emisor browniano lejos del espejo + su reflejo exacto (geometria_espejo.py, la del simulador),
    ambos detectados como 'reales' con la misma conf; manchas clasicas en los dos (el reflejo con
    ratio 0.7) y espurias. Devuelve det (DataFrame), manchas, es_real, es_reflejo."""
    sys.path.insert(0, str(RAIZ))
    from geometria_espejo import GeometriaEspejo
    p0 = np.array([48.0 * PX, 48.0 * PX, 0.0])                  # linea por el centro; el real 30 px del lado de la muestra
    g = GeometriaEspejo(beta, phi, p0, -3000.0, 3000.0)
    rng = np.random.default_rng(seed)
    x = p0 + 30 * PX * g.m + [0.0, 0.0, 500.0] + np.cumsum(rng.normal(0, 60, (T, 3)), 0)
    assert (g.distancia_nm(x) > 0).all()
    xr = np.array([g.reflejar_nm(v) for v in x])
    filas, manchas = [], []
    for t in range(T):
        for v, clase, fot in ((x[t], "real", 5000.0), (xr[t], "reflejo", 3500.0)):
            filas.append(dict(frame=t, x_px=v[0] / PX + rng.normal(0, 0.15), y_px=v[1] / PX + rng.normal(0, 0.15),
                              z_nm=v[2] + rng.normal(0, 60), conf=1.0, clase=clase))
            manchas.append(dict(frame=t, x_px=v[0] / PX, y_px=v[1] / PX, fotones=fot, snr=30.0))
        for _ in range(3):
            filas.append(dict(frame=t, x_px=rng.uniform(0, 96), y_px=rng.uniform(0, 96), z_nm=rng.uniform(-2500, 2500),
                              conf=1.0, clase="espuria"))
    det = pd.DataFrame(filas)
    return det, pd.DataFrame(manchas)


def test_rasgos_espejo_geometria():
    """El real tiene su reflejo del lado del espejo (a) y no parece reflejo (b); el reflejo al reves.
    No depende de p0 ni de beta (solo de phi)."""
    for beta, phi in ((45.0, 0.0), (40.0, 30.0), (50.0, -170.0)):
        det, man = _real_y_reflejo(T=10, beta=beta, phi=phi)
        a, b, _ = ts.rasgos_espejo(det.frame, det.x_px, det.y_px, man, phi, PX)
        re, rf = (det.clase == "real").to_numpy(), (det.clase == "reflejo").to_numpy()
        assert a[re].all() and not b[re].any()
        assert not a[rf].any() and b[rf].all()


def test_no_sigue_al_reflejo():
    """Real y reflejo igual de confiables y con el mismo movimiento lateral (el reflejo es una copia
    especular): la cinematica sola no distingue; con el espejo se sigue al real."""
    det, man = _real_y_reflejo(T=60)
    pos = np.c_[det.x_px * PX, det.y_px * PX, det.z_nm]
    a, b, _ = ts.rasgos_espejo(det.frame, det.x_px, det.y_px, man, 0.0, PX)
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=60.0, usar_z=False)
    r = ts.rastrear_single(det.frame.to_numpy(), pos, 60, A, p, conf=det.conf.to_numpy(), rasgos=(a, b))
    s = r["seleccion"]
    assert s.sum() >= 55 and (det.clase[s] == "real").all()
    # sin espejo: cualquiera de los dos (simetrico), pero nunca mezcla espurias
    p0 = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=60.0, usar_z=False, usar_espejo=False)
    r0 = ts.rastrear_single(det.frame.to_numpy(), pos, 60, A, p0, conf=det.conf.to_numpy(), rasgos=(a, b))
    assert det.clase[r0["seleccion"]].nunique() == 1 and (det.clase[r0["seleccion"]] != "espuria").all()


def test_roi_elige_la_particula():
    """Dos emisores igual de buenos: la ROI del cuadro 0 decide cual seguir; sin ROI el margen es chico."""
    fa, pa, _, _ = _escena(T=50, n_esp=0, p_det=1.0, seed=5, x0=(2000.0, 2000.0, 0.0))
    fb, pb, _, _ = _escena(T=50, n_esp=0, p_det=1.0, seed=6, x0=(7000.0, 7000.0, 0.0))
    fr, pos = np.r_[fa, fb], np.r_[pa, pb]
    cual = np.r_[np.zeros(len(fa)), np.ones(len(fb))]
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=80.0)
    for k, x0 in ((0, (2000.0, 2000.0)), (1, (7000.0, 7000.0))):
        r = ts.rastrear_single(fr, pos, 50, A, p, roi=(x0[0] + 200, x0[1] - 200, 500.0, 0))
        assert (cual[r["seleccion"]] == k).all() and r["seleccion"].sum() >= 48
    r = ts.rastrear_single(fr, pos, 50, A, p)
    assert abs(r["diag"]["margen"]) < 0.3 * abs(r["diag"]["puntaje"])


def test_sin_detecciones_y_orden():
    p = ts.ParametrosSingle()
    r = ts.rastrear_single(np.zeros(0, int), np.zeros((0, 3)), 7, A, p)
    assert (r["estado"] == "sin_detecciones").all() and len(r["seleccion"]) == 0
    fr, pos, es, _ = _escena(T=40, n_esp=4, seed=7)
    q = np.random.default_rng(0).permutation(len(fr))
    p = ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=80.0)
    r1 = ts.rastrear_single(fr, pos, 40, A, p)
    r2 = ts.rastrear_single(fr[q], pos[q], 40, A, p)
    assert (r1["seleccion"][q] == r2["seleccion"]).all() and np.allclose(r1["posterior"][q], r2["posterior"])
    assert (r1["estado"] == r2["estado"]).all()


def test_tabla_y_cli_single_y_multi():
    """infer_tracking_p3 --detecciones-de: single da <= 1 posicion por cuadro y un track_id por secuencia;
    multi sigue igual que rastrear_tabla."""
    filas = []
    for k, sec in enumerate(("s0", "s1")):
        fr, pos, es, _ = _escena(T=30, n_esp=3, seed=10 + k)
        filas.append(pd.DataFrame(dict(secuencia=sec, frame=fr, x_px=pos[:, 0] / PX, y_px=pos[:, 1] / PX, z_nm=pos[:, 2],
                                       conf=np.where(es, 1.0, 0.6))))
    det = pd.concat(filas, ignore_index=True)
    det.insert(0, "det_id", np.arange(len(det)))
    meta = dict(pixel_nm=PX, secuencias=[dict(secuencia=s, n_cuadros=30, H=96, W=96, dt_s=0.1, espejo_angulo_eje_deg=45.0,
                                             espejo_orientacion_deg=0.0, espejo_punto_x_px=5.0, espejo_punto_y_px=48.0)
                                        for s in ("s0", "s1")])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "prev").mkdir()
        det.to_csv(d / "prev" / "detecciones_a45.csv", index=False)
        (d / "prev" / "tracking.yaml").write_text(yaml.safe_dump(meta))
        itp.main(["--detecciones-de", str(d / "prev"), "--modelos", "a45", "--paso-nm", "80", "--sigma-loc-nm", "20", "20", "60",
                  "--modo-tracking", "single", "--salida", str(d / "single")])
        c = pd.read_csv(d / "single" / "cuadros_single_a45.csv")
        tr = pd.read_csv(d / "single" / "tracks_a45.csv")
        assert len(c) == 60 and set(c.estado) <= set(ts.ESTADOS)
        assert tr.groupby(["secuencia", "frame"]).size().max() == 1 and tr.groupby("secuencia").track_id.nunique().max() == 1
        assert (c[c.estado == "aceptado"].det_id.sort_values().to_numpy() == tr.det_id.sort_values().to_numpy()).all()
        y = yaml.safe_load((d / "single" / "tracking.yaml").read_text())
        assert y["modo_tracking"] == "single" and y["tracking"]["max_gap"] == 30
        assert not y["single"]["espejo"]                              # sin manchas.csv: sin espejo (con aviso)
        itp.main(["--detecciones-de", str(d / "prev"), "--modelos", "a45", "--paso-nm", "80", "--sigma-loc-nm", "20", "20", "60",
                  "--salida", str(d / "multi")])
        m = pd.read_csv(d / "multi" / "detecciones_a45.csv")
        ref = rastrear_tabla(det, ParametrosTracking(sigma_loc_nm=(20, 20, 60), paso_nm=80.0), PX)
        assert (m.track_id.to_numpy() == ref.to_numpy()).all()
        assert "modo_tracking" not in yaml.safe_load((d / "multi" / "tracking.yaml").read_text())
        assert not (d / "multi" / "cuadros_single_a45.csv").exists()
