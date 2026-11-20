"""Tests del tracking 3D (tracking_3d.py), de la lectura de secuencias y la
geometria de infer_tracking_p3.py (sin redes) y de metricas_tracking.py:
una particula con movimiento conocido, varias separadas, cruces (en el plano
y separados en z), detecciones ausentes y max_gap, entradas y salidas,
secuencias sin detecciones, unidades, secuencias independientes,
reproducibilidad, equivalencia con el enlace LAP de tracking/enlace.py y
metricas con identidades conocidas."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from comun import espera_error
import infer_tracking_p3 as itp
import metricas_tracking as mtr
from tracking_3d import _Pista, ParametrosTracking, rastrear, rastrear_tabla, tabla_tracks, resumen_tracks, enlace, paso_desde_D

PX = 98.48
P = ParametrosTracking(sigma_loc_nm=(30.0, 30.0, 60.0), paso_nm=100.0, max_gap=2)


def _caminatas(n, T, paso=60.0, sep=3000.0, seed=0):
    """n caminatas brownianas 3D separadas sep nm en x: frames, pos (nm), pid."""
    rng = np.random.default_rng(seed)
    p0 = np.c_[np.arange(n) * sep, np.zeros(n), np.zeros(n)]
    pos = p0[:, None, :] + np.cumsum(rng.normal(0, paso, (n, T, 3)), 1)
    pid = np.repeat(np.arange(n), T)
    fr = np.tile(np.arange(T), n)
    return fr, pos.reshape(-1, 3), pid


def _pureza(pista, pid):
    """Cada pista contiene una sola particula y cada particula una sola pista."""
    pares = set(zip(pista.tolist(), pid.tolist()))
    return len(pares) == len(set(pista.tolist())) == len(set(pid.tolist()))


def _sin_duplicados(pista, frames):
    ok = pista >= 0
    return len(set(zip(pista[ok].tolist(), frames[ok].tolist()))) == ok.sum()


def test_una_particula_movimiento_conocido():
    T = 30
    t = np.arange(T)
    v = np.array([40.0, -25.0, 30.0])                             # nm por cuadro
    pos = np.array([1000.0, 2000.0, -300.0]) + t[:, None] * v
    pista = rastrear(t, pos, P)
    assert (pista == 0).all()
    # la prediccion de velocidad constante extrapola la recta exacta
    pv = ParametrosTracking(sigma_loc_nm=(5.0, 5.0, 5.0), paso_nm=40.0, movimiento="velocidad_constante")
    k = _Pista(0, [0, 1, 2], [pos[0], pos[1], pos[2]])
    assert np.allclose(k.prediccion(5, pv), pos[5]) and np.allclose(k.prediccion(5, P), pos[2])
    assert (rastrear(t, pos, pv) == 0).all()
    # sin prediccion y con compuerta estrecha (paso 5 nm) se corta en cada cuadro (pasos de 57 nm)
    pb = ParametrosTracking(sigma_loc_nm=(5.0, 5.0, 5.0), paso_nm=5.0, movimiento="browniano")
    assert len(np.unique(rastrear(t, pos, pb))) == T
    # tabla: unidades y tiempo
    det = pd.DataFrame(dict(secuencia="s", frame=t, x_px=pos[:, 0] / PX, y_px=pos[:, 1] / PX, z_nm=pos[:, 2], conf=1.0))
    det["track_id"] = rastrear_tabla(det, P, PX).to_numpy()
    tr = tabla_tracks(det, PX, 0.1, "p3_fijo")
    assert list(tr.columns[:8]) == ["track_id", "frame", "time_s", "x_um", "y_um", "z_um", "conf", "modelo"]
    assert np.allclose(tr[["x_um", "y_um", "z_um"]].to_numpy(), pos / 1000.0)
    assert np.allclose(tr.time_s, t * 0.1) and (tr.modelo == "p3_fijo").all()
    r = resumen_tracks(tr)
    assert len(r) == 1 and r.n_puntos[0] == T and r.huecos[0] == 0


def test_varias_particulas_separadas():
    fr, pos, pid = _caminatas(5, 40)
    pista = rastrear(fr, pos, P)
    assert _pureza(pista, pid) and len(np.unique(pista)) == 5
    assert _sin_duplicados(pista, fr)


def test_cruce_en_el_plano_y_separado_en_z():
    T = 21
    t = np.arange(T)
    a = np.c_[-1000 + 100.0 * t, -1000 + 100.0 * t, np.zeros(T)]    # cruce en X entre t = 10 y 11, mismo z
    b = np.c_[1050 - 100.0 * t, -1000 + 100.0 * t, np.zeros(T)]
    fr = np.r_[t, t]
    pid = np.r_[np.zeros(T, int), np.ones(T, int)]
    pos = np.r_[a, b]
    p = dict(sigma_loc_nm=(20.0, 20.0, 40.0), paso_nm=150.0)
    # browniano (prediccion = ultima posicion): intercambia las identidades en el cruce, pero nunca
    # pone dos detecciones en la misma pista y cuadro
    k = rastrear(fr, pos, ParametrosTracking(**p))
    assert not _pureza(k, pid) and _sin_duplicados(k, fr)
    # velocidad constante: atraviesa el cruce sin cambiar de identidad
    assert _pureza(rastrear(fr, pos, ParametrosTracking(**p, movimiento="velocidad_constante")), pid)
    # separadas 800 nm en z: z pesa por su sigma y el browniano ya no las confunde ...
    pos_z = np.r_[a, b + [0, 0, 800.0]]
    assert _pureza(rastrear(fr, pos_z, ParametrosTracking(sigma_loc_nm=(20.0, 20.0, 60.0), paso_nm=150.0)), pid)
    # ... salvo que se ignore z (sigma_z enorme)
    k2 = rastrear(fr, pos_z, ParametrosTracking(sigma_loc_nm=(20.0, 20.0, 1e6), paso_nm=150.0))
    assert not _pureza(k2, pid) and _sin_duplicados(k2, fr)


def test_compuerta_incompatible_no_se_fuerza():
    """Dos detecciones del cuadro siguiente fuera de compuerta: no se enlazan, nacen pistas nuevas."""
    fr = np.array([0, 0, 1, 1])
    pos = np.array([[0, 0, 0], [5000, 0, 0], [2500, 0, 0], [2500, 3000, 0]], float)
    k = rastrear(fr, pos, P)
    assert len(np.unique(k)) == 4
    # compuerta dura: dentro del chi2 pero mas rapido que max_desp_xy_nm
    fr = np.arange(5)
    pos = np.c_[np.arange(5) * 150.0, np.zeros(5), np.zeros(5)]
    assert (rastrear(fr, pos, ParametrosTracking(paso_nm=300.0)) == 0).all()
    assert len(np.unique(rastrear(fr, pos, ParametrosTracking(paso_nm=300.0, max_desp_xy_nm=100.0)))) == 5
    pos_z = np.c_[np.zeros(5), np.zeros(5), np.arange(5) * 150.0]
    assert (rastrear(fr, pos_z, ParametrosTracking(paso_nm=300.0)) == 0).all()
    assert len(np.unique(rastrear(fr, pos_z, ParametrosTracking(paso_nm=300.0, max_desp_z_nm=100.0)))) == 5


def test_deteccion_ausente_y_max_gap():
    fr, pos, pid = _caminatas(2, 30, paso=40.0)
    quitar = (pid == 0) & np.isin(fr, [10, 11])                  # 2 cuadros sin la particula 0
    fr, pos, pid = fr[~quitar], pos[~quitar], pid[~quitar]
    assert _pureza(rastrear(fr, pos, ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=100.0, max_gap=2)), pid)
    k = rastrear(fr, pos, ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=100.0, max_gap=1))
    assert len(np.unique(k[pid == 0])) == 2 and len(np.unique(k[pid == 1])) == 1
    # la pista perdida no le roba la deteccion a la recien vista (cascada): una pista perdida justo
    # al lado de otra activa
    fr = np.array([0, 0, 1, 2, 2])
    pos = np.array([[0, 0, 0], [150, 0, 0], [0, 0, 0], [140, 0, 0], [5000, 0, 0]], float)
    k = rastrear(fr, pos, ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=100.0, max_gap=2))
    assert k[3] == k[0] and k[2] == k[0] and k[4] not in (k[0], k[1])


def test_particulas_que_entran_y_salen():
    fr, pos, pid = _caminatas(3, 40)
    # la 1 entra en el cuadro 10 y sale en el 25; la 2 sale en 15 y vuelve en 30 (hueco > max_gap)
    fuera = ((pid == 1) & ((fr < 10) | (fr > 25))) | ((pid == 2) & (fr > 15) & (fr < 30))
    fr, pos, pid = fr[~fuera], pos[~fuera], pid[~fuera]
    k = rastrear(fr, pos, P)
    assert _sin_duplicados(k, fr)
    assert len(np.unique(k[pid == 0])) == 1
    k1 = k[pid == 1]
    assert len(np.unique(k1)) == 1 and fr[pid == 1].min() == 10 and fr[pid == 1].max() == 25
    k2 = k[pid == 2]
    assert len(np.unique(k2)) == 2                               # termina y vuelve con otro id
    assert len(np.unique(k)) == 4
    # largo_min descarta las pistas cortas (y renumera)
    kk = rastrear(fr, pos, ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=100.0, max_gap=2, largo_min=12))
    assert set(np.unique(kk)) == {-1, 0, 1, 2} and (kk[(pid == 2) & (fr >= 30)] == -1).all()


def test_secuencias_sin_detecciones():
    assert len(rastrear(np.zeros(0, int), np.zeros((0, 3)), P)) == 0
    vacio = pd.DataFrame(columns=["secuencia", "frame", "x_px", "y_px", "z_nm", "conf"])
    assert len(rastrear_tabla(vacio, P, PX)) == 0
    vacio["track_id"] = rastrear_tabla(vacio, P, PX)
    tr = tabla_tracks(vacio, PX, 0.1, "a45")
    assert len(tr) == 0 and len(resumen_tracks(tr)) == 0
    # cuadros vacios en el medio cuentan como hueco (por numero de cuadro, no por iteracion)
    fr = np.array([0, 1, 5, 6])
    pos = np.zeros((4, 3))
    assert len(np.unique(rastrear(fr, pos, P))) == 2
    assert len(np.unique(rastrear(fr, pos, ParametrosTracking(max_gap=3)))) == 1
    # conf_min: todas las de un cuadro filtradas = cuadro vacio
    conf = np.array([1, 0.1, 1, 1])
    k = rastrear(np.array([0, 1, 2, 3]), pos, ParametrosTracking(max_gap=0, conf_min=0.5), conf)
    assert k[1] == -1 and k[0] != k[2] and k[2] == k[3]


def test_unidades_y_geometria():
    # el mismo desplazamiento en pixeles con otro tamano de pixel cambia el enlace (todo en nm)
    det = pd.DataFrame(dict(secuencia="s", frame=[0, 1], x_px=[10.0, 12.0], y_px=[10.0, 10.0], z_nm=[0.0, 0.0], conf=1.0))
    p = ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=100.0)
    # compuerta: r_chi sqrt(2 30^2 + 100^2) = 499 nm
    assert rastrear_tabla(det, p, 98.48).nunique() == 1             # 2 px = 197 nm: dentro
    assert rastrear_tabla(det, p, 300.0).nunique() == 2             # 2 px = 600 nm: fuera
    # z en nm con su propio sigma: 300 nm en z con sigma_z 60 equivale a 150 nm laterales con sigma 30
    a = rastrear(np.array([0, 1]), np.array([[0, 0, 0], [0, 0, 300.0]]), ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=0.0, r_chi=3.6))
    b = rastrear(np.array([0, 1]), np.array([[0, 0, 0], [150.0, 0, 0]]), ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=0.0, r_chi=3.6))
    assert (a == b).all() and len(np.unique(a)) == 1               # chi2 = 300^2 / (2 60^2) = 12.5 < 3.6^2
    assert np.isclose(paso_desde_D(0.2, 0.1), 200.0)
    # parametros invalidos
    espera_error(ValueError, lambda: ParametrosTracking(sigma_loc_nm=(1, 1)))
    espera_error(ValueError, lambda: ParametrosTracking(movimiento="kalman"))
    espera_error(ValueError, lambda: ParametrosTracking(max_gap=-1))
    espera_error(ValueError, lambda: rastrear([0, 1], np.array([[0, 0, np.nan], [0, 0, 0]]), P))
    # geometria de una secuencia: constante, validada, por secuencia desde CSV
    s = dict(nombre="v1", imagenes=np.zeros((4, 8, 6)), geometria=None)
    g = itp.geometria_secuencia(s, beta=45, phi=10, p0=(1, 2))
    assert g.shape == (4, 4) and (g.espejo_angulo_eje_deg == 45).all()
    espera_error(ValueError, lambda: itp.geometria_secuencia(s, beta=90, phi=10, p0=(1, 2)))
    espera_error(ValueError, lambda: itp.geometria_secuencia(s, beta=45))
    espera_error(ValueError, lambda: itp.geometria_secuencia(s))
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "geo.csv"
        pd.DataFrame(dict(secuencia=["v0", "v1"], beta=[45, 45], phi=[0, 30], p0x=[1, 2], p0y=[3, 4])).to_csv(ruta, index=False)
        g = itp.geometria_secuencia(s, geometria=ruta)
        assert (g.espejo_orientacion_deg == 30).all() and (g.espejo_punto_x_px == 2).all()
        espera_error(ValueError, lambda: itp.geometria_secuencia(dict(s, nombre="v9"), geometria=ruta))


def test_secuencias_independientes_no_mezclan_identidades():
    fr, pos, _ = _caminatas(3, 20)
    d1 = pd.DataFrame(dict(secuencia="a", frame=fr, x_px=pos[:, 0] / PX, y_px=pos[:, 1] / PX, z_nm=pos[:, 2], conf=1.0))
    d2 = d1.assign(secuencia="b")                                # mismas posiciones en otra secuencia
    d3 = d1.assign(secuencia="c").iloc[:0]                       # secuencia sin detecciones
    det = pd.concat([d1, d2, d3], ignore_index=True)
    k = rastrear_tabla(det, P, PX)
    ka, kb = k[det.secuencia == "a"].to_numpy(), k[det.secuencia == "b"].to_numpy()
    assert not set(ka) & set(kb)                                 # ids unicos en la tabla
    assert (kb - kb.min() == ka - ka.min()).all()                # misma particion que por separado
    assert (rastrear_tabla(d1, P, PX).to_numpy() == ka).all()


def test_reproducible_y_sin_dependencia_del_orden():
    fr, pos, pid = _caminatas(8, 40, paso=150.0, sep=600.0, seed=3)        # denso: hay ambiguedades
    p = ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=150.0, max_gap=3)
    k1, k2 = rastrear(fr, pos, p), rastrear(fr, pos, p)
    assert (k1 == k2).all() and _sin_duplicados(k1, fr)
    perm = np.random.default_rng(1).permutation(len(fr))
    kp = np.empty_like(k1)
    kp[perm] = rastrear(fr[perm], pos[perm], p)
    # misma particion (los ids pueden numerarse distinto solo si dos nacen en el mismo cuadro)
    assert len(set(zip(k1.tolist(), kp.tolist()))) == len(np.unique(k1)) == len(np.unique(kp))


def test_equivale_a_enlace_lap():
    """max_gap = 0 y browniano = el enlace cuadro a cuadro de tracking/enlace.enlazar."""
    fr, pos, _ = _caminatas(10, 30, paso=250.0, sep=300.0, seed=5)      # denso y con pasos fuera de compuerta
    p = ParametrosTracking(sigma_loc_nm=(30, 30, 60), paso_nm=120.0, max_gap=0)
    k = rastrear(fr, pos, p)
    ref = enlace.enlazar(fr, pos, max_hueco=0, costo=p.costo())
    assert len(np.unique(k)) > 30                                        # no trivial: muchos cortes
    assert len(set(zip(k.tolist(), ref.tolist()))) == len(np.unique(k)) == len(np.unique(ref))


def test_leer_secuencias():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rng = np.random.default_rng(0)
        v = rng.integers(100, 200, (5, 8, 6)).astype(np.uint16)
        tifffile.imwrite(d / "video.tif", v, imagej=True, metadata={"axes": "TYX", "finterval": 0.25})
        s = itp.leer_secuencias([d / "video.tif"])
        assert len(s) == 1 and s[0]["imagenes"].shape == (5, 8, 6) and s[0]["dt_s"] == 0.25
        assert (s[0]["frame"] == np.arange(5)).all()
        # carpeta de cuadros de 1 pagina, orden natural
        c = d / "cuadros"
        c.mkdir()
        for j, i in enumerate((0, 1, 2, 10, 11)):                   # orden alfabetico: f0 f1 f10 f11 f2
            tifffile.imwrite(c / f"f{i}.tif", v[j])
        s = itp.leer_secuencias([c])
        assert len(s) == 1 and (s[0]["imagenes"] == v).all()
        # .npy 3D y 4D
        np.save(d / "a.npy", v)
        np.save(d / "b.npy", np.stack([v, v]))
        assert [x["nombre"] for x in itp.leer_secuencias([d / "a.npy", d / "b.npy"])] == ["a.npy", "b.npy/v000", "b.npy/v001"]
        # imagenes independientes: rechazadas
        (d / "pre").mkdir()
        np.save(d / "pre" / "imagenes.npy", v[:, None])
        espera_error(ValueError, lambda: itp.leer_secuencias([d / "pre"]))
        # mezcla de paginas
        tifffile.imwrite(c / "f99.tif", v)
        espera_error(ValueError, lambda: itp.leer_secuencias([c]))
        # carpeta con secuencias.npy y geometria por secuencia
        q = d / "temporal"
        q.mkdir()
        np.save(q / "secuencias.npy", np.stack([v, v, v]))
        pd.DataFrame(dict(video_id=[0, 1, 2], espejo_angulo_eje_deg=45.0, espejo_orientacion_deg=[0, 10, 20],
                          espejo_punto_x_px=1.0, espejo_punto_y_px=2.0)).to_csv(q / "muestras.csv", index=False)
        s = itp.leer_secuencias([q])
        assert len(s) == 3 and s[2]["geometria"][1] == 20 and s[1]["nombre"] == "temporal/v001"
        espera_error(ValueError, lambda: itp.leer_secuencias([d / "a.npy", d / "a.npy"]))   # nombres repetidos
        # .tif con el config.json del simulador al lado: geometria y dt de ahi (como simulador.guardar_config)
        t = d / "con_config"
        t.mkdir()
        tifffile.imwrite(t / "v.tif", v)
        import json
        (t / "config.json").write_text(json.dumps({"convencion_z": "x", "config": dict(
            usar_espejo=True, angulo_espejo_eje_deg=45.0, orientacion_espejo_deg=30.0, espejo_punto_px=[3.0, 4.0], dt_s=0.05)}))
        s = itp.leer_secuencias([t / "v.tif"])[0]
        assert s["geometria"] == [45.0, 30.0, 3.0, 4.0] and s["dt_s"] == 0.05 and s["config_sim"] == t / "config.json"
        g = itp.geometria_secuencia(s)
        assert g.shape == (5, 4) and (g.espejo_orientacion_deg == 30).all()


def _gt_det(T=30, n=4, seed=0):
    fr, pos, pid = _caminatas(n, T, paso=50.0, sep=2000.0, seed=seed)
    gt = pd.DataFrame(dict(frame=fr, particle_id=pid, x_px=pos[:, 0] / PX, y_px=pos[:, 1] / PX, z_nm=pos[:, 2],
                           en_fov=True, en_rango_z=True))
    return gt


def test_metricas_tracking():
    T = 30
    gt = _gt_det(T)
    # GT perfecto con sus identidades: todo seguido
    det = gt[["frame", "x_px", "y_px", "z_nm"]].assign(conf=1.0, track_id=gt.particle_id)
    s, _ = mtr.evaluar_secuencia(gt, det, PX, T)
    a = mtr.agregar(s)
    assert np.isclose(a["alpha"], 1) and a["idsw_por_pista"] == 0 and a["seguidas"] == 1 and a["rmse_z_nm"] == 0
    assert a["recall"] == 1 and a["precision"] == 1 and np.isclose(a["cobertura"], 1)
    # oraculo de identidad = identidades GT
    de = mtr.emparejar_detecciones(gt, det.drop(columns="track_id"), PX)
    assert (mtr.oraculo_identidad(de) == gt.particle_id.to_numpy()).all()
    # intercambio de identidades entre 0 y 1 desde el cuadro 15: 1 idsw en cada una, no seguidas
    tid = gt.particle_id.to_numpy().copy()
    c = gt.frame.to_numpy() >= 15
    tid[c & (gt.particle_id == 0).to_numpy()] = 1
    tid[c & (gt.particle_id == 1).to_numpy()] = 0
    s, _ = mtr.evaluar_secuencia(gt, det.assign(track_id=tid), PX, T)
    assert s["idsw"] == 2 and s["seguidas"] == 2 and s["idsw_sin_enc"] == 2
    # emisor no evaluable: su deteccion se ignora (no es FP) y no cuenta como FN
    gt2 = gt.copy()
    gt2.loc[(gt2.particle_id == 3) & (gt2.frame < 5), "en_rango_z"] = False
    s, de = mtr.evaluar_secuencia(gt2, det, PX, T)
    assert s["fp"] == 0 and s["fn"] == 0 and de.ignorada.sum() == 5
    # deteccion fuera de tolerancia: FP + FN; error de z conocido en los TP
    det3 = det.copy()
    det3.loc[det3.index[:3], "z_nm"] += 1000.0
    det3.loc[det3.index[3:], "z_nm"] += 50.0
    s, _ = mtr.evaluar_secuencia(gt, det3, PX, T)
    a = mtr.agregar(s)
    assert s["fp"] == 3 and s["fn"] == 3 and np.isclose(a["rmse_z_nm"], 50.0) and np.isclose(a["rmse_x_nm"], 0)
    # encuentros: dos particulas a < 400 nm lateral; el idsw del cruce se atribuye al encuentro
    t = np.arange(T)
    g = pd.DataFrame(dict(frame=np.r_[t, t], particle_id=np.r_[np.zeros(T, int), np.ones(T, int)],
                          x_px=np.r_[(-1500 + 100.0 * t), (1500 - 100.0 * t)] / PX,
                          y_px=np.r_[np.full(T, 30.0), np.full(T, -30.0)] / PX, z_nm=0.0,
                          en_fov=True, en_rango_z=True))
    tid = g.particle_id.to_numpy().copy()
    tid[(g.frame >= 16).to_numpy()] = 1 - tid[(g.frame >= 16).to_numpy()]
    s, _ = mtr.evaluar_secuencia(g, g[["frame", "x_px", "y_px", "z_nm"]].assign(conf=1.0, track_id=tid), PX, T)
    assert s["idsw"] == 2 and s["idsw_enc_cerca"] == 2 and s["cuadros_enc_cerca"] > 0 and s["cuadros_enc_sep"] == 0
    # sin detecciones
    s, _ = mtr.evaluar_secuencia(gt, det.iloc[:0], PX, T)
    assert s["tp"] == 0 and s["fn"] == len(gt) and s["n_pistas_est"] == 0
