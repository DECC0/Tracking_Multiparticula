"""Tests del modo single-object (tracking_objeto.py) y de su CLI: el centro de un objeto de dos manchas
es su centro de luz (no una de las manchas) y no salta entre ellas; el grupo cuenta sus detecciones; el
reflejo dentro de la region deja un hueco; la z no se promedia; la CLI single-object corre con
--detecciones-de + --imagenes y no cambia las salidas del modo single."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import yaml

import infer_tracking_p3 as itp
import tracking_objeto as to
import tracking_single as ts

PX = 98.48


def _gauss(H, W, x, y, A, s=1.3):
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    return A * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * s * s))


def _escena(T=30, H=64, W=72, sep=4.0, seed=0, refl_dx=None):
    """Objeto de dos manchas (flujo 2:1, separadas sep px) que se mueve despacio; A45 'detecta' cada mancha
    (con z distintas) y hay espurias lejanas. refl_dx: reflejo (mancha) a refl_dx px en -x (lado del espejo, phi = 0)."""
    rng = np.random.default_rng(seed)
    c = np.array([30.0, 32.0]) + np.cumsum(rng.normal(0, 0.3, (T, 2)), 0)
    imgs, det, man = np.empty((T, H, W)), [], []
    for t in range(T):
        a, b = c[t] + [-sep / 3, 0], c[t] + [2 * sep / 3, 0]           # centro de luz (2:1) en c[t]
        imgs[t] = 5 + _gauss(H, W, *a, 400) + _gauss(H, W, *b, 200)
        det += [dict(frame=t, x_px=a[0] + rng.normal(0, 0.05), y_px=a[1], z_nm=-1500.0, conf=1.0),
                dict(frame=t, x_px=b[0] + rng.normal(0, 0.05), y_px=b[1], z_nm=200.0, conf=0.6),
                dict(frame=t, x_px=rng.uniform(55, 70), y_px=rng.uniform(2, 60), z_nm=0.0, conf=0.5)]
        if refl_dx is not None:
            xr = c[t][0] - refl_dx
            imgs[t] += _gauss(H, W, xr, c[t][1], 300)
            man.append(dict(frame=t, x_px=xr, y_px=c[t][1], fotones=3000.0, snr=20.0))
    d = pd.DataFrame(det).assign(secuencia="s")
    d.insert(0, "det_id", np.arange(len(d)))
    return c, imgs, d, (pd.DataFrame(man).assign(secuencia="s") if man else None)


def _params():
    return ts.ParametrosSingle(sigma_loc_nm=(20, 20, 60), paso_nm=40.0, usar_z=False)


def test_centro_de_luz_y_grupo():
    c, imgs, d, _ = _escena()
    d2, ob, _ = to.rastrear_objeto_tabla(d, _params(), to.ParametrosObjeto(), PX, {"s": 30}, {"s": imgs.shape[1:]}, {"s": imgs})
    a = ob[ob.estado == "aceptado"]
    assert len(a) >= 28
    err = np.hypot(a.x_px - c[a.frame, 0], a.y_px - c[a.frame, 1])
    assert err.max() < 0.15                                          # centro de luz, no una mancha (a 1.3 / 2.7 px)
    assert (a.n_grupo == 2).all()
    assert (np.hypot(np.diff(a.x_px), np.diff(a.y_px)) < 1.5).all()    # no salta entre manchas
    assert (a.z_grupo_min_nm == -1500).all() and (a.z_grupo_max_nm == 200).all()   # z: rango, sin promediar
    assert d2.grupo_objeto.sum() == 2 * len(a) and not d2[d2.x_px > 50].grupo_objeto.any()


def test_reflejo_en_la_region_deja_hueco():
    c, imgs, d, man = _escena(refl_dx=7.0)
    geo = {"s": dict(beta=45.0, phi=0.0, p0=(2.0, 32.0))}
    _, ob, _ = to.rastrear_objeto_tabla(d, _params(), to.ParametrosObjeto(), PX, {"s": 30}, {"s": imgs.shape[1:]}, {"s": imgs}, man, geo)
    assert (ob.estado == "solapa_reflejo").sum() >= 25 and ob.x_px.isna().sum() >= 25
    c, imgs, d, man = _escena(refl_dx=25.0)                           # reflejo lejos: no se toca, y hay z provisional
    _, ob, _ = to.rastrear_objeto_tabla(d, _params(), to.ParametrosObjeto(), PX, {"s": 30}, {"s": imgs.shape[1:]}, {"s": imgs}, man, geo)
    a = ob[ob.estado == "aceptado"]
    assert len(a) >= 28 and a.z_triangulada_provisional_nm.notna().all()
    assert np.allclose(a.x_reflejo_px, c[a.frame, 0] - 25.0, atol=0.2)


def test_cli_single_object_y_single_sin_cambios():
    c, imgs, d, _ = _escena()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "prev").mkdir()
        tifffile.imwrite(tmp / "v.tif", (imgs / 0.46 + 99).astype(np.uint16))
        from data.simulacion import sim
        sim.guardar_config(sim.Config(H=64, W=72, gain=0.46, offset=99.0, read_noise=3.26), tmp / "config.json")
        d.assign(secuencia="v.tif").to_csv(tmp / "prev" / "detecciones_a45.csv", index=False)
        meta = dict(pixel_nm=PX, secuencias=[dict(secuencia="v.tif", n_cuadros=30, H=64, W=72, dt_s=0.1, espejo_angulo_eje_deg=45.0,
                                                 espejo_orientacion_deg=0.0, espejo_punto_x_px=2.0, espejo_punto_y_px=32.0)])
        (tmp / "prev" / "tracking.yaml").write_text(yaml.safe_dump(meta))
        comun = ["--detecciones-de", str(tmp / "prev"), "--modelos", "a45", "--paso-nm", "40", "--sigma-loc-nm", "20", "20", "60", "--sin-z"]
        try:
            itp.main(comun + ["--modo-tracking", "single-object", "--imagenes", str(tmp / "v.tif"), "--salida", str(tmp / "obj")])
        except SystemExit as e:                                      # la camara de config.json la lee sim.cargar_config
            raise AssertionError(f"CLI single-object: {e}")
        ob = pd.read_csv(tmp / "obj" / "cuadros_objeto_a45.csv")
        assert (ob.estado == "aceptado").sum() >= 28 and ob.n_grupo.dropna().eq(2).all()
        assert yaml.safe_load((tmp / "obj" / "tracking.yaml").read_text())["modo_tracking"] == "single-object"
        itp.main(comun + ["--modo-tracking", "single", "--salida", str(tmp / "s1")])
        s1 = pd.read_csv(tmp / "s1" / "cuadros_single_a45.csv")
        d2, cu, _ = ts.rastrear_single_tabla(d.assign(secuencia="v.tif"), ts.ParametrosSingle(
            sigma_loc_nm=(20, 20, 60), paso_nm=40.0, usar_z=False, usar_espejo=False), PX, {"v.tif": 30}, {"v.tif": (64, 72)})
        assert (s1.estado.to_numpy() == cu.estado.to_numpy()).all()  # el modo single no cambia


def test_mancha_propia_lejos_del_espejo_no_es_reflejo():
    """Una mancha del propio objeto (no detectada por la red) en su linea epipolar, del lado del espejo y dentro de
    la region, NO deja hueco si la geometria no permite que el reflejo este ahi (objeto lejos del espejo)."""
    c, imgs, d, _ = _escena()
    man = pd.DataFrame([dict(frame=t, x_px=c[t, 0] - 3.0, y_px=c[t, 1], fotones=900.0, snr=8.0, secuencia="s") for t in range(30)])
    lejos = {"s": dict(beta=45.0, phi=0.0, p0=(-40.0, 32.0))}          # linea a ~70 px: L_min ~ 30 px > 9 px
    _, ob, _ = to.rastrear_objeto_tabla(d, _params(), to.ParametrosObjeto(), PX, {"s": 30}, {"s": imgs.shape[1:]}, {"s": imgs}, man, lejos)
    assert (ob.estado == "aceptado").sum() >= 28
    cerca = {"s": dict(beta=45.0, phi=0.0, p0=(2.0, 32.0))}            # cerca del espejo la misma mancha si puede ser el reflejo
    _, ob, _ = to.rastrear_objeto_tabla(d, _params(), to.ParametrosObjeto(), PX, {"s": 30}, {"s": imgs.shape[1:]}, {"s": imgs}, man, cerca)
    assert (ob.estado == "solapa_reflejo").sum() >= 25
