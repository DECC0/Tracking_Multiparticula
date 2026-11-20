"""Tests de P2 (cabeza de reflejos; resultados/resultados_physics_informed_paso0.md):
opciones de la config, SNR y visibilidad de los reflejos en el GT, reflejos
objetivo en los items y en collate, target 2D (posicion, sigma, reflejos no
visibles o ausentes sin objetivo positivo), cabeza (formas, cotas, gradientes,
inicializacion del resto de la red igual que sin ella), perdida auxiliar (peso
0 = la de siempre, bit a bit), detectar_reflejos, DatasetDisco con reflejos e
inferencia sin correspondencias. Apagada, la red y los items son los de antes
(tests/test_regresion_celula.py y la comprobacion bit a bit de A45 cubren el
resto)."""
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from comun import cfg_datos, espera_error, SMOKE
from config import ConfigDatos, ConfigTarget, ConfigModelo, ConfigPostproc, cargar_config
from data.dataset import DatasetSimulado, DatasetDisco, collate, pregenerar
from data.simulacion import (sim, config_simulador, config_muestra, generar_muestra, tabla_pmax_reflejo,
                             reflejos_objetivo)
from data.target import RejillaVoxeles
from models import crear_modelo, crear_perdida
from postproc import detectar_reflejos

ESPEJO_SIM = dict(usar_espejo=True, dist_max_espejo_um=1.5, K_psf=32, z_paso_nm=100.0, angulo_espejo_eje_deg=45.0,
                  recorte_pupila_reflejo=True, fotones_rango=(300.0, 20000.0), fondo_rango=(5.0, 40.0),
                  n_emisores_rango=(3, 8))
SMOKE_P2 = ["datos.simulador.usar_espejo=true", "datos.simulador.dist_max_espejo_um=1.5",
            "datos.simulador.recorte_pupila_reflejo=true", "datos.espejo_orientacion_aleatoria=true",
            "datos.espejo_punto_aleatorio=true", "datos.canal_distancia_espejo=true", "datos.reflejos=true",
            "modelo.cabeza_reflejos=true"]
H, W = 24, 40


def cfg_p2(**kw):
    return cfg_datos(mascara="esferica", sim_kw=ESPEJO_SIM,
                     **{"espejo_orientacion_aleatoria": True, "espejo_punto_aleatorio": True, "reflejos": True, **kw})


@lru_cache(maxsize=None)
def banco_p2():
    return sim.BancoPSF(config_simulador(cfg_p2(), 0))


@lru_cache(maxsize=None)
def muestras(n=24, seed=5, **kw):
    cd = cfg_p2(**dict(kw))
    cs = config_simulador(cd, seed)
    return cd, cs, [generar_muestra(cd, cs, banco_p2(), i) for i in range(n)]


def test_config_de_p2():
    c = cargar_config(SMOKE)
    assert not c.datos.reflejos and not c.modelo.cabeza_reflejos                  # apagado por defecto
    assert c.datos.reflejos_snr_min == 3.46 and c.target.sigma_reflejo_nm == 25.0
    espera_error(ValueError, cargar_config, SMOKE, ["modelo.cabeza_reflejos=true"])   # sin datos.reflejos
    espera_error(ValueError, ConfigDatos, reflejos=True)                          # sin espejo
    espera_error(ValueError, cfg_p2, espejo_angulo_eje_rango_deg=(40.0, 50.0))    # beta por muestra con snr
    cfg_p2(espejo_angulo_eje_rango_deg=(40.0, 50.0), reflejos_visibilidad="todos")   # sin tabla: se acepta
    espera_error(ValueError, cfg_p2, reflejos_visibilidad="algunos")
    espera_error(ValueError, ConfigTarget, sigma_reflejo_nm=0.0)
    espera_error(ValueError, ConfigModelo, canales_cabeza_reflejos=0)
    espera_error(ValueError, ConfigPostproc, reflejo_confianza="otra")
    a45 = cargar_config(SMOKE.replace("smoke.yaml", "celula_b45fijo.yaml"))
    assert not a45.datos.reflejos and not a45.modelo.cabeza_reflejos


def test_snr_y_visibilidad_de_los_reflejos():
    cd, cs, ms = muestras()
    tz, tp = tabla_pmax_reflejo(config_muestra(cd, cs, 0), banco_p2())
    assert np.allclose(np.diff(tz), 20.0) and np.all(np.mod(tz, 20.0) == 0) and np.all(tp > 0)
    vis, n_fov = 0, 0
    for i, (img, gt, meta) in enumerate(ms):
        cm = config_muestra(cd, cs, i)
        fuera = ~gt.reflejo_en_fov
        assert gt.snr_reflejo[fuera].isna().all() and not gt.reflejo_visible[fuera].any()
        g = gt[gt.reflejo_en_fov]
        if len(g):                                               # SNR a mano con la PSF recortada exacta (phi = 0)
            psf = sim.PSFRecortada(replace(cm, orientacion_espejo_deg=0.0), banco_p2().K)
            z0 = float(g.z_reflejo_nm.iloc[0])
            k = np.searchsorted(tz, z0)
            p_nodo = psf.psf(tz[k]).max()
            assert np.isclose(p_nodo, tp[k], rtol=1e-12)
            assert (g.reflejo_visible == (g.snr_reflejo >= cd.reflejos_snr_min)).all()
        assert meta["n_reflejos_objetivo"] == int(gt.reflejo_visible.sum())
        vis += int(gt.reflejo_visible.sum())
        n_fov += len(g)
    assert 0 < vis < n_fov, "las muestras de prueba deben tener reflejos visibles y no visibles"


def test_reflejos_no_cambian_la_muestra():
    """datos.reflejos no consume numeros aleatorios: misma imagen y mismo GT (mas dos columnas)."""
    cd, cs, ms = muestras()
    cd0 = replace(cd, reflejos=False)
    for i in (0, 5, 11):
        img0, gt0, meta0 = generar_muestra(cd0, cs, banco_p2(), i)
        img1, gt1, meta1 = ms[i]
        assert np.array_equal(img0, img1)
        assert set(gt1.columns) - set(gt0.columns) == {"snr_reflejo", "reflejo_visible"}
        pd.testing.assert_frame_equal(gt0, gt1[gt0.columns])
        assert set(meta1) - set(meta0) == {"n_reflejos_objetivo"}


def test_items_y_collate_con_reflejos():
    cd, cs, ms = muestras()
    ds = DatasetSimulado(cd, 6, 5, banco=banco_p2())
    items = [ds[i] for i in range(6)]
    for i, it in enumerate(items):
        gt = ms[i][1]
        esperado = gt.loc[gt.reflejo_en_fov & gt.reflejo_visible, ["x_reflejo_px", "y_reflejo_px"]].to_numpy(np.float32)
        assert it["refl"].shape == (len(esperado), 2) and np.array_equal(it["refl"].numpy(), esperado)
    lote = collate(items)
    R = max(len(it["refl"]) for it in items)
    assert lote["refl"].shape == (6, R, 2) and lote["valido_refl"].sum() == sum(len(it["refl"]) for it in items)
    sin = DatasetSimulado(replace(cd, reflejos=False), 6, 5, banco=banco_p2())
    it0 = sin[0]
    assert "refl" not in it0 and torch.equal(it0["imagen"], items[0]["imagen"]) and torch.equal(it0["pos"], items[0]["pos"])
    assert set(collate([sin[i] for i in range(3)])) == {"imagen", "pos", "valido", "idx"}
    todos = DatasetSimulado(replace(cd, reflejos_visibilidad="todos"), 6, 5, banco=banco_p2())
    for i in range(6):
        gt = ms[i][1]
        assert len(todos[i]["refl"]) == int(gt.reflejo_en_fov.sum())


def test_target_de_reflejos():
    cs = config_simulador(cfg_p2(), 5)
    rej = RejillaVoxeles.desde_config(ConfigTarget(), cs)
    assert np.isclose(rej.sigma_reflejo, 25.0 / (cs.pixel_nm / 4))
    refl = torch.tensor([[[3.3, 7.6], [30.15, 18.4], [0.0, 0.0]]], dtype=torch.float64)
    ok = torch.tensor([[True, True, False]])
    T = rej.target_reflejos(refl, ok)
    assert T.shape == (1, 1, 4 * H, 4 * W) and float(T.max()) <= rej.escala + 1e-9
    for x, y in refl[0, :2].tolist():                            # centroide local = posicion GT
        v, u, _ = rej.a_voxel(x, y, 0.0)
        u0, v0 = int(round(u)), int(round(v))
        w = T[0, 0, u0 - 4:u0 + 5, v0 - 4:v0 + 5]
        uu, vv = torch.meshgrid(torch.arange(u0 - 4, u0 + 5), torch.arange(v0 - 4, v0 + 5), indexing="ij")
        assert abs(float((w * uu).sum() / w.sum()) - u) < 1e-3 and abs(float((w * vv).sum() / w.sum()) - v) < 1e-3
    assert float(T[0, 0, :4, :4].abs().max()) < 1e-6            # el relleno (0, 0) no deja objetivo
    assert float(rej.target_reflejos(refl[:, :0], ok[:, :0]).abs().max()) == 0.0


def test_reflejos_no_visibles_ni_ausentes_sin_objetivo():
    cd, cs, ms = muestras()
    ds = DatasetSimulado(cd, 24, 5, banco=banco_p2())
    rej = RejillaVoxeles.desde_config(ConfigTarget(), cs)
    revisados = 0
    for i in range(24):
        gt = ms[i][1]
        it = ds[i]
        T = rej.target_reflejos(it["refl"][None].double(), torch.ones(1, len(it["refl"]), dtype=torch.bool))[0, 0]
        for _, r in gt[gt.reflejo_en_fov & ~gt.reflejo_visible].iterrows():
            v, u, _ = rej.a_voxel(r.x_reflejo_px, r.y_reflejo_px, 0.0)
            d_vis = np.hypot(it["refl"][:, 0].numpy() - r.x_reflejo_px, it["refl"][:, 1].numpy() - r.y_reflejo_px)
            if len(d_vis) and d_vis.min() < 1.0:                 # un visible encima: su objetivo es legitimo
                continue
            u0, v0 = int(np.clip(round(u), 0, 4 * H - 1)), int(np.clip(round(v), 0, 4 * W - 1))
            assert float(T[u0, v0]) < 1e-3 * rej.escala
            revisados += 1
    assert revisados > 0


def test_cabeza_formas_cotas_gradientes_e_inicializacion():
    cfg = cargar_config(SMOKE, SMOKE_P2)
    cfg0 = cargar_config(SMOKE, SMOKE_P2[:-2])
    from utils import rejilla_de
    rej = rejilla_de(cfg)
    torch.manual_seed(3)
    m = crear_modelo(cfg, rej)
    torch.manual_seed(3)
    m0 = crear_modelo(cfg0, rej)
    sd, sd0 = m.state_dict(), m0.state_dict()
    assert set(sd0) < set(sd) and all(k.startswith("cabeza_reflejos.") for k in set(sd) - set(sd0))
    assert all(torch.equal(sd[k], sd0[k]) for k in sd0)          # el resto de la red se inicializa igual
    x = torch.randn(2, cfg.datos.canales_entrada, rej.H, rej.W)
    V, Q = m.train()(x)
    assert V.shape == (2, *rej.forma) and Q.shape == (2, 1, rej.Hs, rej.Ws)
    assert float(Q.detach().min()) >= 0 and float(Q.detach().max()) <= rej.escala and torch.isfinite(Q).all()
    assert torch.is_tensor(m0.train()(x))                        # sin cabeza: un tensor, como siempre
    perd = crear_perdida(cfg, rej)
    pos = torch.tensor([[[10.0, 12.0, 100.0]], [[20.0, 5.0, -300.0]]])
    refl = torch.tensor([[[3.0, 4.0]], [[30.0, 25.0]]])
    ok = torch.ones(2, 1, dtype=torch.bool)
    tot, v = perd(V, rej.target(pos, ok), Q, rej.target_reflejos(refl, ok))
    assert {"mse", "dice", "refl_mse", "refl_dice", "reales", "reflejos"} <= set(v) and torch.isfinite(tot)
    tot.backward()
    g_cab = torch.cat([p.grad.flatten() for p in m.cabeza_reflejos.parameters()])
    g_tronco = torch.cat([p.grad.flatten() for p in m.entrada.parameters()])
    assert torch.isfinite(g_cab).all() and g_cab.abs().max() > 0 and torch.isfinite(g_tronco).all()


def test_peso_cero_es_la_perdida_de_siempre():
    """Con peso_reflejos = 0 la perdida y los gradientes del tronco y de la cabeza de reales son
    los de la red sin P2, bit a bit (la cabeza no recibe gradiente)."""
    cfg = cargar_config(SMOKE, SMOKE_P2 + ["perdida.peso_reflejos=0.0"])
    cfg0 = cargar_config(SMOKE, SMOKE_P2[:-2])
    from utils import rejilla_de
    rej = rejilla_de(cfg)
    torch.manual_seed(1)
    m = crear_modelo(cfg, rej).train()
    torch.manual_seed(1)
    m0 = crear_modelo(cfg0, rej).train()
    x = torch.randn(2, cfg.datos.canales_entrada, rej.H, rej.W)
    pos = torch.tensor([[[10.0, 12.0, 100.0]], [[20.0, 5.0, -300.0]]])
    ok = torch.ones(2, 1, dtype=torch.bool)
    V, Q = m(x)
    V0 = m0(x)
    assert torch.equal(V, V0)
    tot, v = crear_perdida(cfg, rej)(V, rej.target(pos, ok), Q, rej.target_reflejos(pos[..., :2], ok))
    tot0, _ = crear_perdida(cfg0, rej)(V0, rej.target(pos, ok))
    assert torch.equal(tot, tot0) and float(v["reflejos"]) > 0
    tot.backward()
    tot0.backward()
    p0 = dict(m0.named_parameters())
    for k, p in m.named_parameters():
        if k.startswith("cabeza_reflejos."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0
        else:
            assert torch.equal(p.grad, p0[k].grad), k


def test_detectar_reflejos():
    cs = config_simulador(cfg_p2(), 5)
    rej = RejillaVoxeles.desde_config(ConfigTarget(), cs)
    rng = np.random.default_rng(0)
    xy = np.c_[rng.uniform(2, W - 3, 6), rng.uniform(2, H - 3, 6)]
    xy = xy[np.r_[True, np.hypot(*(xy[1:] - xy[:1]).T) > 2.0]]  # separados
    refl = torch.tensor(xy[None], dtype=torch.float32)
    T = rej.target_reflejos(refl, torch.ones(1, len(xy), dtype=torch.bool))
    pp = ConfigPostproc()
    d = detectar_reflejos(T, rej, pp)
    assert len(d) == len(xy) and set(d.columns) == {"b", "x_px", "y_px", "conf"}
    dist = np.hypot(d.x_px.to_numpy()[:, None] - xy[None, :, 0], d.y_px.to_numpy()[:, None] - xy[None, :, 1])
    assert dist.min(1).max() * cs.pixel_nm < 2.0                 # piso del centro de masa (~1 nm, Paso 0)
    assert np.allclose(d.conf, 1.0, atol=0.05)
    assert len(detectar_reflejos(T, rej, replace(pp, reflejo_umbral=1.2))) == 0
    assert len(detectar_reflejos(torch.zeros_like(T), rej, pp)) == 0
    meseta = torch.zeros_like(T)
    meseta[0, 0, 40:43, 60:63] = rej.escala                      # saturada: un solo reflejo
    assert len(detectar_reflejos(meseta, rej, pp)) == 1


def test_disco_con_reflejos_y_entrenamiento_corto():
    cd, cs, ms = muestras()
    with tempfile.TemporaryDirectory() as tmp:
        pregenerar(cd, 5, 5, f"{tmp}/d", banco=banco_p2())
        disco, sim_ = DatasetDisco(f"{tmp}/d"), DatasetSimulado(cd, 5, 5, banco=banco_p2())
        for i in range(5):
            assert torch.equal(disco[i]["refl"], sim_[i]["refl"]) and torch.equal(disco[i]["imagen"], sim_[i]["imagen"])
        from train import entrenar
        cfg = cargar_config(SMOKE, SMOKE_P2 + [f"entrenamiento.carpeta_corridas={tmp}", "entrenamiento.epocas=1",
                                               "entrenamiento.metricas_val=true", "datos.n_train=8", "datos.n_val=4"])
        Path(f"{tmp}/c").mkdir()
        log = entrenar(cfg, f"{tmp}/c", log=lambda *a, **k: None)
        assert {"train_reales", "train_reflejos", "val_refl_mse", "val_refl_recall"} <= set(log.columns)
        from utils import cargar_modelo, rejilla_de
        from infer import localizar_reflejos, predecir
        modelo, cfg2, _ = cargar_modelo(f"{tmp}/c/mejor.pt")
        imgs = np.stack([ms[i][0][0] for i in range(3)])
        geo = pd.DataFrame([ms[i][2] for i in range(3)])
        V = predecir(modelo, imgs, cfg2, cs, "cpu", "no", geo)                # por defecto, solo el volumen
        assert torch.is_tensor(V) and V.shape == (3, *rejilla_de(cfg2, H, W).forma)
        reales, refl = localizar_reflejos(modelo, imgs, cfg2, cs, "cpu", "no", geometria=geo)
        assert set(refl.columns) == {"t", "x_px", "y_px", "conf"} and set(reales.columns) >= {"t", "z_nm"}
        c_sin = cargar_config(SMOKE)                                          # sin cabeza: reflejos=True es un error
        espera_error(ValueError, predecir, crear_modelo(c_sin, rejilla_de(c_sin)), imgs[:, :32], c_sin,
                     config_simulador(c_sin.datos, 1), "cpu", "no", None, True)


def _epocas_mejores(serie):
    """Epocas en que la serie marca un nuevo minimo (como train.py: estrictamente menor)."""
    m, out = np.inf, []
    for e, v in enumerate(serie):
        if v < m:
            m = v
            out.append(e)
    return out


def test_mejor_reales_y_reanudar():
    """P2 guarda mejor.pt por la perdida total de val y mejor_reales.pt por val_reales (la del volumen,
    criterio de A45); el criterio sobrevive a --reanudar. Sin la cabeza no hay mejor_reales ni columna nueva."""
    from train import entrenar
    from utils import cargar_checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        cfg = cargar_config(SMOKE, SMOKE_P2 + [f"entrenamiento.carpeta_corridas={tmp}", "entrenamiento.epocas=3",
                                               "datos.n_train=8", "datos.n_val=4", "entrenamiento.lr=0.03"])
        Path(f"{tmp}/c").mkdir()
        entrenar(cfg, f"{tmp}/c", log=lambda *a, **k: None)
        cfg5 = replace(cfg, entrenamiento=replace(cfg.entrenamiento, epocas=5))
        log = entrenar(cfg5, f"{tmp}/c", reanudar=True, log=lambda *a, **k: None)
        assert list(log.epoca) == [0, 1, 2, 3, 4] and {"mejor", "mejor_reales", "val_reales"} <= set(log.columns)
        assert list(log.index[log.mejor]) == _epocas_mejores(log.val_total)
        assert list(log.index[log.mejor_reales]) == _epocas_mejores(log.val_reales)
        assert np.allclose(log.val_total, log.val_reales + cfg.perdida.peso_reflejos * log.val_reflejos, rtol=1e-5)
        ck, ckr = cargar_checkpoint(f"{tmp}/c/mejor.pt"), cargar_checkpoint(f"{tmp}/c/mejor_reales.pt")
        assert ck["epoca"] == _epocas_mejores(log.val_total)[-1]
        assert ckr["epoca"] == _epocas_mejores(log.val_reales)[-1]
        assert np.isclose(ckr["mejor_val_reales"], log.val_reales.min())
        # sin la cabeza: los archivos y columnas de siempre
        cfg0 = cargar_config(SMOKE, [f"entrenamiento.carpeta_corridas={tmp}", "entrenamiento.epocas=1",
                                     "datos.n_train=4", "datos.n_val=4"])
        Path(f"{tmp}/a").mkdir()
        log0 = entrenar(cfg0, f"{tmp}/a", log=lambda *a, **k: None)
        assert not Path(f"{tmp}/a/mejor_reales.pt").exists() and "mejor_reales" not in log0.columns
        assert "mejor_val_reales" not in cargar_checkpoint(f"{tmp}/a/ultimo.pt")
        assert sorted(p.name for p in Path(f"{tmp}/a").iterdir()) == sorted(
            ["config.yaml", "log.csv", "log_iter.csv", "curvas.png", "ultimo.pt", "mejor.pt"])
