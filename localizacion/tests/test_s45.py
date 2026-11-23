"""Tests de las dos opciones que usa el piloto S45 (configs/s45_single.yaml), las dos desactivadas por defecto:
datos.prob_sin_emisor (escenas sin emisores con su propio flujo; 0 -> muestras de siempre) y
entrenamiento.inicializar_desde (fine-tuning: copia el checkpoint, registra su sha256, carga solo los pesos y
rechaza una arquitectura o rejilla distinta)."""
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from comun import espera_error
from config import cargar_config
from data.simulacion import config_simulador, config_muestra
from train import entrenar

SMOKE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "smoke.yaml")
S45 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "s45_single.yaml")


def mudo(*_):
    pass


def test_prob_sin_emisor():
    """Con prob > 0 una fraccion ~prob de muestras pasa a n = 0 y las demas quedan iguales que sin la opcion."""
    cfg0 = cargar_config(SMOKE).datos
    cfg1 = cargar_config(SMOKE, ["datos.prob_sin_emisor=0.3"]).datos
    cs = config_simulador(cfg0, 7)
    vacias = 0
    for i in range(200):
        a, b = config_muestra(cfg0, cs, i), config_muestra(cfg1, cs, i)
        if b.n_emisores_rango == (0, 0):
            vacias += 1
            assert a.n_emisores_rango != (0, 0)
        else:
            assert a == b                                            # el resto de los sorteos no cambia
    assert 40 <= vacias <= 80
    espera_error(ValueError, lambda: cargar_config(SMOKE, ["datos.prob_sin_emisor=1.0"]))


def test_config_s45_solo_cambia_lo_declarado():
    """s45_single.yaml = la config de la corrida A45 s0 salvo los campos declarados en su cabecera."""
    import glob
    run = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corridas",
                                        "hypatia_celula45fijo_b45_cerca_s0_*")))
    if not run:
        return                                                       # sin la corrida local no hay con que comparar
    a = yaml.safe_load(Path(run[0], "config.yaml").read_text())
    b = yaml.safe_load(Path(S45).read_text())
    for sec in ("target", "modelo", "perdida", "postproc"):
        assert a[sec] == b[sec], sec
    da, db = dict(a["datos"]), dict(b["datos"])
    sa, sb = da.pop("simulador"), db.pop("simulador")
    assert {k for k in sa if sa[k] != sb.get(k)} == {"n_emisores_rango"} and set(sa) == set(sb)
    assert {k for k in set(da) | set(db) if da.get(k) != db.get(k)} == {"ratio_reflejo_rango", "prob_sin_emisor", "seed_train",
                                                                       "seed_val"}
    assert db["seed_train"] not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11) and db["seed_val"] not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)


def test_inicializar_desde():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for d in ("base", "ft", "mal", "mal2"):
            (tmp / d).mkdir()
        cfg = cargar_config(SMOKE, ["entrenamiento.epocas=1"])
        entrenar(cfg, tmp / "base", log=mudo)
        origen = tmp / "base" / "mejor.pt"
        sha = hashlib.sha256(origen.read_bytes()).hexdigest()
        pesos = torch.load(origen, map_location="cpu", weights_only=False)["modelo"]
        # 0 epocas de entrenamiento no existe; con lr ~0 los pesos finales ~ iniciales (y no los de una red nueva)
        cfg2 = cargar_config(SMOKE, ["entrenamiento.epocas=1", f"entrenamiento.inicializar_desde={origen}", "entrenamiento.lr=1.0e-12",
                                     "entrenamiento.semilla=5"])
        entrenar(cfg2, tmp / "ft", log=mudo)
        reg = yaml.safe_load((tmp / "ft" / "inicializacion.yaml").read_text())
        assert reg["sha256"] == sha and (tmp / "ft" / "inicializacion.pt").exists()
        assert hashlib.sha256(origen.read_bytes()).hexdigest() == sha                 # el original no se toca
        fin = torch.load(tmp / "ft" / "ultimo.pt", map_location="cpu", weights_only=False)["modelo"]
        k = next(n for n, v in pesos.items() if v.dtype.is_floating_point and v.ndim == 4)
        assert torch.allclose(fin[k], pesos[k], atol=1e-6)
        # arquitectura o rejilla distintas: error
        cfg_mal = cargar_config(SMOKE, [f"entrenamiento.inicializar_desde={origen}", "target.upsampling=2"])
        espera_error(ValueError, lambda: entrenar(cfg_mal, tmp / "mal", log=mudo))
        cfg_mal = cargar_config(SMOKE, [f"entrenamiento.inicializar_desde={tmp / 'no_existe.pt'}"])
        espera_error(FileNotFoundError, lambda: entrenar(cfg_mal, tmp / "mal2", log=mudo))
