"""
Datasets de torch:
    DatasetSimulado : muestras generadas on-the-fly con el simulador
    DatasetDisco    : muestras pregeneradas con pregenerar()
Para el mismo (seed, idx) los dos devuelven lo mismo:
    {"imagen": (C, H, W) float32 normalizada (+ el canal de distancia al espejo
               si datos.canal_distancia_espejo: C + 1 canales),
     "pos":    (n, 3) float32 [x_px, y_px, z_nm] de los emisores dentro del FOV,
     "idx":    int}
y, con datos.reflejos (P2), "refl": (m, 2) float32 [x_px, y_px] de los
reflejos objetivo (data.simulacion.reflejos_objetivo).
collate() rellena pos a (B, E_max, 3) con una mascara "valido" (B, E_max) (y
refl a (B, R_max, 2) con "valido_refl"); los targets se construyen despues en
el dispositivo (data/target.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from config import ConfigDatos, a_dict, guardar_yaml
from data.simulacion import (sim, config_simulador, banco_compatible, generar_muestra, config_geometria, evaluable,
                             escala_distancia, mapa_distancia_espejo, reflejos_objetivo, config_muestra,
                             tabla_pmax_reflejo)


def normalizar(imagen, cfg_datos, cfg_sim):
    """ADU (C, H, W) -> entrada de la red (float32). Pasa a e- con la ganancia y
    el offset de la camara; "robusta" ademas centra cada canal con su mediana y
    lo divide por su desviacion robusta (1.4826 MAD), dominada por el ruido y
    el fondo cuando hay pocos emisores."""
    e = sim.adu_a_electrones(imagen, cfg_sim)
    if cfg_datos.normalizacion == "fija":
        return (e / cfg_datos.escala_entrada).astype(np.float32)
    med = np.median(e, axis=(-2, -1), keepdims=True)
    mad = np.median(np.abs(e - med), axis=(-2, -1), keepdims=True)
    return ((e - med) / np.maximum(1.4826 * mad, 1.0)).astype(np.float32)


def entrada_red(imagen, cfg_datos, cfg_sim, geometria=None, escala_px=None):
    """Imagen (C, H, W) en ADU -> entrada de la red: normalizada y, con
    canal_distancia_espejo, con el mapa de distancia al espejo de la geometria
    (fila con COLUMNAS_GEOMETRIA) como canal extra."""
    x = normalizar(imagen, cfg_datos, cfg_sim)
    if not cfg_datos.canal_distancia_espejo:
        return x
    if geometria is None:
        raise ValueError("la red usa el canal de distancia al espejo y la entrada no trae la geometria del espejo")
    escala_px = escala_px or escala_distancia(cfg_datos, cfg_sim)
    mapa = mapa_distancia_espejo(config_geometria(cfg_sim, geometria), x.shape[-2], x.shape[-1], escala_px)
    return np.concatenate([x, mapa[None]], axis=0)


def _item(imagen, pos, idx, cfg_datos, cfg_sim, geometria=None, refl=None):
    item = {"imagen": torch.from_numpy(entrada_red(imagen, cfg_datos, cfg_sim, geometria)),
            "pos": torch.from_numpy(np.array(pos, dtype=np.float32)),   # copia: pandas 3 devuelve vistas de solo lectura
            "idx": int(idx)}
    if refl is not None:
        item["refl"] = torch.from_numpy(np.array(refl, dtype=np.float32).reshape(-1, 2))
    return item


def _refl(cfg_datos, gt):
    """Posiciones (m, 2) [x_px, y_px] de los reflejos objetivo, o None sin datos.reflejos."""
    if not cfg_datos.reflejos:
        return None
    return gt.loc[reflejos_objetivo(cfg_datos, gt), ["x_reflejo_px", "y_reflejo_px"]].to_numpy(np.float32)


def _pos_en_fov(gt):
    """Posiciones de los emisores objetivo: en el FOV y, con celula, en el rango axial de la red."""
    return gt.loc[evaluable(gt), ["x_px", "y_px", "z_nm"]].to_numpy(np.float32)


class DatasetSimulado(Dataset):
    """n muestras del split de semilla seed, generadas al pedirlas."""

    def __init__(self, cfg_datos, n, seed, banco=None):
        self.cfg_datos = cfg_datos
        self.cfg_sim = config_simulador(cfg_datos, seed)
        if banco is None:
            banco = sim.BancoPSF(self.cfg_sim)
        elif not banco_compatible(banco, self.cfg_sim):
            raise ValueError("el banco de PSF no corresponde a la optica de datos.simulador")
        self.banco = banco
        self.n = int(n)
        self.desfase = 0
        if cfg_datos.reflejos and cfg_datos.reflejos_visibilidad == "snr":
            tabla_pmax_reflejo(config_muestra(cfg_datos, self.cfg_sim, 0), banco)   # una vez, antes de los workers

    def fijar_epoca(self, epoca):
        """Con renovar_por_epoca la epoca e usa las muestras e n ... (e + 1) n - 1.
        Llamarla antes de crear el iterador del DataLoader (sin persistent_workers)."""
        if self.cfg_datos.renovar_por_epoca:
            self.desfase = epoca * self.n

    def __len__(self):
        return self.n

    def muestra(self, i):
        """(imagen en ADU, gt, meta) sin normalizar de la muestra i."""
        return generar_muestra(self.cfg_datos, self.cfg_sim, self.banco, self.desfase + i)

    def __getitem__(self, i):
        imagen, gt, meta = self.muestra(i)
        return _item(imagen, _pos_en_fov(gt), self.desfase + i, self.cfg_datos, self.cfg_sim, meta,
                     _refl(self.cfg_datos, gt))


def _rellenar(items, clave, d):
    """(B, n_max, d) con las filas de items[b][clave] y la mascara (B, n_max)."""
    B = len(items)
    n_max = max(len(it[clave]) for it in items)
    x = torch.zeros(B, n_max, d)
    ok = torch.zeros(B, n_max, dtype=torch.bool)
    for b, it in enumerate(items):
        n = len(it[clave])
        x[b, :n] = it[clave]
        ok[b, :n] = True
    return x, ok


def collate(items):
    """Lista de items -> batch con pos rellenado a (B, E_max, 3) y mascara valido
    (y, si los items traen reflejos, refl (B, R_max, 2) y valido_refl)."""
    pos, valido = _rellenar(items, "pos", 3)
    lote = {"imagen": torch.stack([it["imagen"] for it in items]),
            "pos": pos, "valido": valido,
            "idx": torch.tensor([it["idx"] for it in items])}
    if "refl" in items[0]:
        lote["refl"], lote["valido_refl"] = _rellenar(items, "refl", 2)
    return lote


# ----------------------------------------------------------------------------
# Pregeneracion a disco
# ----------------------------------------------------------------------------

def pregenerar(cfg_datos, n, seed, carpeta, banco=None, cada=0):
    """Escribe en carpeta:
        imagenes.npy            (n, C, H, W) uint16 [ADU]
        ground_truth.csv        COLUMNAS_GT (+ snr), video_id = idx de la muestra
        muestras.csv            randomizacion de cada muestra
        config_simulador.json   simulador.Config del split + K_psf usado
        datos.yaml              ConfigDatos, n y seed
    y devuelve el ground truth. cada > 0 imprime el avance cada `cada` muestras."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    ds = DatasetSimulado(cfg_datos, n, seed, banco)
    forma = (n, cfg_datos.canales, ds.cfg_sim.H, ds.cfg_sim.W)
    imagenes = np.lib.format.open_memmap(carpeta / "imagenes.npy", mode="w+", dtype=np.uint16, shape=forma)
    tablas, metas = [], []
    for i in range(n):
        imagen, gt, meta = ds.muestra(i)
        imagenes[i] = imagen
        tablas.append(gt)
        metas.append(meta)
        if cada and (i + 1) % cada == 0:
            print(f"  {i + 1}/{n} muestras")
    imagenes.flush()
    del imagenes

    no_vacias = [t for t in tablas if len(t)] or tablas[:1]
    gt = pd.concat(no_vacias, ignore_index=True)
    gt.to_csv(carpeta / "ground_truth.csv", index=False)
    pd.DataFrame(metas).to_csv(carpeta / "muestras.csv", index=False)
    sim.guardar_config(ds.cfg_sim, carpeta / "config_simulador.json", ds.banco)
    guardar_yaml({"datos": a_dict(cfg_datos), "n": n, "seed": seed}, carpeta / "datos.yaml")
    return gt


class DatasetDisco(Dataset):
    """Muestras escritas por pregenerar(); las imagenes se leen con mmap."""

    def __init__(self, carpeta):
        carpeta = Path(carpeta)
        meta = yaml.safe_load((carpeta / "datos.yaml").read_text())
        self.cfg_datos = ConfigDatos(**meta["datos"])
        self.cfg_sim = sim.cargar_config(carpeta / "config_simulador.json")
        self.imagenes = np.load(carpeta / "imagenes.npy", mmap_mode="r")
        self.gt = pd.read_csv(carpeta / "ground_truth.csv")
        self.muestras = pd.read_csv(carpeta / "muestras.csv")
        dentro = self.gt[evaluable(self.gt)]
        self._pos = {int(i): g[["x_px", "y_px", "z_nm"]].to_numpy(np.float32)
                     for i, g in dentro.groupby("video_id")}
        self._refl = None
        if self.cfg_datos.reflejos:
            r = self.gt[reflejos_objetivo(self.cfg_datos, self.gt)]
            self._refl = {int(i): g[["x_reflejo_px", "y_reflejo_px"]].to_numpy(np.float32)
                          for i, g in r.groupby("video_id")}

    def __len__(self):
        return len(self.imagenes)

    def __getitem__(self, i):
        pos = self._pos.get(int(i), np.zeros((0, 3), np.float32))
        geo = self.muestras.iloc[i] if self.cfg_datos.canal_distancia_espejo else None
        refl = None if self._refl is None else self._refl.get(int(i), np.zeros((0, 2), np.float32))
        return _item(np.asarray(self.imagenes[i]), pos, i, self.cfg_datos, self.cfg_sim, geo, refl)
