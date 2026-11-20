"""
Perdidas sobre la salida volumetrica (B, Nz, s H, s W). Cada termino es una
funcion f(pred, target, escala, cfg_perdida) -> escalar, registrada en
TERMINOS con @termino; la perdida total es la suma pesada de los terminos de
cfg_perdida.terminos. Agregar o cambiar un termino = registrarlo y nombrarlo
en el YAML.

    mse  : MSE entre la salida y el target gaussiano
    dice : 1 - Dice suave entre salida y target normalizados por escala (el
           termino de solapamiento de DeepSTORM3D), por muestra y promediado:
           una imagen sin emisores predicha vacia da 0

P2 (modelo.cabeza_reflejos): con el mapa de reflejos y su target, total =
sum terminos(volumen) + peso_reflejos * sum terminos_reflejos(mapa), con los
mismos terminos registrados. Los valores devueltos agregan "reales" (la parte
del volumen), "reflejos" (la del mapa, sin peso) y "refl_<termino>".
"""
import torch.nn as nn
import torch.nn.functional as F

TERMINOS = {}


def termino(nombre):
    def registrar(f):
        TERMINOS[nombre] = f
        return f
    return registrar


@termino("mse")
def mse(pred, target, escala, cfg):
    return F.mse_loss(pred, target)


@termino("dice")
def dice(pred, target, escala, cfg):
    p, t = (pred / escala).flatten(1), (target / escala).flatten(1)
    inter = (p * t).sum(1)
    suma = (p * p).sum(1) + (t * t).sum(1)
    return (1 - (2 * inter + cfg.suavizado_dice) / (suma + cfg.suavizado_dice)).mean()


class Perdida(nn.Module):
    """Suma pesada de terminos; devuelve (total, {termino: valor sin gradiente})."""

    def __init__(self, cfg_perdida, escala):
        super().__init__()
        desconocidos = (set(cfg_perdida.terminos) | set(cfg_perdida.terminos_reflejos)) - set(TERMINOS)
        if desconocidos:
            raise ValueError(f"terminos de perdida desconocidos: {sorted(desconocidos)} "
                             f"(disponibles: {sorted(TERMINOS)})")
        self.cfg, self.escala = cfg_perdida, float(escala)

    def forward(self, pred, target, pred_refl=None, target_refl=None):
        pred, target = pred.float(), target.float()             # en float32 aunque la red corra con AMP
        valores = {n: TERMINOS[n](pred, target, self.escala, self.cfg) for n in self.cfg.terminos}
        total = sum(w * valores[n] for n, w in self.cfg.terminos.items())
        if pred_refl is None:
            return total, {n: v.detach() for n, v in valores.items()}
        pr, tr = pred_refl.float(), target_refl.float()
        v_refl = {n: TERMINOS[n](pr, tr, self.escala, self.cfg) for n in self.cfg.terminos_reflejos}
        reflejos = sum(w * v_refl[n] for n, w in self.cfg.terminos_reflejos.items())
        salida = {n: v.detach() for n, v in valores.items()}
        salida.update({f"refl_{n}": v.detach() for n, v in v_refl.items()})
        salida.update(reales=total.detach(), reflejos=reflejos.detach())
        return total + self.cfg.peso_reflejos * reflejos, salida
