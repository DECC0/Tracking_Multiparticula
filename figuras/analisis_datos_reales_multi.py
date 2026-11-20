"""
Analisis de varias particulas y varios archivos de datos reales con espejo
(continuacion de figuras/analisis_datos_reales.py, cuyas funciones reutiliza).

Lee los .tif de Micro-Manager pagina a pagina (nunca el stack entero), corta
las dos mitades, detecta y enlaza puntos por cuadro en cada canal y guarda las
pistas en un cache .npz. Sobre las pistas:
  1. empareja la misma particula entre canales y ajusta la transformacion
     izq -> der con todas (bootstrap por particulas);
  2. en cada canal busca pares real/reflejo (segmento estable y orientado como
     el del espejo, intensidades correlacionadas en el tiempo);
  3. por par: beta por el acople perpendicular (variable instrumental con el
     real del otro canal) y ratio reflejo/real robusto al fotoblanqueo y al
     fondo de la franja (regresion con ordenada).

Uso:
    $PY figuras/analisis_datos_reales_multi.py pistas ARCHIVO.tif [...] --cache DIR
"""

import argparse
import os
import sys

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analisis_datos_reales as adr   # noqa: E402

PIXEL_NM = adr.PIXEL_NM


# ---------------------------------------------------------------- lectura por paginas

def paginas(ruta):
    """(TiffFile abierto, n de paginas, (H, W), metadatos del primer cuadro)."""
    t = tifffile.TiffFile(ruta)
    md = t.pages[0].tags.get("MicroManagerMetadata")
    md = md.value if md is not None else {}
    info = {k: md.get(k) for k in ("Exposure-ms", "ROI", "FrameIndex", "ElapsedTime-ms", "Camera")}
    return t, len(t.pages), t.pages[0].shape, info


def media_por_paginas(t, n, paso=1):
    suma = None
    k = 0
    for i in range(0, n, paso):
        a = t.pages[i].asarray().astype(np.float64)
        suma = a if suma is None else suma + a
        k += 1
    return suma / k


# ---------------------------------------------------------------- pistas

def enlazar_largo(dets, salto_max=adr.SALTO_MAX, hueco=3, min_cuadros=50):
    """Como adr.enlazar pero con largo minimo absoluto (particulas que entran,
    salen o parpadean)."""
    pistas, activas = [], []
    for t, dt in enumerate(dets):
        activas = [p for p in activas if t - max(p) <= hueco]
        usados = set()
        if activas and dt:
            a = np.array([p[max(p)][:2] for p in activas])
            b = np.array([d[:2] for d in dt])
            c = np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1))
            fi, co = linear_sum_assignment(c)
            for i, j in zip(fi, co):
                if c[i, j] <= salto_max * (t - max(activas[i])):
                    activas[i][t] = dt[j]
                    usados.add(j)
        for j, d in enumerate(dt):
            if j not in usados:
                p = {t: d}
                pistas.append(p)
                activas.append(p)
    return [p for p in pistas if len(p) >= min_cuadros]


def pistas_archivo(ruta, cache):
    """Detecta y enlaza en los dos canales; guarda/lee <cache>/<base>_pistas.npz
    con arrays (n_pistas, T, 3) [x, y, senal] por canal (NaN sin deteccion)."""
    base = os.path.basename(ruta).split(".")[0]
    dest = os.path.join(cache, f"{base}_pistas.npz")
    if os.path.exists(dest):
        return dict(np.load(dest, allow_pickle=True))
    t, n, (H, W), info = paginas(ruta)
    media = media_por_paginas(t, n)
    c = adr.buscar_corte(media)
    corte = c["corte"]
    aps = [c["ap_izq"], c["ap_der"]]
    dets = [[], []]
    fondo = np.zeros(n)
    for i in range(n):
        a = t.pages[i].asarray().astype(np.float32)
        fondo[i] = np.median(a)
        for k, sl in enumerate((slice(0, corte), slice(corte, W))):
            dets[k].append(adr.detectar(a[:, sl], aps[k]))
        if i % 200 == 0:
            print(f"  {base}: cuadro {i}/{n}, detecciones {len(dets[0][-1])} + {len(dets[1][-1])}", flush=True)
    t.close()
    out = dict(corte=corte, media=media.astype(np.float32), ap_izq=aps[0], ap_der=aps[1], fondo=fondo,
               info=np.array(repr(info)), T=n)
    for k in (0, 1):
        pk = enlazar_largo(dets[k])
        arr = np.full((len(pk), n, 3), np.nan, np.float32)
        for j, p in enumerate(pk):
            for tt, d in p.items():
                arr[j, tt] = d
        out[f"pistas_{adr.NOMBRES[k]}"] = arr
        out[f"ndet_{adr.NOMBRES[k]}"] = np.array([len(d) for d in dets[k]])
    np.savez_compressed(dest, **out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pistas", help="detecta y enlaza (con cache)")
    p1.add_argument("tifs", nargs="+")
    p1.add_argument("--cache", required=True)
    args = ap.parse_args()
    if args.cmd == "pistas":
        os.makedirs(args.cache, exist_ok=True)
        for r in args.tifs:
            d = pistas_archivo(r, args.cache)
            print(f"{os.path.basename(r)}: T {int(d['T'])}, corte {int(d['corte'])}, pistas izq "
                  f"{len(d['pistas_izq'])}, der {len(d['pistas_der'])}")


if __name__ == "__main__":
    main()
