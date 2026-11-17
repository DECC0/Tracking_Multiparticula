"""
Prepara notebooks/datos/: el subconjunto pequeno de datos no versionados que usa
resumen_asesor.ipynb, para que el notebook corra en un clon limpio. Lee las
cachés de localizacion/datos/ (no versionadas) y escribe CSV y JSON chicos.

    yeast6_1_media_ventana.csv   media de los cuadros 0-9 en la ventana de 96 px de la red
                                 (localizacion/datos/yeast6_1/media_ventana.npy, ADU)
    yeast6_1_clasico.csv         par clasico real / reflejo de los cuadros 0-9 (clasico.csv)
    yeast6_1_geometria.json      origen de la ventana y tamano de pixel (geometria.json)
    triangulacion_ejemplo.csv    los puntos de la pista graficada (puntos.csv de tracking_3d)
    triangulacion_ejemplo.json   como se eligio: la pista con D = 0.2 cuya mejora de RMSE z
                                 (red -> triangulada, beta verdadero, cuadros bien emparejados)
                                 esta mas cerca de la mediana de todas las pistas emparejadas
    pistas_video108.csv          el video 108 (muestra base 8, D = 0.2) vuelto a enlazar con el
                                 LAP de tracking_3d (costo normalizado 2 sigma^2 + 2 D dt, huecos
                                 <= 10, umbral 0.4, pistas >= 8), con la particula GT mayoritaria
    gt_video108.csv              GT evaluable del mismo video
    video108.json                parametros del reenlace (D, pixel, costo, huecos, umbral, largo, sigmas)

Uso:
    ~/miniforge3/envs/tesis/bin/python notebooks/preparar_datos.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "notebooks" / "datos"
CACHE_Y = RAIZ / "localizacion" / "datos" / "yeast6_1"
sys.path.insert(0, str(RAIZ / "figuras"))
import tracking_3d as t3  # noqa: E402  (inserta localizacion/ y tracking/ en sys.path)

VIDEO = 108                 # muestra base 8 con D = 0.2 (la del ejemplo de tracking_base)
MIN_TRI = 10                # cuadros bien emparejados minimos para que una pista cuente como emparejada


def yeast():
    img = np.load(CACHE_Y / "media_ventana.npy")
    pd.DataFrame(img).to_csv(SALIDA / "yeast6_1_media_ventana.csv", index=False, float_format="%.2f")
    pd.read_csv(CACHE_Y / "clasico.csv").iloc[:10].to_csv(SALIDA / "yeast6_1_clasico.csv", index=False)
    g = json.loads((CACHE_Y / "geometria.json").read_text())
    (SALIDA / "yeast6_1_geometria.json").write_text(json.dumps(
        {k: g[k] for k in ("px", "ventana_x0", "ventana_y0", "ventana")}, indent=1))


def triangulacion():
    """Mejora por pista = RMSE z de la red - RMSE z triangulada (beta verdadero) en los cuadros bien emparejados (el
    reflejo usado es el de la misma particula), como la tabla de pares correctos del notebook. Tambien se da la
    mediana contando todos los cuadros triangulados, con los mal emparejados."""
    p = pd.read_csv(t3.CRUDOS / "puntos.csv")
    filas = []
    for (v, k), g in p.groupby(["video_id", "pista"]):
        tri = g.e_tri_verdadero.notna()
        ok = tri & (g.par_correcto_verdadero == 1)
        if ok.sum() < MIN_TRI:
            continue
        rmse = lambda e, m: float(np.sqrt(np.mean(e[m] ** 2)))  # noqa: E731
        filas.append(dict(video_id=v, pista=k, D_um2_s=g.D_um2_s.iat[0], cuadros_correctos=int(ok.sum()),
                          cuadros_tri=int(tri.sum()), rmse_red=rmse(g.e_red, ok), rmse_tri=rmse(g.e_tri_verdadero, ok),
                          mejora=rmse(g.e_red, ok) - rmse(g.e_tri_verdadero, ok),
                          mejora_todos=rmse(g.e_red, tri) - rmse(g.e_tri_verdadero, tri)))
    t = pd.DataFrame(filas)
    mediana = float(t.mejora.median())
    c = t[t.D_um2_s == 0.2].copy()
    c["dist"] = (c.mejora - mediana).abs()
    e = c.sort_values("dist").iloc[0]
    sel = p[(p.video_id == e.video_id) & (p.pista == e.pista)].sort_values("frame")
    sel[["video_id", "frame", "particle_id", "pista", "z_gt", "e_red", "e_tri_verdadero", "par_correcto_verdadero",
         "D_um2_s"]].to_csv(SALIDA / "triangulacion_ejemplo.csv", index=False)
    info = dict(criterio="pista con D = 0.2 cuya mejora de RMSE z (red - triangulada, beta verdadero, cuadros bien "
                         "emparejados) esta mas cerca de la mediana de todas las pistas emparejadas (>= %d cuadros bien "
                         "emparejados, todos los D)" % MIN_TRI,
                pistas_emparejadas=len(t), mediana_mejora_nm=mediana,
                p25_mejora_nm=float(t.mejora.quantile(0.25)), p75_mejora_nm=float(t.mejora.quantile(0.75)),
                mediana_mejora_todos_los_cuadros_nm=float(t.mejora_todos.median()),
                p25_mejora_todos_los_cuadros_nm=float(t.mejora_todos.quantile(0.25)),
                video_id=int(e.video_id), pista=int(e.pista), cuadros_correctos=int(e.cuadros_correctos),
                cuadros_tri=int(e.cuadros_tri), rmse_red_nm=float(e.rmse_red), rmse_tri_nm=float(e.rmse_tri),
                mejora_nm=float(e.mejora))
    (SALIDA / "triangulacion_ejemplo.json").write_text(json.dumps(info, indent=1))
    return info


def reenlazar():
    _, gt, m, px = t3.cargar()
    mejor = pd.read_csv(t3.SALIDA / "tracking_3d_enlace_mejor.csv").iloc[0]
    sig = pd.read_csv(t3.SALIDA / "tracking_3d_enlace_sigmas.csv").set_index("umbral").loc[
        float(mejor.umbral), ["sigma_x", "sigma_y", "sigma_z"]].to_numpy(float)
    det = t3.detecciones(float(mejor.umbral))
    det = det[det.video_id == VIDEO].reset_index(drop=True)
    gt_v = gt[gt.video_id == VIDEO]
    D = float(m.loc[VIDEO, "D_um2_s"])
    pista = t3.enlazar_cfg(det, mejor.costo, int(mejor.hueco), D, sig, px)
    keep = t3.tb_enlace.filtrar_cortas(pista, int(mejor.largo))
    det, pista = det[keep].reset_index(drop=True), t3.tb_enlace._renumerar(pista[keep])
    pid = t3.asociar_gt(det, gt_v, "x_px", "y_px", t3.R_XY, px)
    may = t3.mayoria(pista, pid)
    det = det.assign(pista=pista, particula_mayoritaria=[may[int(k)] for k in pista])
    det[["video_id", "frame", "x_px", "y_px", "z_nm", "conf", "pista", "particula_mayoritaria"]].to_csv(
        SALIDA / "pistas_video108.csv", index=False)
    gt_v[["video_id", "frame", "particle_id", "x_px", "y_px", "z_nm"]].to_csv(SALIDA / "gt_video108.csv", index=False)
    (SALIDA / "video108.json").write_text(json.dumps(dict(video_id=VIDEO, D_um2_s=D, px_nm=px, costo=mejor.costo,
                                                          hueco=int(mejor.hueco), umbral=float(mejor.umbral),
                                                          largo=int(mejor.largo), sigma_nm=sig.tolist()), indent=1))
    # control: tracking_3d dio 9 pistas para este video (filas.csv, z = red)
    filas = pd.read_csv(t3.CRUDOS / "filas.csv")
    ref = int(filas[(filas.video_id == VIDEO) & (filas.z == "red")].n_pistas_est.iat[0])
    return dict(pistas=int(len(np.unique(pista))), pistas_tracking_3d=ref, px=px, D=D)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    yeast()
    print("triangulacion:", triangulacion())
    print("reenlace:", reenlazar())
    for f in sorted(SALIDA.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
