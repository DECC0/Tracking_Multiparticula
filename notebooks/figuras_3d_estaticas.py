"""
Versiones estáticas (matplotlib, PNG 300 dpi) de las dos trayectorias 3D de resumen_asesor.ipynb, para la tesis.
Lee solo notebooks/datos/ (ver preparar_datos.py) y escribe en notebooks/figuras/:

    fig_trayectorias_3d_simulacion.png   video 108 (D = 0.2): tres partículas, verdadera (línea) frente a estimada
                                         (rellenos: z triangulada; huecos: z de la red)
    fig_trayectoria_3d_yeast6_1.png      Yeast6_1: pipeline (x, y de la red, z triangulada con 45°) coloreado por
                                         tiempo (claro al inicio, oscuro al final) frente a la referencia clásica, con los
                                         cuadros atípicos en x, y y el inicio y el fin marcados

Uso:
    ~/miniforge3/envs/tesis/bin/python notebooks/figuras_3d_estaticas.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

AQUI = Path(__file__).resolve().parent
DATOS, SALIDA = AQUI / "datos", AQUI / "figuras"
AZUL, NARANJA, VERDE, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.frameon": False})
CMAP_T = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 256)))   # tiempo: claro (inicio) -> oscuro (fin)
DT_S = 0.1                                                                   # s por cuadro (10 Hz)


def caja_3d(ax, P, margen=0.08):
    """Misma escala en µm en los tres ejes (set_box_aspect con los rangos de los datos)."""
    lo, hi = np.nanmin(P, 0), np.nanmax(P, 0)
    m = margen * (hi - lo).max()
    lo, hi = lo - m, hi + m
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    for eje in (ax.xaxis, ax.yaxis, ax.zaxis):
        eje.set_major_locator(plt.MaxNLocator(5))
    return lo, hi


def sombras(ax, X, Y, Z, lo, hi, **kw):
    """Proyecciones en el piso (z mínimo), la pared y máxima y la pared x mínima."""
    ax.plot(X, Y, np.full_like(X, lo[2]), **kw)
    ax.plot(X, np.full_like(Y, hi[1]), Z, **kw)
    ax.plot(np.full_like(X, lo[0]), Y, Z, **kw)


def simulacion():
    gt = pd.read_csv(DATOS / "gt_video108.csv")
    pi = pd.read_csv(DATOS / "pistas_video108.csv")
    px = json.loads((DATOS / "video108.json").read_text())["px_nm"] / 1000
    pids = sorted(pi.particula_mayoritaria[pi.particula_mayoritaria >= 0].unique())[:3]
    fig = plt.figure(figsize=(7.4, 6.2))
    ax = fig.add_subplot(projection="3d")
    todos = []
    for pid in pids:
        g, e = gt[gt.particle_id == pid], pi[pi.particula_mayoritaria == pid]
        todos += [np.c_[g.x_px * px, g.y_px * px, g.z_nm / 1000],
                  np.c_[e.x_px * px, e.y_px * px, np.where(e.z_tri_nm.notna(), e.z_tri_nm, e.z_nm) / 1000]]
    lo, hi = caja_3d(ax, np.vstack(todos))
    for pid, c in zip(pids, (AZUL, NARANJA, VERDE)):
        g = gt[gt.particle_id == pid].sort_values("frame")
        X, Y, Z = g.x_px.to_numpy() * px, g.y_px.to_numpy() * px, g.z_nm.to_numpy() / 1000
        ax.plot(X, Y, Z, "-", color=c, lw=4, alpha=0.35)
        sombras(ax, X, Y, Z, lo, hi, color=c, lw=0.8, alpha=0.25)
        e = pi[pi.particula_mayoritaria == pid]
        tri = e.z_tri_nm.notna()
        ax.scatter(e.x_px[tri] * px, e.y_px[tri] * px, e.z_tri_nm[tri] / 1000, color=c, s=10, depthshade=False)
        ax.scatter(e.x_px[~tri] * px, e.y_px[~tri] * px, e.z_nm[~tri] / 1000, facecolor="none", edgecolor=c, s=14,
                   depthshade=False)
    ax.plot([], [], "-", color=GRIS, lw=4, alpha=0.35, label="trayectoria verdadera")
    ax.scatter([], [], color=GRIS, s=10, label="estimada, z triangulada")
    ax.scatter([], [], facecolor="none", edgecolor=GRIS, s=14, label="estimada, z de la red")
    ax.view_init(elev=14, azim=-58)
    ax.set_xlabel("x [µm]"); ax.set_ylabel("y [µm]"); ax.set_zlabel("z [µm]")
    ax.legend(loc="upper left", fontsize=8); ax.set_title("Tres partículas en 3D (D = 0.2 µm²/s)")
    fig.savefig(SALIDA / "fig_trayectorias_3d_simulacion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def yeast():
    t = pd.read_csv(DATOS / "yeast6_1_trayectoria.csv")
    px = json.loads((DATOS / "yeast6_1_geometria.json").read_text())["px"] / 1000
    xc, yc = t.x_clasico_px.mean(), t.y_clasico_px.mean()
    ok = t.x_tri_px.notna() & t.z_nm.notna() & ~t.atipico_z.astype(bool)
    q = t[ok]
    P = np.c_[(q.x_tri_px - xc) * px, (q.y_tri_px - yc) * px, q.z_nm / 1000]
    tt = q.frame.to_numpy() * DT_S
    okc = t.z_clasico_nm.notna() & ~t.atipico_z_clasico.astype(bool)
    C = np.c_[(t.x_clasico_px[okc] - xc) * px, (t.y_clasico_px[okc] - yc) * px, t.z_clasico_nm[okc] / 1000]
    fig = plt.figure(figsize=(7.8, 6.6))
    ax = fig.add_subplot(projection="3d")
    lo, hi = caja_3d(ax, np.r_[P, C])
    ax.plot(*C.T, "-", color="#8a8984", lw=0.9, label="referencia clásica")
    lc = Line3DCollection(np.stack([P[:-1], P[1:]], 1), cmap=CMAP_T, lw=2.2)
    lc.set_array(tt[:-1]); lc.set_clim(0, 10)
    ax.add_collection3d(lc)
    sombras(ax, *P.T, lo, hi, color="#8a8984", lw=0.6, alpha=0.3)
    an = q.atipico_xy.astype(bool).to_numpy()
    ax.scatter(*P[an].T, marker="x", color="#d62a4a", s=30, depthshade=False, label="x, y atípico")
    for k, texto in ((0, f"inicio ({tt[0]:.0f} s)"), (-1, f"fin ({tt[-1]:.1f} s)")):
        ax.scatter(*P[k], s=60, color=CMAP_T(tt[k] / 10), edgecolor="#1f1f1d", depthshade=False, zorder=5)
        ax.text(*(P[k] + np.array([0, 0, 0.14])), texto, fontsize=8, ha="center", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.plot([], [], "-", color=CMAP_T(0.6), lw=2.2, label="partícula real, pipeline (color = tiempo)")
    ax.view_init(elev=8, azim=-35)
    ax.set_xlabel("x [µm]"); ax.set_ylabel("y [µm]"); ax.set_zlabel("z [µm] (+ hacia el objetivo)")
    cb = fig.colorbar(lc, ax=ax, orientation="horizontal", shrink=0.45, pad=0.04, aspect=30)
    cb.set_label("tiempo [s]"); cb.set_ticks(range(0, 11, 2))
    ax.legend(loc="upper left", fontsize=8); ax.set_title("Yeast6_1 en 3D (ángulo del espejo 45°)")
    fig.savefig(SALIDA / "fig_trayectoria_3d_yeast6_1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    SALIDA.mkdir(exist_ok=True)
    simulacion()
    yeast()
    for f in sorted(SALIDA.glob("*.png")):
        print(f"{f.relative_to(AQUI.parent)}: {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
