"""
Visualizaciones 3D interactivas (Plotly) del tracking 3D. SOLO dibuja: las pistas
son las que escribe localizacion/infer_tracking_p3.py (tracks_<m>.csv y
detecciones_<m>.csv, enlazadas con localizacion/tracking_3d.py); aqui no hay
ninguna logica de enlace ni se usa GT.

Figuras (funciones reutilizables desde el notebook):
    trayectorias_3d    una traza por track_id (color fijo por pista), inicio (rombo) y fin
                       (cuadrado) destacados, ejes en um, hover con track_id, frame, x_um,
                       y_um, z_um, conf y modelo; la leyenda activa o desactiva cada pista
    comparacion        A45 y P3 fijo lado a lado, con los mismos ejes; las pistas de P3 toman
                       el color de la pista de A45 con la que comparten mas cuadros (posicion
                       lateral a <= 1 px; P3 solo cambia z), sin GT
    visor_temporal     deslizador de cuadro: imagen [e-], todas las detecciones del cuadro (x
                       gris), las enlazadas con su track_id, pistas acumuladas hasta el cuadro
                       en 2D y su reconstruccion 3D acumulada
    single_3d          modo single (--modo-tracking single): la UNICA trayectoria de cada modelo
                       (A45, P3 fijo), cortada en los cuadros sin posicion aceptada (huecos), mas
                       una referencia opcional (p. ej. el par clasico de Yeast6_1, que no es GT);
                       hover con frame, posterior y conf. Para el visor temporal del modo single
                       sirve visor_temporal con las detecciones aceptadas como tracks (track_id
                       unico) y todas las del modelo como detecciones (las descartadas en gris)

Exportacion: HTML con include_plotlyjs="directory" (un plotly.min.js compartido en la
misma carpeta: abrir los HTML con la carpeta completa, sin internet).

    PY=~/miniforge3/envs/tesis/bin/python
    $PY figuras/tracking_interactivo.py --tracking localizacion/datos/tracking_p3/demo/salida \\
        --tif localizacion/datos/tracking_p3/demo/secuencia_demo.tif --nombre demo_simulada
    -> figuras/tracking_interactivo/<nombre>_trayectorias_3d_{p3,a45}.html,
       <nombre>_comparacion_a45_p3.html, <nombre>_visor_{p3,a45}.html
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = Path(__file__).resolve().parent / "tracking_interactivo"
ETIQUETA = {"p3": "P3 fijo", "a45": "A45", "p3_fijo": "P3 fijo"}
_TAB20 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
          "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]
HOVER = ("<b>%{customdata[3]}</b> · pista %{customdata[0]}<br>frame %{customdata[1]}<br>x = %{x:.3f} µm<br>"
         "y = %{y:.3f} µm<br>z = %{z:.3f} µm<br>conf = %{customdata[2]:.2f}<extra></extra>")


def colores(tracks):
    """{track_id: color}: tab20 en el orden de los ids (el mismo que las figuras estaticas del notebook)."""
    return {int(k): _TAB20[i % 20] for i, k in enumerate(np.sort(tracks.track_id.unique()))}


def colores_alineados(ref, otro, col_ref, r_px=1.0):
    """{track_id de otro: color}: el de la pista de ref con la que comparte mas cuadros con la deteccion a <= r_px
    (lateral); las que no comparten ninguno toman colores de la paleta sin usar. No usa GT."""
    m = otro[["track_id", "frame", "x_px", "y_px"]].merge(ref[["track_id", "frame", "x_px", "y_px"]], on="frame",
                                                          suffixes=("", "_ref"))
    m = m[np.hypot(m.x_px - m.x_px_ref, m.y_px - m.y_px_ref) <= r_px]
    pares = m.groupby(["track_id", "track_id_ref"]).size().reset_index(name="n").sort_values("n", ascending=False)
    out, usados = {}, set()
    for _, r in pares.iterrows():                        # asignacion voraz por cuadros compartidos, sin repetir pista de ref
        if int(r.track_id) in out or int(r.track_id_ref) in usados:
            continue
        out[int(r.track_id)] = col_ref[int(r.track_id_ref)]
        usados.add(int(r.track_id_ref))
    libres = [c for c in _TAB20 if c not in set(out.values())] or _TAB20
    for i, k in enumerate(k for k in np.sort(otro.track_id.unique()) if int(k) not in out):
        out[int(k)] = libres[i % len(libres)]
    return out


def _custom(s):
    return np.c_[s.track_id.astype(int), s.frame.astype(int), s.conf.astype(float),
                 s.modelo.map(lambda m: ETIQUETA.get(m, m))].astype(object)


def _trazas_pista(s, color, grupo, nombre, mostrar_leyenda=True, ancho=4):
    s = s.sort_values("frame")
    cd = _custom(s)
    linea = go.Scatter3d(x=s.x_um, y=s.y_um, z=s.z_um, mode="lines+markers", name=nombre, legendgroup=grupo,
                         showlegend=mostrar_leyenda, line=dict(color=color, width=ancho), marker=dict(size=2.5, color=color),
                         customdata=cd, hovertemplate=HOVER)
    ini = go.Scatter3d(x=s.x_um.iloc[:1], y=s.y_um.iloc[:1], z=s.z_um.iloc[:1], mode="markers", legendgroup=grupo,
                       showlegend=False, marker=dict(size=6, color=color, symbol="diamond", line=dict(color="black", width=1)),
                       customdata=cd[:1], hovertemplate="inicio · " + HOVER)
    fin = go.Scatter3d(x=s.x_um.iloc[-1:], y=s.y_um.iloc[-1:], z=s.z_um.iloc[-1:], mode="markers", legendgroup=grupo,
                       showlegend=False, marker=dict(size=6, color=color, symbol="square", line=dict(color="black", width=1)),
                       customdata=cd[-1:], hovertemplate="fin · " + HOVER)
    return [linea, ini, fin]


def _rangos(*tablas, margen=0.1):
    t = pd.concat(tablas)
    out = {}
    for c in ("x_um", "y_um", "z_um"):
        lo, hi = float(t[c].min()), float(t[c].max())
        d = max(hi - lo, 0.2) * margen
        out[c] = [lo - d, hi + d]
    return out


def _escena(rangos):
    return dict(xaxis=dict(title="x [µm]", range=rangos["x_um"]), yaxis=dict(title="y [µm]", range=rangos["y_um"]),
                zaxis=dict(title="z [µm] (+z hacia el objetivo)", range=rangos["z_um"]), aspectmode="data")


def trayectorias_3d(tracks, titulo="", col=None):
    """Figura 3D de las pistas (tracks_<m>.csv) con una traza por track_id."""
    col = col or colores(tracks)
    fig = go.Figure()
    for k, s in tracks.groupby("track_id"):
        for tr in _trazas_pista(s, col[int(k)], f"t{k}", f"pista {k} ({len(s)} pts)"):
            fig.add_trace(tr)
    fig.update_layout(title=titulo, scene=_escena(_rangos(tracks)), height=650, legend=dict(title="clic: mostrar / ocultar"),
                      margin=dict(l=0, r=0, t=50, b=0))
    return fig


def comparacion(tr_a45, tr_p3, titulo=""):
    """A45 y P3 fijo lado a lado (mismo tracker y parametros), colores de P3 alineados con A45 sin GT."""
    col_a = colores(tr_a45)
    col_p = colores_alineados(tr_a45, tr_p3, col_a)
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=(f"A45 + tracking ({tr_a45.track_id.nunique()} pistas)",
                                        f"P3 fijo + tracking ({tr_p3.track_id.nunique()} pistas)"), horizontal_spacing=0.02)
    for c, (tr, col, m) in enumerate(((tr_a45, col_a, "A45"), (tr_p3, col_p, "P3 fijo")), start=1):
        for k, s in tr.groupby("track_id"):
            for t in _trazas_pista(s, col[int(k)], f"{m}:{k}", f"{m} · pista {k}"):
                fig.add_trace(t, row=1, col=c)
    r = _rangos(tr_a45, tr_p3)
    fig.update_layout(title=titulo, scene=_escena(r), scene2=_escena(r), height=620, margin=dict(l=0, r=0, t=70, b=0),
                      legend=dict(title="clic: mostrar / ocultar", font=dict(size=9)))
    return fig


def visor_temporal(imagenes, tracks, detecciones=None, titulo="", col=None, pixel_nm=None, dt_s=None, cola=None):
    """Deslizador de cuadro. imagenes (T, H, W) (e- o ADU); tracks con frame, track_id, x_px, y_px, x_um, y_um, z_um;
    detecciones (opcional): todas las del modelo (frame, x_px, y_px), enlazadas o no. cola = cuadros de pista
    acumulada a mostrar (None = desde el inicio)."""
    imgs = np.asarray(imagenes, float)
    T, H, W = imgs.shape
    col = col or colores(tracks)
    ids = [int(k) for k in np.sort(tracks.track_id.unique())]
    por_pista = {k: s.sort_values("frame") for k, s in tracks.groupby("track_id")}
    vmax = float(np.percentile(imgs, 99.8))
    vmin = float(np.percentile(imgs, 0.5))
    r = _rangos(tracks)

    def desde(t):
        return -1 if cola is None else t - cola

    def trazas(t):
        tz = [go.Heatmap(z=np.round(imgs[t]).astype(int), colorscale="gray", zmin=vmin, zmax=vmax, showscale=False,
                         hovertemplate="x %{x} px, y %{y} px<br>%{z}<extra></extra>")]
        d = detecciones[detecciones.frame == t] if detecciones is not None else tracks.iloc[:0]
        tz.append(go.Scatter(x=d.x_px, y=d.y_px, mode="markers", marker=dict(symbol="x", size=7, color="#bbbbbb"),
                             name="detecciones del cuadro", hoverinfo="skip", showlegend=False))
        a = tracks[tracks.frame == t]
        tz.append(go.Scatter(x=a.x_px, y=a.y_px, mode="markers+text", text=a.track_id.astype(int).astype(str),
                             textposition="top right", textfont=dict(color=[col[int(k)] for k in a.track_id], size=12),
                             marker=dict(size=9, color=[col[int(k)] for k in a.track_id], line=dict(color="black", width=1)),
                             customdata=np.c_[a.z_um, a.conf], showlegend=False,
                             hovertemplate="pista %{text}<br>x %{x:.1f} px, y %{y:.1f} px<br>z %{customdata[0]:.3f} µm"
                                           "<br>conf %{customdata[1]:.2f}<extra></extra>"))
        for k in ids:                                      # pistas acumuladas en 2D
            s = por_pista[k]
            s = s[(s.frame <= t) & (s.frame > desde(t))]
            tz.append(go.Scatter(x=s.x_px, y=s.y_px, mode="lines", line=dict(color=col[k], width=1.5), hoverinfo="skip",
                                 showlegend=False))
        for k in ids:                                      # reconstruccion 3D acumulada
            s = por_pista[k]
            s = s[(s.frame <= t) & (s.frame > desde(t))]
            tz.append(go.Scatter3d(x=s.x_um, y=s.y_um, z=s.z_um, mode="lines", line=dict(color=col[k], width=4),
                                   name=f"pista {k}", hoverinfo="skip", showlegend=False))
        tz.append(go.Scatter3d(x=a.x_um, y=a.y_um, z=a.z_um, mode="markers", text=a.track_id.astype(int).astype(str),
                               marker=dict(size=5, color=[col[int(k)] for k in a.track_id], line=dict(color="black", width=1)),
                               showlegend=False, hovertemplate="pista %{text}<br>z %{z:.3f} µm<extra></extra>"))
        return tz

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "xy"}, {"type": "scene"}]], column_widths=[0.45, 0.55],
                        subplot_titles=("imagen, detecciones (x) y pistas hasta el cuadro", "reconstrucción 3D acumulada [µm]"))
    t0 = trazas(0)
    n2d = 3 + len(ids)
    for i, tz in enumerate(t0):
        fig.add_trace(tz, row=1, col=1 if i < n2d else 2)
    etiqueta = (lambda t: f"{t * dt_s:.1f} s") if dt_s else (lambda t: str(t))
    fig.frames = [go.Frame(data=trazas(t), traces=list(range(len(t0))), name=str(t)) for t in range(T)]
    pasos = [dict(method="animate", label=etiqueta(t), args=[[str(t)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                             transition=dict(duration=0))]) for t in range(T)]
    fig.update_layout(title=titulo, height=600, showlegend=False, margin=dict(l=10, r=10, t=70, b=10),
                      sliders=[dict(steps=pasos, currentvalue=dict(prefix=("t = " if dt_s else "cuadro ")), pad=dict(t=40))],
                      updatemenus=[dict(type="buttons", x=0.0, y=-0.12, showactive=False, buttons=[
                          dict(label="▶", method="animate", args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True)]),
                          dict(label="❚❚", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0))])])],
                      scene=_escena(r))
    fig.update_xaxes(range=[-0.5, W - 0.5], title="x [px]", row=1, col=1)
    fig.update_yaxes(range=[H - 0.5, -0.5], title="y [px]", scaleanchor="x", row=1, col=1)
    return fig


def _con_huecos(s):
    """Filas de s ordenadas por frame con una fila NaN entre cuadros no consecutivos (la linea se corta)."""
    s = s.sort_values("frame").reset_index(drop=True)
    if len(s) < 2:
        return s
    corte = np.flatnonzero(np.diff(s.frame.to_numpy()) > 1)
    if not len(corte):
        return s
    nan = pd.DataFrame({c: [np.nan] * len(corte) for c in s.columns}, index=corte + 0.5)
    return pd.concat([s, nan]).sort_index().reset_index(drop=True)


COLOR_SINGLE = {"a45": "#1f77b4", "p3": "#2ca02c", "p3_fijo": "#2ca02c"}


def single_3d(tracks, referencia=None, titulo="", nombre_ref="referencia"):
    """Trayectoria unica del modo single por modelo. tracks: {m: tracks_<m>.csv} (track_id unico) con
    posterior opcional; referencia: DataFrame con frame, x_um, y_um, z_um (no es GT). Las lineas se cortan
    en los huecos (cuadros sin posicion aceptada)."""
    fig = go.Figure()
    tablas = []
    for m, tr in tracks.items():
        if not len(tr):
            continue
        s = _con_huecos(tr.assign(post=tr["posterior"] if "posterior" in tr else np.nan))
        cd = np.c_[s.frame, s.post, s.conf]
        n_h = int((np.diff(np.sort(tr.frame.to_numpy())) - 1).clip(0).sum())
        fig.add_trace(go.Scatter3d(x=s.x_um, y=s.y_um, z=s.z_um, mode="lines+markers", connectgaps=False,
                                   name=f"{ETIQUETA.get(m, m)} + single ({len(tr)} cuadros, {n_h} en huecos internos)",
                                   line=dict(color=COLOR_SINGLE.get(m, "#d62728"), width=4),
                                   marker=dict(size=2.5, color=COLOR_SINGLE.get(m, "#d62728")), customdata=cd,
                                   hovertemplate=f"<b>{ETIQUETA.get(m, m)}</b> · single<br>frame %{{customdata[0]:.0f}}<br>"
                                                 "x = %{x:.3f} µm<br>y = %{y:.3f} µm<br>z = %{z:.3f} µm<br>"
                                                 "posterior = %{customdata[1]:.2f}<br>conf = %{customdata[2]:.2f}<extra></extra>"))
        tablas.append(tr)
    if referencia is not None and len(referencia):
        r = _con_huecos(referencia)
        fig.add_trace(go.Scatter3d(x=r.x_um, y=r.y_um, z=r.z_um, mode="lines", connectgaps=False, name=nombre_ref,
                                   line=dict(color="black", width=2, dash="dash"), customdata=np.c_[r.frame],
                                   hovertemplate=f"{nombre_ref}<br>frame %{{customdata[0]:.0f}}<br>z = %{{z:.3f}} µm<extra></extra>"))
        tablas.append(referencia)
    fig.update_layout(title=titulo, scene=_escena(_rangos(*tablas)), height=650, legend=dict(title="clic: mostrar / ocultar"),
                      margin=dict(l=0, r=0, t=50, b=0))
    return fig


def guardar_html(fig, ruta):
    """HTML con plotly.min.js compartido en la misma carpeta (sin internet)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(ruta, include_plotlyjs="directory", full_html=True, auto_play=False)
    return ruta


def leer_tracking(carpeta, modelos=("a45", "p3"), secuencia=None):
    """tracks y detecciones de una salida de infer_tracking_p3.py (opcionalmente de una secuencia)."""
    carpeta = Path(carpeta)
    out = {}
    for m in modelos:
        ruta = carpeta / f"tracks_{m}.csv"
        if not ruta.exists():
            continue
        tr, de = pd.read_csv(ruta), pd.read_csv(carpeta / f"detecciones_{m}.csv")
        if secuencia is not None:
            tr, de = tr[tr.secuencia == secuencia], de[de.secuencia == secuencia]
        out[m] = (tr.reset_index(drop=True), de.reset_index(drop=True))
    return out


def imagenes_e(tif, config=None):
    """Imagenes del TIFF en e- con la camara del config.json junto al TIFF (o el dado); en ADU si no hay."""
    import sys
    import tifffile
    imgs = np.asarray(tifffile.imread(tif), float)
    config = Path(config) if config else Path(tif).parent / "config.json"
    if not config.exists():
        return imgs, "ADU"
    sys.path.insert(0, str(RAIZ / "localizacion"))
    from data.simulacion import sim
    return sim.adu_a_electrones(imgs, sim.cargar_config(config)), "e-"


def exportar(carpeta_tracking, tif, nombre, salida=SALIDA, config=None, secuencia=None, dt_s=None):
    """Las tres figuras de una salida de infer_tracking_p3.py -> HTML en salida. Devuelve {clave: ruta}."""
    T = leer_tracking(carpeta_tracking, secuencia=secuencia)
    imgs, unidad = imagenes_e(tif, config)
    rutas = {}
    for m, (tr, de) in T.items():
        et = ETIQUETA[m]
        rutas[f"trayectorias_{m}"] = guardar_html(trayectorias_3d(tr, f"{nombre}: pistas 3D de {et} + tracking"),
                                                  Path(salida) / f"{nombre}_trayectorias_3d_{m}.html")
        rutas[f"visor_{m}"] = guardar_html(visor_temporal(imgs, tr, de, f"{nombre}: visor temporal, {et} + tracking "
                                                          f"(imagen en {unidad})", dt_s=dt_s),
                                           Path(salida) / f"{nombre}_visor_{m}.html")
    if {"a45", "p3"} <= set(T):
        rutas["comparacion"] = guardar_html(comparacion(T["a45"][0], T["p3"][0], f"{nombre}: A45 frente a P3 fijo, mismo tracker"),
                                            Path(salida) / f"{nombre}_comparacion_a45_p3.html")
    return rutas


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--tracking", required=True, help="carpeta de salida de infer_tracking_p3.py")
    p.add_argument("--tif", required=True, help="la secuencia (TIFF multipagina) que se enlazo")
    p.add_argument("--nombre", required=True)
    p.add_argument("--config", default=None, help="config.json con la camara (por defecto el junto al TIFF)")
    p.add_argument("--secuencia", default=None)
    p.add_argument("--dt-s", type=float, default=None)
    p.add_argument("--salida", default=str(SALIDA))
    a = p.parse_args()
    for k, r in exportar(a.tracking, a.tif, a.nombre, a.salida, a.config, a.secuencia, a.dt_s).items():
        print(f"{k}: {r} ({r.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
