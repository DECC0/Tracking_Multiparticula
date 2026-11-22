# Modo single-object: seguir una estructura luminosa (2026-11-22)

**Pregunta:** ¿se puede seguir una sola estructura luminosa a lo largo del tiempo, aunque produzca varias detecciones cercanas de A45 / P3, sin confundir su centro con una de esas detecciones? Motivación: en Yeast6_1, A45 responde con una detección por mancha compacta de la imagen (`resultados_multideteccion_yeast6_1.md`).

**Sin cambiar la PSF, sin entrenar y sin tocar P3 ni los checkpoints.** Los modos `single` (emisor puntual) y `multi` no cambian.

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
# el modo, sobre una secuencia (con --detecciones-de hace falta --imagenes)
$PY localizacion/infer_tracking_p3.py --detecciones-de localizacion/datos/yeast6_1_p3/salida --modelos p3 a45 \
    --modo-tracking single-object --D-um2-s 0.08 --sigma-loc-nm 15.45 15.71 71.99 --umbral-posterior 0.9 \
    --manchas localizacion/datos/yeast6_1_single/manchas.csv --imagenes localizacion/datos/yeast6_1_p3/yeast6_1_ventana.tif \
    --salida localizacion/datos/yeast6_1_objeto/auto
LD_PRELOAD=$LD $PY figuras/single_objeto.py escala yeast puntual grupos     # evaluacion -> figuras/single_objeto/
```

## 1. ¿Bastaba la variante clásica existente?

`tracking/seguimiento_clasico.py` (centroide de todo el núcleo con r = 6 px, sembrado en una ROI y en la posición anterior) **ya estima bien el centro de luz** en Yeast6_1: no salta entre manchas (`resultados_diagnostico_lobulo_yeast6_1.md`). **Por eso se reutiliza su estimador sin cambios** (`seguimiento_clasico.centroide`).

Lo que le faltaba para el objetivo:
- **identificar el objeto con la asociación temporal de A45 / P3:** necesitaba una ROI manual y no distingue entre varias estructuras;
- **agrupar y registrar** las detecciones de la red;
- **dejar huecos** cuando la región es ambigua o incluye el reflejo;
- **separar la z como diagnóstico.**

`single-object` (`localizacion/tracking_objeto.py`, ~150 líneas) agrega solo eso.

## 2. Qué hace `single-object`

1. **Asociación:** la del modo single (`tracking_single.rastrear_single_tabla`) con `radio_ambiguedad` = r_grupo. Las detecciones a ≤ r_grupo de la elegida son el mismo objeto y no cuentan como ambigüedad, igual que en single los duplicados de un emisor. Los cuadros ambiguos quedan como hueco.
2. **Grupo:** las detecciones del cuadro a ≤ r_grupo de la elegida. La semilla es su centro ponderado por la confianza.
3. **Centro de luz:** `seguimiento_clasico.centroide(r_luz)` desde la semilla, con fondo igual a la mediana del anillo [r_luz + 3, r_luz + 8]. Si no converge o se aleja más de r_grupo, el cuadro queda como hueco «imagen_ambigua».
4. **Reflejo:** si una mancha clásica en la línea epipolar del centro, del lado del espejo, cae dentro de la región y no es una detección del grupo, el cuadro queda como hueco «solapa_reflejo». El reflejo nunca se mezcla con el objeto.
   - **Compuerta geométrica:** solo se busca si la geometría lo permite. La separación real – reflejo es L = 2 cos β (s cos β + z sin β), con s la distancia del centro a la línea del espejo. Si, aun con z en el borde inferior del rango de la red (−2.5 µm), L supera el radio de la región, el reflejo no puede estar dentro.
   - **Por qué hace falta:** sin la compuerta, en Yeast6_1 (reflejo a ≥ 41 px) las manchas del propio objeto y de su anillo sobre la línea epipolar daban 13 huecos falsos. La compuerta usa β y la línea supuestos, pero en sentido conservador: solo descarta lo imposible para todo el rango de z.
5. **Salidas** (`cuadros_objeto_<m>.csv`):
   - x e y del **centro de luz**, que es una estimación del centro de luz y no la posición física del emisor;
   - `n_grupo` y los `det_id` del grupo (las detecciones originales no se tocan; `detecciones_<m>.csv` gana la columna `grupo_objeto`);
   - **la z solo como diagnóstico, sin promediar:** la de la detección elegida, el rango (mín, máx) del grupo y la z triangulada **provisional** (relativa; depende de β y de la línea supuestos).

**Escalas, fijadas antes de evaluar con los datos de Yeast6_1 (sin ninguna «posición verdadera»):**

![](../figuras/single_objeto/fig_escala.png)

- **r_grupo = 5 px:** las distancias al centro de luz (r = 6) de las 852 detecciones de A45 de los 100 cuadros (668 a < 20 px) forman **dos poblaciones**:
  - a 0–4 px: 196 detecciones, las manchas del objeto;
  - a 4–6 px: solo 12;
  - desde 6 px: las del halo y la célula.
  
  r_grupo cae en el mínimo entre las dos.
- **r_luz = 6 px:** el de la variante clásica. Cubre las manchas (≤ 4 px del centro) más 2σ de cada una (σ ≈ 1.3 px).
- **Independencia del reflejo:** en Yeast6_1 el reflejo está a ≥ 41 px, así que ninguna de las dos regiones lo alcanza.
- **No se ajustaron con simulaciones** ni con el par clásico.

## 3. Yeast6_1 (sin GT: consistencia, no exactitud)

![](../figuras/single_objeto/fig_yeast_single_objeto.png)

`yeast_comparacion.csv` y `yeast_grupos_z.csv`.

| | single A45 | single P3 | centroide clásico r = 6 | **single-object A45** | **single-object P3** |
|---|---|---|---|---|---|
| cuadros con posición (de 100) | 92 | 91 | 99 | **95** | **95** |
| paso máximo entre cuadros | 5.2 px | 5.1 px | 3.8 px | **3.8 px** | **3.8 px** |
| distancia al centroide r = 6 (mediana): todos / cuadros 60–80 | 2.4 / 3.2 px | 2.3 / 3.2 px | 0 | **0 / 0** | **0 / 0** |
| distancia al par clásico r = 10 (mediana), cuadros 60–80 | 2.7 px | 2.7 px | 0.67 px | **0.67 px** | **0.67 px** |

**Estados de single-object (A45):**
- 95 aceptados;
- 3 ambiguos, 1 sin asignar y 1 «imagen_ambigua», que quedan como hueco;
- ninguno solapa el reflejo.

**Detecciones por grupo:** 1 (37 cuadros), 2 (33), 3 (10), 4 (13) y 6 (2). En los cuadros 60–80 hay 2–4 en 17 de 21.

**Lectura:**
- **El centro de single-object coincide con el del centroide clásico existente en todos los cuadros con posición:** es el mismo estimador.
- **Lo que cambia:** identifica el objeto por la asociación (sin ROI manual), registra qué detecciones agrupa y deja hueco en 5 cuadros con evidencia insuficiente.
- **Frente a single:** no sigue una mancha. Desde el cuadro 68 queda en el centro de luz (0.67 px del par clásico), no a 2.7 px sobre una mancha, y su paso máximo es de 3.8 px frente a 5.2.

**z, diagnóstico separado:**

| | single-object (A45) |
|---|---|
| rango de z entre las detecciones de un mismo grupo: mediana / percentil 90 | 177 nm / **2.85 µm** (cuadros 60–80: 271 nm / 3.70 µm) |
| rms de Δz entre cuadros: z de la detección elegida / z triangulada provisional | **891 nm** / 97 nm |
| correlación entre las dos | −0.07 |

Dentro de un mismo grupo, la red asigna a veces z que difieren varios µm. Promediarlas daría una z con apariencia de válida y sin sentido, por eso no se promedian. La z triangulada es suave, pero su valor absoluto depende de β y de la línea supuestos: es solo una referencia relativa.

## 4. Simulaciones

### 4.1 Emisores puntuales (semilla 11, independiente; 32 secuencias, 3198 cuadros evaluables)

`puntual_metricas.csv`. «Correcto» = a ≤ 150 nm lateral del emisor.

| | cobertura | precisión | RMSE lateral | distancia mediana |
|---|---|---|---|---|
| single A45 / P3 | **0.943 / 0.945** | 1.000 | **22.9 / 22.8 nm** | 17 nm |
| single-object A45 / P3 | 0.755 / 0.757 | 0.857 | 65.4 / 65.5 nm | 59 nm |
| centroide clásico r = 6 | 0.659 | 0.712 | 72.2 nm | 82 nm |

**Con un emisor puntual, el modo correcto es `single`:**
- **El centro de luz de la imagen localiza peor que la red:** lo sesgan los anillos de la PSF esférica, el halo del reflejo cercano y el fondo dentro de la región.
- **Estados de single-object:** 258 cuadros quedan como «solapa_reflejo» y 138 como «imagen_ambigua»; los marca como hueco en vez de dar una posición contaminada.
- **Frente al centroide clásico,** single-object mejora la cobertura (0.75 frente a 0.66) gracias a la asociación y a esos huecos.

### 4.2 Grupos conocidos de emisores puntuales próximos (misma PSF)

`grupos_metricas.csv`, `grupos_saltos.csv`.

**Montaje** (`localizacion/datos/single_objeto/`):
- 12 secuencias de 40 cuadros, cada una con un grupo de 2 o 3 emisores **puntuales** separados de 3.5 a 5 px (como las manchas de Yeast6_1), con fotones de 5 000 a 15 000 cada uno y z propias alrededor de −1, 0 o +1 µm.
- Render como `generar_video`: config de datos de A45, `PSFRecortada` con recorte, reflejos, y cámara y geometría de la ventana de Yeast6_1.
- El grupo difunde con D = 0.08 µm²/s.
- **GT:** el centro de luz del grupo, es decir, la media de las posiciones ponderada por fotones.

| | cobertura (≤ 150 nm del centro de luz) | precisión | RMSE lateral | distancia mediana |
|---|---|---|---|---|
| single A45 / P3 | **0.000 / 0.000** | 0 | — | 252 / 264 nm |
| **single-object A45 / P3** | **0.910 / 0.904** | **0.965 / 0.964** | **41.3 / 41.3 nm** | **27 nm** |
| centroide clásico r = 6 (con ROI) | 0.979 | 0.981 | 46.5 nm | 28 nm |

- **A45 detecta los emisores de cada grupo por separado,** como se espera de emisores puntuales.
- **Single sigue a uno de ellos:** nunca está en el centro del grupo (mediana de 250 nm) y cambia de emisor 2–3 veces.
- **Single-object:**
  - agrupa **exactamente** las detecciones de los emisores verdaderos (mediana de `n_grupo` = 2 con 2 emisores y = 3 con 3);
  - recupera el centro de luz con un RMSE de 41 nm y precisión 0.96;
  - deja hueco en el 6 % de los cuadros, ambiguos para la asociación o para la imagen.
- **El centroide clásico con ROI** cubre más cuadros (0.98) porque no pasa por la asociación. Pero necesita una ROI manual y en esta prueba no hay espurias ni otras estructuras que lo confundan.

## 5. Resumen y alcance

| modo | para qué | evidencia |
|---|---|---|
| `single` | un emisor puntual | iguala al oráculo en simulación (cobertura 0.94, RMSE 23 nm); no cambia (salidas de Yeast6_1 idénticas byte a byte) |
| `single-object` | una estructura luminosa con varias detecciones | grupos conocidos: centro de luz a 41 nm, grupos con el número correcto de emisores; Yeast6_1: sigue el centro de luz sin saltar entre manchas (el mismo que el centroide clásico) y registra los grupos |
| `multi` | varias partículas | no cambia (salidas idénticas byte a byte) |

**No muestra:**
- **la exactitud en Yeast6_1** (no hay GT): el centro de luz de una estructura no es la posición física de un emisor;
- **una z válida:** la de la red sigue siendo inconsistente dentro del grupo y entre cuadros, y la triangulada es provisional.

**Cuándo usar cada modo:** `single-object` cuando se sabe o se observa que la estructura da varias detecciones (como Yeast6_1); `single` para emisores puntuales.

## Pruebas

- **`localizacion/tests/test_tracking_objeto.py`** (4 tests nuevos):
  - el centro de un objeto de dos manchas es su centro de luz (< 0.15 px), no salta entre manchas, el grupo tiene 2 detecciones y la z se reporta como rango sin promediar;
  - el reflejo dentro de la región deja un hueco, y lejos no se toca y da la z provisional;
  - la CLI `single-object` corre con `--detecciones-de` + `--imagenes`, y la CLI `single` da lo mismo que `rastrear_single_tabla`;
  - una mancha del propio objeto sobre su línea epipolar no deja hueco si la geometría no permite el reflejo ahí, y cerca del espejo sí.
- **Suites completas:** `localizacion/tests/correr_tests.py` **119/119 OK**; `tracking/tests/test_tracking.py` 19/19 OK.
- **Regresión byte a byte** con el `infer_tracking_p3.py` modificado, frente a las salidas guardadas:
  - **multi** (`sens_D02` de Yeast6_1): idéntico;
  - **single** (`yeast6_1_single/auto`): idéntico (cuadros, detecciones y pistas).
