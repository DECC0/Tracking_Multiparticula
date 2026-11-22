# Diagnóstico: por qué el modo single sigue un fragmento de la PSF en Yeast6_1 (2026-11-22)

> **Nota (2026-11-22):** `resultados_multideteccion_yeast6_1.md` revisa la interpretación de este informe. Yeast6_1 es una adquisición de microscopio, no una simulación. Con la misma configuración exacta (PSF de A45, cámara y geometría de Yeast6_1, y también sobre su fondo real), A45 da una sola detección por emisor. La multiplicidad viene de la **imagen de la partícula**. Que eso sea una propiedad de la PSF óptica (y no del objeto, p. ej. varias fuentes o un dipolo orientado) **no está establecido**. Donde aquí se dice «PSF real» o «limitación del modelo óptico», léase «imagen de la partícula no reproducida por el modelo de emisor puntual con la PSF esférica».

**Pregunta:** en Yeast6_1, desde el cuadro ~68, el modo single con A45 / P3 fijo (`resultados_tracking_single.md`) queda a ~2.9 px del real del par clásico. ¿Qué componente produce ese error: localización lateral, estimación axial o asociación temporal? ¿Un localizador clásico con ROI y seguimiento temporal estima mejor el centro lateral?

**Sin entrenar** y sin modificar A45, P2, P3, checkpoints ni resultados anteriores. Yeast6_1 **no tiene GT**: el par clásico es otra estimación y se usa solo como referencia de consistencia.

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
$PY figuras/diagnostico_lobulo_yeast6_1.py                                      # ~15 s, solo mide -> figuras/diagnostico_lobulo_yeast6_1/
$PY figuras/tracking_single_sim.py datos --conjuntos independiente              # semilla 11, nunca usada antes
LD_PRELOAD=$LD $PY figuras/tracking_single_sim.py localizar --conjuntos independiente   # ~8 min GPU
$PY figuras/seguimiento_clasico_single.py sim yeast                             # variante experimental -> figuras/seguimiento_clasico_single/
```

## Conclusión

| error | componente | causa | evidencia |
|---|---|---|---|
| Yeast6_1, cuadros 68–99: el single sigue un **fragmento** del núcleo a ~2.9 px del centro de luz | **localización lateral** (de la red) | la PSF real se fragmenta en 2–3 manchas compactas y A45, entrenada con una PSF simulada de un solo núcleo, ve cada mancha como un emisor (3 detecciones a ≤ 6 px, frente a ~1.9 antes); la asociación hace lo que debe: sigue con continuidad una de ellas | montaje de los cuadros 60–80; las detecciones y la elegida caen sobre las manchas |
| Yeast6_1: z de A45 / P3 inconsistente | **estimación axial** (de la red) | la misma diferencia de PSF: la z de la red queda casi plana en ~−1.7 µm con saltos a +2 µm (rms de Δz ~0.9 µm, sin correlación con la triangulación) | `resultados_tracking_single.md`; aquí, la z triangulada es suave (rms de Δz 92 nm) |
| Yeast6_1: z triangulada | **calibración** (no la red) | es precisa en términos relativos, pero su valor absoluto depende de β y de la línea del espejo supuestos (β = 40 / 45 / 50° da una z media de −1.85 / −0.86 / +0.11 µm) | `yeast_descriptivo.csv` |
| simulación con espurias: precisión de identidad 0.71 | **asociación** | señuelos persistentes más lentos que el emisor (modelo de espurias independientes por cuadro) | `resultados_tracking_single.md`; no tiene relación con el problema de Yeast6_1 |

- **No es** saturación: el máximo es 727 ADU, de 65535.
- **No es** autofluorescencia: el fondo local es de 10–17 e⁻/px, frente a 2.3 lejos de la célula. Eleva el fondo, pero no crea manchas compactas.
- **No es** una convención geométrica: el centroide de este script reproduce el par clásico con una diferencia < 10⁻¹³ px, y los desvíos (~3 px) son muy mayores que media celda.

**Corrección a `resultados_tracking_single.md`:** allí se dijo que, desde el cuadro 68, el modo single sigue «uno de los dos lóbulos». Con el ajuste de 2 gaussianas y el montaje, la elegida no es ninguno de los dos lóbulos principales: queda a 3.5 px del mayor y a 6 px del segundo. Es una **tercera mancha** del núcleo, abajo a la izquierda, que el modo single siguió por continuidad porque estaba más cerca de su posición anterior.

## 1. Qué pasa en los cuadros 60–80

![](../figuras/diagnostico_lobulo_yeast6_1/fig_lobulo_montaje.png)

Cuadros 60–80 en e⁻, 15 × 15 px:
- **Arriba, el núcleo del real**, con:
  - las detecciones de A45 (círculo azul) y de P3 (cruz verde);
  - la elegida por single (cuadrado rojo);
  - el centroide de r = 10 px, que es el par clásico (x blanca);
  - el ajuste de 1 gaussiana (x celeste);
  - y los dos lóbulos del ajuste de 2 gaussianas (amarillo).
- **Abajo, el reflejo.**

![](../figuras/diagnostico_lobulo_yeast6_1/fig_lobulo_series.png)

| cuadros | 0–59 | 60–67 | 68–80 | 81–99 |
|---|---|---|---|---|
| ADU máximo (saturación: 65535) | 727 | 506 | 386 | 382 |
| fotones en r = 10 px (e⁻) | 5970 | 4890 | 3990 | 3050 |
| pico sobre el fondo (e⁻) | 104 | 78 | 35 | 46 |
| fondo local (e⁻/px) | 16.8 | 13.2 | 11.4 | 10.0 |
| 2 gaussianas: separación / flujo L2/L1 / eje | 3.8 px / 0.69 / 55° | 3.4 px / 0.65 / 61° | 4.3 px / 0.59 / 14° | 4.4 px / 0.39 / 15° |
| detecciones de A45 a ≤ 6 px | 1.8 | 1.9 | 3.0 | 2.8 |
| single (A45): distancia al centroide r = 10 / al lóbulo 1 / al lóbulo 2 | 1.0 / 0.7 / 3.6 px | 1.1 / 0.8 / 3.8 px | 2.8 / 3.5 / 6.3 px | 2.9 / 3.5 / 5.8 px |
| z triangulada clásica (β = 45°, línea supuesta) | −1.04 µm | −0.93 µm | −0.55 µm | −0.56 µm |

**Hasta el cuadro 67:**
- el núcleo es una mancha dominante con un lóbulo más débil (el eje medio de 55° coincide con `resultados_psf_real.md`);
- A45 da ~2 detecciones y el single sigue la principal, a ~1 px del centroide.

**Entre los cuadros 66 y 68 el núcleo cambia:**
- se parte en tres manchas compactas: arriba a la izquierda (la más brillante), arriba a la derecha y abajo a la izquierda;
- el pico cae a la mitad y el eje de los dos lóbulos principales gira de ~58° a ~14°;
- A45 detecta una por mancha;
- el single conserva la de abajo a la izquierda, la más cercana a su posición anterior.

**El reflejo es compacto en todos los cuadros:** su ajuste de 1 gaussiana y su centroide están a 0.8 px.

**El cambio coincide con un salto de la z triangulada clásica** (de −0.93 a −0.55 µm). Encaja con un movimiento axial de la partícula que cambia el desenfoque del patrón, aunque no se puede comprobar sin GT. El núcleo de dos lóbulos depende de la polarización (`resultados_psf_real.md`): es un patrón propio del canal derecho, no un segundo emisor.

## 2. PSF simulada frente a experimental

![](../figuras/diagnostico_lobulo_yeast6_1/fig_lobulo_psf.png)

**Paneles:**
- el núcleo medio experimental (cuadros 60–67 y 68–80, alineado con el ajuste de 1 gaussiana y sin el fondo local);
- la PSF simulada con la pupila esférica de A45 **sin el recorte del espejo** en la z de la red (−1.7 µm) y en la de la triangulación (−0.8 µm), con las dos variantes de `anillos_hacia_objetivo`. **Corrección:** A45 se entrenó con `anillos_hacia_objetivo = True` y con el recorte de pupila del real y del reflejo. La comparación con su modelo exacto, con las amplitudes calibradas y con una cota independiente del modelo, está en `resultados_psf_esferica_yeast6_1.md`, y confirma la conclusión de esta sección.

**Comparación:**
- **PSF simulada:** siempre un único núcleo redondo con anillos concéntricos.
- **PSF experimental:** no es simétrica. En los cuadros 68–80 es un patrón de varias manchas compactas, con el segundo pico del perfil a ~4 px del primero por el eje de los lóbulos; ninguna PSF simulada lo tiene.

**Consecuencia:** A45 nunca vio esta forma. Que divida un único emisor en varias «detecciones» es lo esperable de una red entrenada con emisores de un solo núcleo, que sí aprende a separar emisores cercanos.

## 3. ¿Qué es «el centro»?

**Sin un modelo de la PSF real, el centro lateral no está definido de forma única.** Para un patrón no simétrico, cada estimador da otro punto:
- centroide de r = 4, 6 o 10 px;
- ajuste de 1 gaussiana;
- punto medio de 2 gaussianas.

En Yeast6_1 se separan entre sí 1.1–2.0 px en mediana (`diagnostico_lobulo_resumen.csv`); antes del cuadro 68, el centroide de r = 6 y el de r = 10 difieren 1–1.5 px. El par clásico (r = 10) es el **centro de luz** de núcleo, lóbulos y anillo: es una elección, no la posición validada del emisor. Una PSF asimétrica (dipolo, polarización, desenfoque) puede sesgarlo en una cantidad que aquí no se puede medir.

## 4. Variante experimental separada: seguimiento clásico sobre la imagen

**Código:** `tracking/seguimiento_clasico.py`, sin red. Reutiliza `tracking/reflejos.py` y `tracking/espejo.py`. **No reemplaza a A45, P3 ni al modo single, y no es el modelo physics-informed.**

**Cómo funciona:**
1. **Real:** centroide iterativo de **todo el núcleo**, con radio r y fondo igual a la mediana del anillo [r + 3, r + 8]. Se siembra en la ROI del cuadro 0 y después en la posición anterior. Un cuadro se acepta con SNR ≥ 5 y un paso ≤ 5 px × √g.
2. **Reflejo:** la mancha clásica de la línea epipolar más cercana a la predicción, con la misma compuerta temporal. Una mancha dentro del disco del real no puede ser su reflejo.
3. **z:** triangulación geométrica **provisional**.

**Parámetros fijados de antemano, sin elegirlos en ningún conjunto de evaluación:**
- r = 6 px, para encerrar el núcleo medido (lóbulos a ≤ 4.4 px y σ ~1.3 px);
- sensibilidad con r = 4 y r = 10 (r = 10 reproduce el par clásico, así que es circular).

**Cambio hecho al ver Yeast6_1:** en la primera versión, el 1–2 % de los cuadros tomaba como «reflejo» un fragmento del propio real. Se agregaron dos restricciones estructurales, sin ajustar ningún número:
- el reflejo debe quedar fuera del disco del real;
- se aplica la compuerta temporal del reflejo.

**Tests:** `tracking/tests/test_tracking.py`, dos nuevos (19 en total, todos OK):
- el centro de luz de un patrón de dos lóbulos simétricos es su centro, y la ROI no salta a una mancha lejana;
- el reflejo es el de la línea epipolar, no un fragmento del real ni una mancha fuera de la línea, y la z triangulada coincide con la de `geometria_espejo.py`.

### 4.1 Simulación independiente (semilla 11, 32 secuencias, sin espurias inyectadas)

`figuras/seguimiento_clasico_single/sim_metricas.csv`. Por cuadro evaluable del emisor; «correcto» = a ≤ 150 nm lateral.

| método | cobertura | precisión id. | RMSE lateral | cobertura de z | RMSE z | mediana \|e_z\| | \|e_z\| > 300 nm |
|---|---|---|---|---|---|---|---|
| A45 + single | 0.943 | 1.000 | 22.9 nm | 0.943 | 150 nm | 36 nm | 1.3 % |
| P3 fijo + single | 0.945 | 1.000 | 22.8 nm | 0.945 | 159 nm | 26 nm | 1.2 % |
| oráculo (usa GT) | 0.943 | 1 | 22.9 nm | — | — | — | — |
| clásico r = 4 | 0.718 | 0.872 | 62.5 nm | 0.379 | 221 nm | 17 nm | 0.7 % |
| **clásico r = 6** | 0.659 | 0.712 | 72.2 nm | 0.337 | 188 nm | 20 nm | 0.6 % |
| clásico r = 10 | 0.477 | 0.522 | 85.2 nm | 0.209 | 131 nm | 48 nm | 4.8 % |

**Clásico r = 6 − A45 + single** (IC 95 % pareado):
- cobertura −0.28 [−0.40, −0.18];
- RMSE lateral +49 nm [+43, +55];
- RMSE z +37 nm [−125, +180], que no es significativo.

**Por qué falla en simulación:**
- **No es por los fotones:** la cobertura por tercil de fotones es 0.67 / 0.85 / 0.86.
- **Es por la cercanía del reflejo:** con el reflejo visible a < 10 px del real, la cobertura es 0.05 (0.62 con el reflejo débil); entre 10 y 20 px, 0.39.
- **Es un sesgo, no una pérdida de la partícula:** las salidas incorrectas quedan a ~3 px del real. El halo del reflejo y los anillos de la PSF esférica entran en el disco y en el anillo de fondo.
- **La z triangulada es muy exacta cuando existe** (mediana de |e_z| 17–20 nm, frente a 26–36 nm de las redes). Pero solo existe en el 34 % de los cuadros, sobre todo con el reflejo visible (48 %).

**Conclusión:** en el dominio de entrenamiento, el centroide clásico es claramente peor que A45 + single. La simulación **no puede probar** la ventaja que podría tener en Yeast6_1, porque el modelo de PSF existente no produce un núcleo fragmentado. `resultados_psf_esferica_yeast6_1.md` lo muestra: ningún parámetro esférico, z ni convención lo produce, y la parte no axisimétrica del dato es 3–5 veces mayor que la que permite el modelo con el recorte. Qué término físico faltaría es una pregunta abierta, no una variante a implementar sin aprobación.

### 4.2 Yeast6_1 (sin GT; consistencia, no exactitud)

![](../figuras/seguimiento_clasico_single/yeast_fig_variante_clasica.png)

| | clásico r = 6 | clásico r = 4 | A45 + single | P3 fijo + single |
|---|---|---|---|---|
| cuadros aceptados | 99 | 100 | 92 | 91 |
| distancia al par clásico: mediana / p90 | 1.22 / 2.38 px | 1.60 / 2.67 px | 1.25 / 3.19 px | 1.23 / 3.09 px |
| ídem, cuadros 68–99 | **0.79 px** | 1.36 px | 2.88 px | 2.88 px |
| D lateral por MSD | 0.096 µm²/s | 0.092 µm²/s | 0.079 µm²/s | 0.078 µm²/s |
| cuadros con z | 98 (triangulada) | 99 | 92 (red) | 91 (red) |
| rms de Δz entre cuadros | **92 nm** | 93 nm | 906 nm | 879 nm |
| z media (β = 45°) | −0.86 µm | −0.89 µm | −1.53 µm | −1.55 µm |
| ídem con β = 40° / 50° | −1.85 / +0.11 µm | −1.89 / +0.08 µm | — | — |

**Lo que muestra:**
- **Laterales:** el centroide de todo el núcleo no salta entre fragmentos. Desde el cuadro 68 queda a 0.8 px del centro de luz clásico, mientras A45 / P3 + single quedan a 2.9 px. Esto es **consistencia con otro estimador del mismo tipo**, no exactitud demostrada; antes del cuadro 68 los dos centroides difieren 1–1.5 px solo por el radio.
- **z:** la z triangulada es suave (92 nm entre cuadros, como la del par clásico, 85 nm) y su correlación con la del par es 0.99. Pero **depende de la geometría supuesta**: ±5° de β la mueven ~1 µm, y la línea del espejo (supuesta; `resultados_calibracion_pupila.md` la mueve 1.5 µm) la desplaza otro tanto. Es una z **relativa** usable y una z **absoluta** no determinada.
- **La red:** su z no es consistente con la triangulación (correlación ≈ 0) ni consigo misma (rms de Δz ~0.9 µm). No se corrigió con ningún desplazamiento.
- **El ruido de localización por la ordenada del MSD no es informativo:** con los centroides la ordenada sale negativa (desenfoque de movimiento o confinamiento). No se usa.

## Recomendación

1. **Para la asociación, mantener el modo single:** en Yeast6_1 sigue a la partícula sin pasar nunca por el reflejo. Su error es heredado de la localización.
2. **El problema lateral de Yeast6_1 es de modelo de PSF, no de tracking.** Ni otro tracker ni conocer N = 1 lo resuelven.
   - El centroide de todo el núcleo evita el salto entre fragmentos en estos datos (brillantes y con el reflejo lejos). Puede usarse como **variante experimental** sembrada en la ROI o en la pista del single, declarando que mide el **centro de luz**, con una incertidumbre sistemática de ~1–1.5 px (100–150 nm) según el estimador.
   - **No sirve como localizador general:** en simulación pierde frente a A45 (cobertura 0.66 frente a 0.94, RMSE lateral 72 frente a 23 nm) y falla con el reflejo visible cerca.
3. **La z:**
   - **la de la red no es utilizable en Yeast6_1;**
   - **la triangulada** solo como z relativa, marcada como provisional y con la geometría declarada; nunca atribuida al modelo physics-informed.
4. **Lo que resolvería las tres cosas a la vez es la calibración con un bead z-stack** del mismo montaje y del mismo canal (`resultados_calibracion_espejo.md`):
   - una PSF medida en función de z permitiría un **ajuste de máxima verosimilitud con la PSF real** (clásico, sin entrenar), con un centro lateral y una z bien definidos;
   - fijaría β, la línea y `anillos_hacia_objetivo` para la triangulación;
   - y permitiría simular una PSF realista para evaluar (y eventualmente reentrenar, con aprobación).
   
   Sin esa calibración, no hay forma de demostrar cuál «centro» es el correcto.
5. **No usar el umbral ni la variante clásica para «acercarse» al par clásico:** coincidir con él es consistencia, no exactitud.

## Archivos

- `figuras/diagnostico_lobulo_yeast6_1.py` → `figuras/diagnostico_lobulo_yeast6_1/`: `fig_lobulo_montaje.png`, `fig_lobulo_series.png`, `fig_lobulo_psf.png`, `diagnostico_lobulo_por_cuadro.csv`, `diagnostico_lobulo_resumen.csv`.
- `tracking/seguimiento_clasico.py` (variante) y dos tests en `tracking/tests/test_tracking.py`.
- `figuras/seguimiento_clasico_single.py` → `figuras/seguimiento_clasico_single/`: `sim_metricas.csv`, `sim_comparaciones.csv`, `yeast_descriptivo.csv`, `yeast_trayectorias.csv`, `yeast_fig_variante_clasica.png`. Las salidas crudas de la simulación están en `localizacion/datos/tracking_single/independiente/`.
- `figuras/tracking_single_sim.py`: un conjunto extra `independiente` (semilla 11), solo con `--conjuntos independiente`. Las partes por defecto no cambian.
