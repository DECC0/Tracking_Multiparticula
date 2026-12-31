# Auditoría técnica del cálculo del «centro de luz» (2026-11-26)

**Alcance.** Este documento audita, sin modificarlo, cómo el repositorio estima el **centro de luz** de una estructura luminosa. El caso principal es la adquisición experimental Yeast6_1: modo `single-object` y variante clásica. Lo contrasta con las definiciones de ImageJ y con lo que describe la tesis de Alex Castelblanco.

**Qué se tocó y qué no:**
- no se modificó código, configuraciones, notebooks ni resultados;
- no se entrenó nada ni se generaron conjuntos de datos;
- las únicas cuentas nuevas son de solo lectura sobre salidas ya guardadas (§10).

**Estado del código auditado:** rama `experimento/physics-informed`, commit `3b54f32`. El modo se introdujo en `5c2a9a4`.

**Etiquetas usadas en todo el documento:**

| etiqueta | significado |
|---|---|
| **[código]** | hecho verificado leyendo el código fuente (archivo:línea) |
| **[medido]** | resultado guardado en el repositorio (CSV/MD), releído y comprobado contra los CSV en esta auditoría |
| **[auditoría]** | cálculo nuevo de solo lectura hecho en esta auditoría sobre datos ya guardados (§10) |
| **[interpretación]** | lectura matemática o física de la auditoría; no está escrita en el código |
| **[hipótesis]** | explicación plausible no comprobada |
| **[no disponible]** | información que no existe en el repositorio ni en los documentos consultados |

---

## 1. Resumen

1. **Qué es el «centro de luz» del repositorio** **[código]**: la función `tracking/seguimiento_clasico.py:47-67` (`centroide`). Es un **centroide iterativo ponderado por intensidad**, con:
   - un disco circular de radio $r$ que se recentra en cada iteración;
   - fondo local igual a la **mediana** de un anillo $(r+3, r+8]$ px;
   - pesos iguales a la intensidad menos el fondo, **truncada en cero**.

   Converge a un **punto fijo** (tolerancia $10^{-4}$ px, máximo 50 iteraciones). No es un máximo de intensidad, ni un centroide geométrico, ni un ajuste gaussiano.
2. **En Yeast6_1** el modo `single-object` (`localizacion/tracking_objeto.py`) usa ese estimador con $r_\text{luz}=6$ px, sembrado en cada cuadro en el centro ponderado por confianza de las detecciones de la red (A45 o P3 fijo) agrupadas a $\le 5$ px. Las detecciones de la red **solo deciden qué estructura y dónde empezar**: la posición reportada sale de la imagen, no de la red.
3. **Respecto de ImageJ** **[interpretación]**: equivale al *Center of Mass* (XM, YM) medido sobre la imagen sin fondo y truncada en cero, dentro de un ROI circular de radio 6 px centrado en el propio resultado, más el corrimiento de convención de +0.5 px. El *Center of Mass* de ImageJ sobre un ROI fijo y sin restar fondo **no** da lo mismo: en Yeast6_1 el fondo pesa ~37 % de la suma (§7).
4. **Castelblanco** (tesis de maestría, Uniandes 2026; PDF fuera del repo, §8): localizó con **TrackMate** (detector Hessiano + LAP, radio de mancha 0.6 µm, enlace máximo 1 µm). La tesis **no describe** cómo se obtiene la posición subpíxel dentro de TrackMate, ni el umbral de calidad, ni si se usó un centro de masa para las trayectorias. Su «center of mass» aparece solo en el preprocesamiento (recortes y alineación de canales) y en la alineación de la máscara del SLM. **No se puede afirmar que su método sea el del repositorio.**
5. **Validación** **[medido]**:

   | conjunto | referencia | cobertura | RMSE lateral |
   |---|---|---|---|
   | grupos conocidos de 2–3 emisores | centro de luz exacto de la simulación | **0.91** | **41 nm** |
   | emisores puntuales | posición del emisor | 0.76 | 65 nm (single: 0.94 y 23 nm) |
   | Yeast6_1 | sin GT | 95/100 cuadros | solo consistencia |

   En Yeast6_1 queda a 0.67 px (mediana, cuadros 60–80) del «par clásico» de $r = 10$, que **no es GT**.
6. **Precisiones a los documentos existentes** **[auditoría]**:
   - `single-object` y el centroide clásico $r=6$ **no coinciden exactamente en todos los cuadros**, como dice `resultados_single_objeto.md`: difieren $>10^{-3}$ px en 26 de 95 cuadros, con un máximo de 0.37 px (36 nm), porque el punto fijo depende algo de la semilla.
   - Los «258 solapa_reflejo / 138 imagen_ambigua» de la simulación puntual suman A45 y P3; por modelo son **129 y 69**.

---

## 2. Mapa de archivos y funciones

| pieza | archivo:líneas | qué hace |
|---|---|---|
| **estimador del centro de luz** | `tracking/seguimiento_clasico.py:47-67` (`centroide`) | centroide iterativo, disco $r$, fondo = mediana del anillo $(r+3, r+8]$ |
| SNR del disco | `tracking/seguimiento_clasico.py:70-71` (`snr_disco`) | $S/\sqrt{S + b\,n}$ (solo en la variante clásica) |
| parámetros clásicos | `tracking/seguimiento_clasico.py:34-44` (`ParametrosClasico`) | $r=6$, `snr_min` 5, `paso_max_px` 5, `iters` 50, tolerancias del espejo |
| seguimiento clásico del real | `tracking/seguimiento_clasico.py:74-91` (`seguir_real`) | semilla = ROI y después la última aceptada; aceptación por convergencia, SNR y paso |
| seguimiento del reflejo | `tracking/seguimiento_clasico.py:94-129` (`seguir_reflejo`) | mancha clásica en la línea epipolar + el mismo centroide |
| z triangulada (provisional) | `tracking/seguimiento_clasico.py:132-140`, `tracking/espejo.py:33-38` | $z = -s_M/\tan\beta + (L/2)\tan\beta$ |
| coordenadas del espejo | `tracking/espejo.py:25-30` (`coordenadas_espejo`) | $(s, t)$ en nm respecto de la línea del espejo |
| **modo single-object** | `localizacion/tracking_objeto.py:92-132` (`objeto_secuencia`) | grupo, semilla, centroide, estados de rechazo, reflejo |
| parámetros del objeto | `localizacion/tracking_objeto.py:60-66` (`ParametrosObjeto`) | $r_\text{grupo}=5$, $r_\text{luz}=6$, margen del reflejo 3 px, $z_\text{lo}=-2500$ nm, 50 iteraciones |
| compuerta del reflejo en la región | `localizacion/tracking_objeto.py:69-89` (`_reflejo_en_region`) | geometría $L_{\min}$ + manchas epipolares dentro de la región |
| asociación temporal | `localizacion/tracking_objeto.py:135-153`, `localizacion/tracking_single.py:425-451` | Viterbi + forward–backward del modo single con `radio_ambiguedad` = $r_\text{grupo}$ |
| CLI e imágenes en e⁻ | `localizacion/infer_tracking_p3.py:425-427, 512-534` | `--r-grupo-px`, `--r-luz-px`, `--imagenes`; ADU → e⁻ con la cámara del `config.json` |
| ADU → e⁻ | `simulador_nuevo/simulador.py:999-1001` (`adu_a_electrones`) | $(A - o)\,g$ |
| detector clásico de manchas | `tracking/reflejos.py:28-56` (`ajustar_gaussiana`), `:59-77` (`detectar_manchas`); `localizacion/infer_p3.py:183-189` | DoG + máximos locales + ajuste gaussiano 2D ($k=3$, $r=2$; corte posterior $\text{snr}\ge4.5$) |
| «par clásico» $r=10$ (referencia, no GT) | `figuras/analisis_datos_reales.py:84-99` (`centroide`), `:138-159` (`detectar`); `figuras/tracking_yeast6_1.py:66-99` | el mismo tipo de centroide con $r=10$, 20 iteraciones y tolerancia $10^{-3}$, sembrado en picos DoG |
| ventana y cámara de Yeast6_1 | `figuras/tracking_p3_yeast6_1.py:61, 85-112`; `localizacion/datos/yeast6_1_p3/origen.yaml` | canal derecho, recorte de 96 px, cámara medida |
| ROI automática (variante clásica en Yeast6_1) | `figuras/tracking_single_yeast6_1.py:79-85` | mancha clásica más brillante del cuadro 0, redondeada |
| evaluación | `figuras/single_objeto.py` (`_evaluar` 221-227, `_agregar` 230-236, `parte_puntual` 239-274, `generar_grupos` 277-316, `parte_grupos` 319-378); `figuras/seguimiento_clasico_single.py` (66-79, 111-141, 196-245) | cobertura, precisión, RMSE; Yeast6_1 descriptivo |
| tests | `tracking/tests/test_tracking.py:258-271`; `localizacion/tests/test_tracking_objeto.py:51-62` (y 64-115) | dos lóbulos simétricos → centro (< 0.05 px); objeto 2:1 → centro de luz (< 0.15 px) |

---

## 3. Algoritmo paso a paso (modo `single-object` sobre Yeast6_1)

### 3.0 Datos de entrada

- **Imagen** **[código]**:
  - el canal derecho de `/home/decar/Datos Alex/Yeast6_1_MMStack_Pos0.ome.tif` (fuera del repo, SHA256 en `localizacion/datos/yeast6_1_p3/origen.yaml`);
  - recorte `video[:, :, 840:][:, 399:495, 303:399]`, es decir 100 cuadros de 96 × 96 px a 10 Hz (`figuras/tracking_p3_yeast6_1.py:94`).
- **Conversión a fotoelectrones** **[código]**: $I = g\,(A - o)$ con $g = 0.45$ e⁻/ADU y $o = 97.75$ ADU (`localizacion/infer_tracking_p3.py:523`, `simulador_nuevo/simulador.py:1001`). Esos valores se **midieron** en el mismo archivo: nivel oscuro fuera de las aperturas y transferencia de fotones (`resultados/resultados_psf_real.md:115-117`).
- **Lo que no se aplica** **[código]**: ni corrección de campo plano (*flat field*) ni resta de un cuadro oscuro. Si el TIFF ya venía corregido **[no disponible]**: el archivo parece la pila cruda de Micro-Manager, pero el repositorio no lo establece.
- **Nota** **[interpretación]**: la posición del centro de luz es **invariante** a $g>0$ y a $o$, porque el fondo se resta y los pesos escalan con $g$. Lo comprobé numéricamente: el mismo resultado en ADU crudos y en e⁻ (§10). Solo el flujo $S$ y la SNR dependen de la calibración de la cámara.

### 3.1 Posición inicial (semilla)

1. **Asociación** **[código]**: la red (A45 o P3 fijo) da detecciones $(x, y, z, \text{conf})$ por cuadro. El modo single elige **una** detección por cuadro, el «ancla» $a_t$, con un camino global de máxima verosimilitud (Viterbi), y calcula su probabilidad posterior por forward–backward (`localizacion/tracking_single.py:1-60, 425-451`).
   - En single-object, `radio_ambiguedad_nm` $= r_\text{grupo}\cdot\Delta = 5 \times 98.48 = 492$ nm (`localizacion/tracking_objeto.py:140`), en lugar de los 250 nm del modo single.
   - En Yeast6_1 **no se dio ROI** (`roi_px: null` en `localizacion/datos/yeast6_1_objeto/auto/tracking.yaml`): la estructura la elige la asociación.
2. **Semilla** **[código]** (`localizacion/tracking_objeto.py:104-106`): el centro de las detecciones del grupo (§3.2) ponderado por su `conf`. Es `conf = masa`, la masa de la red en la ventana del centro de masa normalizada por la de una gaussiana del target (`localizacion/postproc.py:9-13`; `postproc.confianza: masa` en la config de A45).
   - **Se recalcula en cada cuadro.** No se usa la posición del cuadro anterior, a diferencia de la variante clásica.
3. **En la variante clásica** **[código]**, en cambio:
   - la semilla del cuadro 0 es una ROI: en Yeast6_1, la mancha clásica más brillante del cuadro 0, redondeada al píxel (`figuras/tracking_single_yeast6_1.py:79-85`); en simulación, la posición GT del cuadro 0 desplazada $\le 2$ px (`figuras/seguimiento_clasico_single.py:71`);
   - después, la última posición aceptada (`tracking/seguimiento_clasico.py:81-90`).

### 3.2 Agrupación de las detecciones de la red

- **Grupo inicial** **[código]**: $G_t = \{d : \lVert \mathbf p_d - \mathbf p_{a_t}\rVert \le r_\text{grupo}\}$ con $r_\text{grupo} = 5$ px (`localizacion/tracking_objeto.py:104`). Es un radio fijo alrededor del ancla, no un algoritmo de *clustering*.
- **Grupo final** **[código]**: se recalcula alrededor del centro de luz ya estimado, con el mismo radio. Sus `det_id`, su tamaño `n_grupo` y el rango de z $[\min z, \max z]$ se guardan **sin promediar** (`localizacion/tracking_objeto.py:114-116`).
- **De dónde sale $r_\text{grupo} = 5$** **[medido]**: del mínimo del histograma de distancias de las 852 detecciones de A45 al centroide $r=6$ en Yeast6_1 (`figuras/single_objeto/escala_distancias_yeast.csv`):

  | distancia al centroide | detecciones |
  |---|---|
  | 0–4 px | 196 |
  | 4–6 px | 12 |
  | 6–7 px | 17 |

  Es una escala **elegida con los mismos datos de Yeast6_1** (circularidad leve; §11).

### 3.3 Región de interés

**[código]** (`tracking/seguimiento_clasico.py:53-58`): se usa la grilla completa de la imagen. En la iteración $k$, alrededor de la estimación actual $\mathbf c^{(k)}$:
- **disco de señal:** los píxeles cuyo **centro** cumple $d_{ij}\le r$ ($r = r_\text{luz} = 6$ px). En Yeast6_1 son 110–116 píxeles **[auditoría]**, porque cambian con la posición subpíxel. La pertenencia es binaria: no hay ponderación por área parcial de píxel;
- **anillo de fondo:** $r+3 < d_{ij} \le r+8$, es decir (9, 14] px, con 358–365 píxeles **[auditoría]**;
- **banda de guarda:** entre 6 y 9 px no se usa ningún píxel.

El ROI **se mueve con la estimación**: es una ventana adaptativa, no un ROI fijo dibujado por el usuario.

### 3.4 Estimación y sustracción del fondo

- **Cálculo** **[código]** (`tracking/seguimiento_clasico.py:57`): $b^{(k)}$ es la **mediana** de $I$ en el anillo. Se recalcula en cada iteración, centrada en la estimación actual. Es un fondo **local y constante** dentro del disco: no se modela un gradiente.
- **En Yeast6_1** **[auditoría]**: $b$ = 8.7–28.0 e⁻/px (mediana 16.8). Coincide con el «fondo local 10–17 e⁻/px» de `resultados_diagnostico_lobulo_yeast6_1.md`, frente a ~2.3 e⁻/px lejos de la célula. Ese exceso es la autofluorescencia de la célula.

### 3.5 Pesos de intensidad

**[código]** (`tracking/seguimiento_clasico.py:59`): $w_{ij} = \max(I_{ij} - b, 0)$ dentro del disco y 0 fuera.
- Los píxeles por debajo del fondo se **truncan a cero**, no se restan.
- En Yeast6_1 la parte truncada vale 0.5–41 e⁻ (mediana 18), un ~0.5 % del flujo **[auditoría]**.

### 3.6 Actualización del centro

**[código]** (`tracking/seguimiento_clasico.py:60-66`):
- el nuevo centro es la media de las coordenadas de los centros de píxel, $(x=j,\ y=i)$, ponderada por $w$;
- se recentran el disco y el anillo, y se repite.

Es una **iteración de punto fijo**.

### 3.7 Criterio de convergencia y número de iteraciones

- **Criterio** **[código]** (`tracking/seguimiento_clasico.py:64-67`):
  - **converge** cuando el desplazamiento entre dos iteraciones es $< 10^{-4}$ px;
  - el **máximo** es `iters` = 50 (`ParametrosObjeto.iters` y `ParametrosClasico.iters`);
  - si se agota, devuelve la última estimación con `convergio = False`;
  - **fallo inmediato** si el anillo queda vacío o si $S \le 0$.
- **Valores devueltos:** $(x, y)$ es la última actualización; el flujo $S$, el fondo $b$ y $n$ son los del disco de la iteración anterior, que en la convergencia difiere en $<10^{-4}$ px.
- **En Yeast6_1** **[auditoría]**: los 95 cuadros aceptados convergen en 3–12 iteraciones (mediana 5). Desde 2280 semillas desplazadas 1–3 px, solo 3 no convergieron en 50 iteraciones.
- **El «par clásico»** usa otros valores **[código]**: 20 iteraciones, tolerancia $10^{-3}$ px y ninguna bandera de convergencia (`figuras/analisis_datos_reales.py:84-99`).

### 3.8 Rechazo de una estimación

**En `single-object`** **[código]**, el cuadro queda como hueco (x, y en NaN, `localizacion/tracking_objeto.py:130-131`) con uno de estos estados:

| estado | condición | dónde |
|---|---|---|
| `sin_detecciones` | la red no dio ninguna detección en el cuadro | `tracking_single.py:432` |
| `sin_asignar` | hay detecciones, pero el camino de Viterbi no pasa por el cuadro | `tracking_single.py:433` |
| `ambiguo` | $P_\text{loc}$ (suma de posteriores a $\le r_\text{grupo}$ del ancla) $< 0.9$ (`umbral_posterior`) | `tracking_single.py:438-447` |
| `imagen_ambigua` | el centroide no converge, o converge a $> r_\text{grupo}$ = 5 px de la semilla | `tracking_objeto.py:109-110` |
| `solapa_reflejo` | una posible mancha del reflejo cae dentro de la región (§3.9) | `tracking_objeto.py:111-112, 127-129` |

- **Lo que `single-object` no aplica** **[código]**: un umbral de SNR ni una compuerta de paso propia. El control temporal lo hace la asociación.
- **En la variante clásica** **[código]** (`tracking/seguimiento_clasico.py:84-90`), el cuadro se rechaza si:
  - no converge;
  - o $\text{SNR} < 5$;
  - o el paso desde la última aceptada es $> 5\sqrt{g}$ px ($g$ = cuadros transcurridos).

  Al rechazar, la semilla queda en la última aceptada.

### 3.9 Cómo se evita la contaminación por el reflejo

**[código]** (`localizacion/tracking_objeto.py:69-89, 120-129`). Hay tres barreras.

1. **Compuerta geométrica.** Se calcula la separación mínima posible real–reflejo para el centro estimado, con $z$ en el borde inferior del rango axial ($z_\text{lo} = -2500$ nm). Si es mayor que el radio de la región $(r_\text{luz} + 3)$ px, no se busca reflejo, porque es físicamente imposible que esté dentro.
2. **Manchas epipolares dentro de la región.** Se buscan manchas clásicas (DoG + ajuste gaussiano, $\text{snr} \ge 4.5$) que cumplan todo esto:
   - estar en la línea epipolar ($|t_k - t_c| < 3 \times 150$ nm);
   - estar del lado del espejo ($s_c - s_k > 200$ nm);
   - estar a $< r_\text{luz}+3 = 9$ px del centro;
   - no ser una de las detecciones del grupo (a $> 1.5$ px de todas).

   Si alguna cumple, el cuadro queda como `solapa_reflejo`.
3. **Después.** Se sigue el reflejo con `seguir_reflejo`, que exige una separación $> \max(200\ \text{nm}, r\Delta)$ y una compuerta temporal. Si el reflejo asociado queda a $< 9$ px del centro, el cuadro también pasa a `solapa_reflejo`.

**Lo que esto no hace:**
- no **resta** el reflejo ni lo modela: solo descarta el cuadro;
- no detecta el halo difuso del reflejo que entra en el disco o en el anillo sin formar una mancha.

**Que la compuerta geométrica es conservadora** **[interpretación]**: usa $z_\text{lo}$, que es el peor caso. Aun así, depende de $\beta$ y de la línea del espejo, ambos **supuestos** en Yeast6_1.

**En Yeast6_1 el reflejo no interviene** **[auditoría]**: la separación real–reflejo del par clásico es de 40.9–54.3 px (mediana 46.9), muy por encima de los 9 px de la región. Ningún cuadro quedó en `solapa_reflejo`.

### 3.10 Conversión a unidades físicas

**[código]**:
- **escala lateral:** $\Delta = 6.5\ \mu\text{m}/66 = 98.4848$ nm/px (`pixel_nm` en `tracking.yaml`). `analisis_datos_reales.py` y la figura de `single_objeto.py` usan 98.48 nm/px; la diferencia es de $5\times10^{-5}$, despreciable;
- **escala nominal descartada:** la de 0.4 µm/px de los metadatos de Micro-Manager está mal y no se usa (`figuras/analisis_datos_reales.py:49`);
- **convención:** el píxel (fila $i$, columna $j$) está centrado en $(x=j, y=i)$;
- **coordenadas del canal derecho:** $x_\text{canal} = x + 840 + 303$ e $y_\text{canal} = y + 399$, sobre el ROI adquirido `204-536-1696-900` (`origen.yaml`);
- **tiempo:** $\Delta t = 0.1$ s.

**Equivalencia con ImageJ** **[código, nota en `simulador_psf/config.py:54-55`]**: con coordenadas subpíxel, ImageJ pone el píxel $j$ en $[j, j+1)$. Entonces $x_\text{ImageJ} = x + 0.5$ px (sin calibrar), y lo mismo para $y$.

### 3.11 Diferencias con la variante clásica $r=6$ y con el «par clásico» $r=10$

| | `single-object` | variante clásica $r=6$ | par clásico $r=10$ |
|---|---|---|---|
| estimador | `centroide`, $r=6$ | `centroide`, $r=6$ | otra implementación, $r=10$ |
| semilla por cuadro | centro de las detecciones de la red agrupadas | última posición aceptada | pico DoG del cuadro |
| identificación del objeto | asociación Viterbi (sin ROI) | ROI del cuadro 0 | enlace húngaro + par real/reflejo |
| iteraciones / tolerancia | 50 / $10^{-4}$ | 50 / $10^{-4}$ | 20 / $10^{-3}$ |
| rechazo | 5 estados (§3.8) | convergencia + SNR ≥ 5 + paso ≤ 5√g px | ninguno explícito |
| imagen | e⁻ | e⁻ | ADU crudos (la posición es igual, §3.0) |

---

## 4. Formulación matemática (exacta respecto del código)

**Variables:**
- $I_t(i,j)$ es la imagen del cuadro $t$ en fotoelectrones, con $i$ la fila y $j$ la columna, en píxeles enteros;
- $\mathbf p_{ij} = (j, i)$ es el centro del píxel, en px;
- $A_t(i,j)$ son los ADU crudos;
- $g$ [e⁻/ADU] es la ganancia y $o$ [ADU] el offset.

**Conversión de la cámara:**

$$
I_t(i,j) = g\,\bigl(A_t(i,j) - o\bigr), \qquad g = 0.45\ \text{e}^-/\text{ADU},\quad o = 97.75\ \text{ADU}.
$$

**Semilla** (`single-object`). Sea $\mathcal D_t$ el conjunto de detecciones de la red en el cuadro $t$, con posición $\mathbf q_d$ [px] y confianza $\kappa_d$, y sea $a_t$ la elegida por la asociación:

$$
G_t = \{d \in \mathcal D_t : \lVert \mathbf q_d - \mathbf q_{a_t}\rVert \le r_g\},\qquad
\mathbf c_t^{(0)} = \frac{\sum_{d\in G_t} \kappa_d\, \mathbf q_d}{\sum_{d\in G_t} \kappa_d}.
$$

**Iteración** $k = 0, 1, \dots, K-1$. Distancia de cada píxel a la estimación actual:

$$
\rho_{ij}^{(k)} = \bigl\lVert \mathbf p_{ij} - \mathbf c^{(k)} \bigr\rVert .
$$

Disco de señal y anillo de fondo:

$$
\mathcal R^{(k)} = \{(i,j) : \rho_{ij}^{(k)} \le r\},\qquad
\mathcal A^{(k)} = \{(i,j) : r + \delta_1 < \rho_{ij}^{(k)} \le r + \delta_2\}.
$$

Fondo local:

$$
b^{(k)} = \operatorname*{mediana}_{(i,j)\in\mathcal A^{(k)}} I(i,j).
$$

Pesos y flujo:

$$
w_{ij}^{(k)} = \max\!\bigl(I(i,j) - b^{(k)},\, 0\bigr)\;\mathbb 1\!\left[(i,j)\in\mathcal R^{(k)}\right],\qquad
S^{(k)} = \sum_{i,j} w_{ij}^{(k)} .
$$

Actualización del centro:

$$
\mathbf c^{(k+1)} = \frac{1}{S^{(k)}} \sum_{i,j} w_{ij}^{(k)}\, \mathbf p_{ij} .
$$

**Parada:**
- si $\lVert \mathbf c^{(k+1)} - \mathbf c^{(k)}\rVert < \varepsilon$, se devuelve $\hat{\mathbf c} = \mathbf c^{(k+1)}$ junto con $S^{(k)}$, $b^{(k)}$ y $n^{(k)} = |\mathcal R^{(k)}|$, como convergido;
- si $\mathcal A^{(k)} = \varnothing$ o $S^{(k)} \le 0$, falla;
- si $k$ llega a $K$, se devuelve como no convergido.

Constantes: $\delta_1 = 3$ px, $\delta_2 = 8$ px, $\varepsilon = 10^{-4}$ px, $K = 50$.

**Condición de punto fijo** **[interpretación]**: el resultado $\hat{\mathbf c}$ satisface, salvo $\varepsilon$,

$$
\sum_{(i,j)\in\mathcal R(\hat{\mathbf c})} \max\!\bigl(I(i,j) - b(\hat{\mathbf c}), 0\bigr)\,\bigl(\mathbf p_{ij} - \hat{\mathbf c}\bigr) = \mathbf 0 .
$$

Es decir, $\hat{\mathbf c}$ es el primer momento normalizado (*center of mass*) de la intensidad sobre el fondo dentro del disco **centrado en sí mismo**.

**Relación con *mean shift*** **[interpretación]**: con $b$ fijo, la iteración es un *mean shift* con núcleo plano de radio $r$. Sus puntos fijos son puntos estacionarios de la imagen sobre el fondo suavizada con un núcleo de Epanechnikov de radio $r$ (Comaniciu y Meer, 2002). En consecuencia:
- si las manchas de una estructura están separadas bastante menos que $r$, hay un único máximo cerca de su centro de luz: en Yeast6_1, lóbulos a 3.4–4.4 px con $r = 6$;
- si están separadas más que $\sim r$, la iteración puede quedarse en una sola mancha, según la semilla. Es la razón física de que $r$ tenga que encerrar todo el núcleo.

**Rechazo en `single-object`:**

$$
\text{imagen\_ambigua} \iff \neg\,\text{convergió} \;\lor\; \lVert \hat{\mathbf c}_t - \mathbf c_t^{(0)}\rVert > r_g .
$$

**SNR y aceptación en la variante clásica:**

$$
\mathrm{SNR} = \frac{S}{\sqrt{S + \max(b,0)\,n}} ,
$$

donde la varianza es la de Poisson de la señal más la del fondo dentro del disco, y se desprecia el ruido de lectura. El cuadro se acepta si

$$
\text{convergió} \;\land\; \mathrm{SNR}\ge 5 \;\land\; \lVert \hat{\mathbf c}_t - \hat{\mathbf c}_{t'}\rVert \le 5\sqrt{t - t'}\ \text{px},
$$

con $t'$ el último cuadro aceptado.

**Coordenadas del espejo.** Se usan $\Delta$ [nm/px], el azimut $\phi$ de la normal lateral $\hat{\mathbf m} = (\cos\phi, \sin\phi)$, la dirección de la línea $\hat{\mathbf t} = (-\sin\phi, \cos\phi)$ y un punto $\mathbf p_0$ de la línea:

$$
s = \Delta\,(\mathbf p - \mathbf p_0)\cdot\hat{\mathbf m},\qquad
t = \Delta\,(\mathbf p - \mathbf p_0)\cdot\hat{\mathbf t}\quad [\text{nm}].
$$

**Compuerta geométrica del reflejo.** Con $\beta$ el ángulo del espejo medido desde el eje óptico:

$$
L_{\min} = 2\cos\beta\,\max\!\bigl(0,\; s\cos\beta + z_\text{lo}\sin\beta\bigr),\qquad
\text{buscar reflejo} \iff L_{\min} \le (r + m)\,\Delta .
$$

Constantes: $z_\text{lo} = -2500$ nm, $m = 3$ px.

**Mancha que invalida el cuadro (`solapa_reflejo`).** Una mancha clásica $k$, con $(s_k, t_k)$ y posición $\mathbf p_k$, invalida el cuadro si cumple **las cuatro** condiciones:
- $\text{snr}_k \ge 4.5$;
- $|t_k - t_c| < k_t\,\sigma_t$ y $s_c - s_k > 200$ nm;
- $\lVert\mathbf p_k - \hat{\mathbf c}\rVert < r+m$;
- $\min_{d\in G_t}\lVert \mathbf p_k - \mathbf q_d\rVert > 1.5$ px.

Constantes: $k_t = 3$, $\sigma_t = 150$ nm.

**z triangulada (provisional)**, solo como diagnóstico. Con $s_M = (s_R + s_F)/2$ y $L = s_R - s_F$:

$$
z = -\frac{s_M}{\tan\beta} + \frac{L}{2}\tan\beta .
$$

**Unidades físicas:**

$$
X = \Delta\,\hat c_x,\quad Y = \Delta\,\hat c_y\quad[\text{nm}],\qquad \Delta = 98.4848\ \text{nm/px};\qquad
x_\text{ImageJ} = \hat c_x + 0.5\ \text{px}.
$$

---

## 5. ¿Qué se está estimando?

**[código + interpretación]**

| candidato | ¿es lo que hace el código? | explicación |
|---|---|---|
| centroide ponderado por intensidad | **sí** | primer momento de $\max(I-b,0)$ en un disco |
| centroide geométrico | no | el centroide geométrico del disco es, por construcción, su propio centro (la estimación anterior); no aporta información |
| máximo de intensidad | no (para el centro de luz) | los máximos solo se usan para **sembrar**: picos de la DoG en el par clásico y en el detector de manchas, máximos 3D del volumen de la red en las detecciones |
| centro de un ajuste gaussiano | no (para el centro de luz) | el ajuste gaussiano 2D (`ajustar_gaussiana`, ventana de 11 × 11, gaussiana isótropa + constante) solo posiciona las **manchas clásicas**; con ellas se elige la ROI de Yeast6_1, se buscan reflejos y se siembra el centroide del reflejo, que vuelve a la posición del ajuste si el centroide no converge o se aleja más de $r$ (`seguimiento_clasico.py:123-125`) |
| combinación | **sí, en la cadena completa** | la red identifica y siembra; el centroide iterativo estima. La posición del **reflejo** puede ser un centroide o, como respaldo, el centro de un ajuste gaussiano |

### Diferencias físicas entre estas cantidades

**[interpretación, estándar]**
- **Centroide ponderado (centro de luz)**:
  - es el primer momento de la distribución de fotones detectados dentro de la ventana;
  - para una PSF centrosimétrica, con fondo uniforme bien restado y ventana centrada, coincide en esperanza con la posición del emisor;
  - para un patrón asimétrico (lóbulos, polarización, desenfoque, recorte de pupila por el espejo) o para **varias fuentes**, da el «baricentro luminoso», que **no es** la posición de ningún emisor;
  - es sensible a todo lo que entra en la ventana: anillos, halo del reflejo, autofluorescencia y gradientes de fondo.
- **Centroide geométrico**: el centro de la región, sin pesos. Mide dónde está el ROI, no la luz; solo es informativo si el ROI se define por umbral sobre la imagen (segmentación).
- **Máximo de intensidad**:
  - es la moda del patrón, con resolución de un píxel salvo interpolación;
  - es muy ruidoso con pocos fotones;
  - en un patrón con varias manchas salta entre ellas: es el mismo problema de la detección por mancha que motivó `single-object`.
- **Centro de un ajuste gaussiano**:
  - es la posición de máxima verosimilitud (o de mínimos cuadrados) **bajo el modelo** de una gaussiana;
  - es casi óptimo para una PSF compacta y simétrica;
  - con una PSF real no gaussiana (núcleo de varias manchas, anillos de la aberración esférica) está sesgado hacia la mancha dominante;
  - un ajuste de 1 gaussiana en Yeast6_1 queda a 1.6–1.8 px del centroide de $r=10$ **[medido]** (`figuras/diagnostico_lobulo_yeast6_1/diagnostico_lobulo_resumen.csv`, columna `g1_a_c10_px`).

---

## 6. Parámetros y unidades

| símbolo | nombre en el código | valor (Yeast6_1) | unidad | origen / justificación | archivo:línea |
|---|---|---|---|---|---|
| $r$, $r_\text{luz}$ | `r_luz_px` / `r_px` | 6 | px (591 nm) | encierra el núcleo medido (lóbulos a ≤ 4.4 px, σ ≈ 1.3 px) | `tracking_objeto.py:63`, `seguimiento_clasico.py:36` |
| $\delta_1$, $\delta_2$ | literales | 3, 8 | px | anillo de fondo $(r+3, r+8]$ = (9, 14] px; heredado de `analisis_datos_reales.centroide` | `seguimiento_clasico.py:54` |
| $\varepsilon$ | literal | $10^{-4}$ | px | tolerancia de convergencia | `seguimiento_clasico.py:64` |
| $K$ | `iters` | 50 | iteraciones | máximo | `tracking_objeto.py:66`, `seguimiento_clasico.py:39` |
| $r_g$ | `r_grupo_px` | 5 | px (492 nm) | mínimo del histograma de distancias en Yeast6_1 | `tracking_objeto.py:62` |
| $m$ | `margen_reflejo_px` | 3 | px | región del reflejo = $r + m$ = 9 px | `tracking_objeto.py:64` |
| $z_\text{lo}$ | `z_lo_nm` | −2500 | nm | borde inferior del rango axial de la red | `tracking_objeto.py:65` |
| $k_t\,\sigma_t$ | `k_t`, `sigma_t_nm` | 3 × 150 | nm | tolerancia epipolar en $t$ (la de `tracking_single`) | `tracking_objeto.py:69`, `seguimiento_clasico.py:40-41` |
| $\Delta s_{\min}$ | `ds_min_nm` / `L_min_nm` | 200 | nm | separación mínima real–reflejo | `tracking_objeto.py:69`, `seguimiento_clasico.py:42` |
| $L_\text{max}$ | `L_max_nm` | 9000 | nm | separación máxima del reflejo (clásico) | `seguimiento_clasico.py:43` |
| snr de manchas | `snr_min_manchas` | 4.5 | adim. | pico DoG / ruido robusto | `seguimiento_clasico.py:44` |
| $u$ | `umbral_posterior` | 0.9 | probabilidad | aceptación de la asociación | `figuras/tracking_single/tracking_single_parametros.yaml` |
| SNR mínima (clásico) | `snr_min` | 5 | adim. | aceptación de la variante clásica | `seguimiento_clasico.py:37` |
| paso máximo (clásico) | `paso_max_px` | 5 | px por cuadro, × √g | aceptación de la variante clásica | `seguimiento_clasico.py:38` |
| $g$ | `gain` | 0.45 | e⁻/ADU | medida (transferencia de fotones) | `origen.yaml`, `resultados_psf_real.md:117` |
| $o$ | `offset` | 97.75 | ADU | medida (nivel oscuro) | ídem, `:115` |
| $\sigma_\text{lect}$ | `read_noise` | 2.9 | ADU rms | medida; **no** entra en el centro de luz ni en su SNR | ídem, `:116` |
| $\Delta$ | `pixel_nm` | 98.4848 | nm/px | 6.5 µm / 66 | `tracking.yaml` |
| $\beta$ | `espejo_angulo_eje_deg` | 45 | grados | **supuesto** (el de A45; medido 38–45) | `origen.yaml` |
| $\phi$ | `espejo_orientacion_deg` | −169.95 | grados | del par clásico | `origen.yaml` |
| $\mathbf p_0$ | `espejo_punto_px` | (79.10, 53.28) | px (ventana) | línea en el borde de la franja: **supuesto** | `origen.yaml` |
| $\Delta t$ | `dt_s` | 0.1 | s | metadatos (exposición de 100 ms) | `origen.yaml` |

---

## 7. Comparación con ImageJ

### Definiciones de ImageJ

Fuente: ImageJ User Guide 1.46r, §30.7 *Set Measurements*, https://imagej.net/ij/docs/guide/146-30.html, consultada el 2026-11-26:
- ***Centroid*** (columnas X, Y): «The center point of the selection». Es el promedio de las coordenadas $x$, $y$ de todos los píxeles de la selección, **sin ponderar**.
- ***Center of Mass*** (columnas XM, YM): «the brightness-weighted average of the x and y coordinates [of] all pixels in the image or selection»; son «the first order spatial moments» divididos por el de orden cero.
- ***Min & Max Gray Value***: «Minimum and maximum gray values within the selection». Da **valores**, no la posición del máximo; la posición del máximo se obtiene, por ejemplo, con *Process › Find Maxima*.

Lo que esa página **no dice** **[no disponible]**:
- si el *Center of Mass* resta algún fondo (la definición no lo menciona);
- la convención de origen subpíxel; solo indica que, por defecto, el origen está en la esquina superior izquierda.

La equivalencia $x_\text{ImageJ} = x + 0.5$ está documentada en el repositorio (`simulador_psf/config.py:54-55`), no en esa página.

### Comparación

| aspecto | ImageJ *Center of Mass* | centro de luz del repositorio |
|---|---|---|
| pesos | intensidad cruda $I$ (valores calibrados si hay calibración de densidad) | $\max(I - b, 0)$ |
| fondo | no se resta (según la definición publicada) | mediana local del anillo (9, 14] px, recalculada en cada iteración |
| región | ROI fijo dibujado por el usuario (cualquier forma) | disco de 6 px **centrado en el propio resultado** (iterativo) |
| iteración | una sola evaluación | punto fijo, $\varepsilon = 10^{-4}$ px, ≤ 50 iteraciones |
| coordenadas | origen en la esquina superior izquierda; píxel $j$ en $[j, j+1)$ → centro en $j+0.5$ | centro del píxel en $j$ |
| unidades | px o unidades calibradas con *Set Scale* | px, convertidos con 98.4848 nm/px |
| rechazo | ninguno | estados de §3.8 |

### Equivalencia exacta

**[interpretación]**: el resultado del repositorio es un *Center of Mass* de ImageJ medido sobre la imagen $\max(I - b, 0)$, con un ROI circular de radio 6 px centrado en el resultado y $b$ igual a la mediana del anillo (9, 14] px. Entonces $\text{XM} = \hat c_x + 0.5$ e $\text{YM} = \hat c_y + 0.5$ (px sin calibrar).

Para reproducirlo a mano en ImageJ haría falta:
1. restar el fondo local;
2. llevar a 0 los valores negativos;
3. medir el *Center of Mass* en el círculo;
4. recentrar el círculo y repetir hasta que no cambie.

### Sesgo si se usa ImageJ sin restar el fondo

**[interpretación, con números medidos en Yeast6_1]**. Con un fondo uniforme $b$ que no se resta, la media ponderada mezcla la señal con el centroide geométrico del ROI:

$$
\mathbf c_\text{IJ} = \frac{S\,\hat{\mathbf c} + b\,n\,\mathbf c_\text{ROI}}{S + b\,n} .
$$

En Yeast6_1, con $b \approx 16.8$ e⁻/px, $n \approx 113$ px y $S \approx 3200$ e⁻ (medianas, §10), el fondo pesa $b n/(S + b n) \approx 0.37$.

Consecuencia: el *Center of Mass* de ImageJ en un círculo de 6 px **sin restar el fondo** se desplazaría hacia el centro del ROI un 37 % de la distancia entre el ROI y el centro de luz. Con un ROI bien centrado el efecto es pequeño; con uno mal centrado, no.

**Centroid** y **máximo**: ninguno de los dos es lo que calcula el repositorio (§5).

---

## 8. Metodología de Alex Castelblanco

### Qué hay en el repositorio

- **No hay** ningún documento, artículo ni código de Castelblanco dentro del repositorio **[código]**: `grep` de «Castelblanco» sin resultados.
- **Sí hay:**
  - menciones a «datos de Alex» / «microscopio de Alex» / «tesis de Alex»: `figuras/analisis_datos_reales.py:2-3`, `simulador_psf/config.py:97`, `resultados/resultados_recorte_pupila.md:5`;
  - la ruta de los datos `/home/decar/Datos Alex/`.
- **Yeast6_1 es una adquisición suya** (Micro-Manager, usuario «SPIM», 2026-02-04; `resultados/resultados_multideteccion_yeast6_1.md:15`).

### Qué hay fuera del repositorio

`/home/decar/Downloads/Light sheet microscopy with extended.pdf`. Es la tesis de maestría *Light sheet microscopy with extended depth of field for live-cell diffusion measurements*, de Alex Artemis Castelblanco Villalobos (Uniandes, 2026, 80 pp.). La leí con `pdftotext`. Las páginas citadas son del PDF.

**Lo que describe** **[verificado en el PDF]**:

1. **Seguimiento** (p. 80, §8.1.9 *Offline particle tracking using TrackMate*):
   - usó el plugin **TrackMate** de ImageJ «both on the real image and the virtual reflection»;
   - con el «Hessian speck detection algorithm» emparejado con el algoritmo LAP de reconstrucción de pistas;
   - «estimated blob radius was set to 0.6 microns» y «maximum linking distance allowed was 1 micron».

   La p. 47 (§4.2, fotoblanqueo) menciona el «Hessian particle detection algorithm». La p. 48 (§4.3) lo repite «coupled with the Linear Assigned Problem (LAP) algorithm», con pistas de ≥ 50 cuadros.
2. **Preprocesamiento** (pp. 38–39, §3.1):
   - corrección de ganancia lineal y campo plano con corriente oscura (ec. 3.1.1);
   - recortes de cada canal «based on local intensity maxima or optional Clearfield images»;
   - *histogram matching* entre canales;
   - alineación por correlación cruzada en Fourier (ec. 3.1.2).

   El diagrama de la Fig. 12C tiene un bloque «Center of mass fluorescent feature detection» dentro de ese flujo de **recorte y alineación de canales**.
3. **«Center of mass»** aparece además en la alineación de la máscara del SLM: «the radius Δr between the center of mass of both PSFs» (p. 77, Fig. 24).
4. **Precisión de localización** (p. 70, §8.1.1): escribe

   $$\sigma_x^2 = \frac{s_a^2}{N} + \frac{8\pi s_a^4 b^2}{a^2 N^2}, \qquad s_a^2 = s^2 + \frac{a^2}{12},$$

   con $s$ el ancho de la PSF, $a$ el píxel, $N$ los fotones y $b$ el ruido de fondo. Reporta 0.2 / 0.08 / 0.06 µm (canal L / R / doble).
5. **Óptica**: aberración esférica $Z_4^0$ con amplitud máxima $1.5\pi$ (p. 45). Coincide con la `amp_esferica` = 4.712 rad = $1.5\pi$ del simulador.
6. **Código**: «available "as is" in the corresponding GitHub repository» (p. 59), sin dirección. No hay copia en este repositorio.

**Lo que no describe** **[no disponible]**:
- cómo TrackMate obtiene la posición subpíxel de cada mancha, ni si activó una opción de localización subpíxel;
- el umbral de calidad del detector Hessiano;
- si las posiciones de las trayectorias son centros de masa, máximos o ajustes;
- cómo se obtiene la z a partir del par real/reflejo, si existe una fórmula explícita (no la encontré en el texto extraído).

La página de TrackMate sobre el detector Hessiano (https://imagej.net/plugins/trackmate/detectors/hessian-detector) dice que se basa en el determinante de la matriz Hessiana. **No dice** cómo se obtiene la posición ni si hay refinamiento subpíxel.

**Conclusión:**
- **No hay información suficiente para determinar la metodología exacta de localización de Castelblanco.** No se debe afirmar que usó un centro de masa, un ajuste gaussiano ni el máximo.
- **Lo verificable:** detección Hessiana de TrackMate con un radio de 0.6 µm y enlace LAP, aplicados por separado al real y al reflejo.
- **Diferencias seguras con el repositorio:**
  - su detector responde a la curvatura de la imagen filtrada a la escala de 0.6 µm (~6 px), mientras que el repositorio usa un primer momento de la intensidad sin fondo;
  - él aplicó la corrección de campo plano; el repositorio no.
- **Para documentar la comparación con rigor** haría falta su código o su archivo de configuración de TrackMate (el XML de la sesión, que guarda todos los parámetros del detector). Una fuente directa sería preguntarle a él o al grupo de Biofísica.

---

## 9. Validación existente

### 9.1 Emisores puntuales simulados

- **Conjunto:** semilla 11, «independiente», 32 secuencias de 100 cuadros, 3198 cuadros evaluables.
- **Configuración:** célula, espejo, PSF esférica de $1.5\pi$, `anillos_hacia_objetivo = True` y recorte de pupila del real y del reflejo. **Sin desenfoque de movimiento** (`t_exp_s = None`).
- **Fuente:** `figuras/single_objeto/puntual_metricas.csv`, `puntual_por_secuencia.csv` y `figuras/seguimiento_clasico_single/sim_metricas.csv`.

**Referencia verdadera:** la posición GT del emisor real en cada cuadro (`figuras/tracking_single_sim.py:202-208`). Un cuadro es evaluable si el emisor está en el FOV y en el rango de z de la red.

**Métricas** (`figuras/single_objeto.py:221-236`):
- «correcto» = a ≤ 150 nm lateral;
- cobertura = correctos / evaluables;
- precisión = correctos / con posición;
- RMSE lateral **solo de los correctos**;
- «distancia mediana» = mediana de las medianas por secuencia.

| método | con posición | correctos | cobertura | precisión | RMSE lateral | dist. mediana |
|---|---|---|---|---|---|---|
| single A45 / P3 | 3017 / 3023 | 3016 / 3022 | 0.943 / 0.945 | 1.000 | 22.9 / 22.8 nm | 17 nm |
| single-object A45 / P3 | 2819 / 2825 | 2416 / 2422 | 0.755 / 0.757 | 0.857 | 65.4 / 65.5 nm | 59 nm |
| centroide clásico $r=6$ (ROI = GT ± 2 px) | 2961 | 2109 | 0.659 | 0.712 | 72.2 nm | 82 nm |
| centroide clásico $r=4$ / $r=10$ | — | — | 0.718 / 0.477 | 0.872 / 0.522 | 62.5 / 85.2 nm | — |

**Estados de single-object (por modelo, 3200 cuadros)** **[auditoría, recontados del CSV]**:

| estado | A45 | P3 |
|---|---|---|
| aceptado | 2821 | 2827 |
| solapa_reflejo | 129 | 129 |
| imagen_ambigua | 69 | 69 |
| sin_detecciones | 172 | 164 |
| sin_asignar | 9 | 10 |
| ambiguo | 0 | 1 |

`resultados_single_objeto.md` dice «258 … y 138»: son las sumas de los dos modelos.

**Clásico $r=6$ frente a A45 + single** (IC 95 % por bootstrap pareado de secuencias; `sim_comparaciones.csv`):
- cobertura −0.28 [−0.40, −0.18];
- RMSE lateral +49 nm [+43, +55].

**Lectura:**
- con un emisor puntual, el centro de luz **localiza peor que la red**;
- `resultados_diagnostico_lobulo_yeast6_1.md` §4.1 atribuye la causa a los anillos de la PSF y al halo del reflejo cercano dentro del disco y del anillo de fondo (cobertura 0.05 con el reflejo visible a < 10 px);
- la cobertura no cae con los fotones (0.67 / 0.85 / 0.86 por tercil).

### 9.2 Grupos de emisores simulados

- **Conjunto:** 12 secuencias × 40 cuadros = 480 cuadros (semilla 20261125, `figuras/single_objeto.py:277-316`).
- **Escena:** 2 o 3 emisores puntuales separados 3.5–5 px, con 5000–15000 fotones cada uno y z alrededor de −1, 0 o +1 µm (± 150 nm).
- **Render:** `PSFRecortada` de A45 con recorte, reflejos de cada emisor ($\beta = 45°$, ratio 0.7) y cámara y geometría de la ventana de Yeast6_1.
- **Fondo y movimiento:** fondo uniforme de 5–12 e⁻/px; el grupo difunde con $D = 0.08$ µm²/s.

**Referencia verdadera** **[código, `single_objeto.py:307`]**: el centro de luz **por construcción**, es decir la media de las posiciones de los emisores ponderada por sus fotones, $\mathbf c = \sum_k N_k \mathbf p_k / \sum_k N_k$. Coincide con la trayectoria `c0[t]`.

| método | con posición | correctos | cobertura | precisión | RMSE lateral | dist. mediana |
|---|---|---|---|---|---|---|
| single A45 / P3 | 375 / 349 | 0 | 0.000 | 0 | — | 252 / 264 nm |
| **single-object A45 / P3** | 453 / 450 | 437 / 434 | **0.910 / 0.904** | **0.965 / 0.964** | **41.3 / 41.3 nm** | 27 nm |
| centroide clásico $r=6$ (ROI = GT del cuadro 0 + (1, −1) px) | 479 | 470 | 0.979 | 0.981 | 46.5 nm | 28 nm |

**Estados de single-object (480 cuadros)** **[auditoría]**:
- A45: 453 aceptados, 22 ambiguos, 3 solapa_reflejo y 2 imagen_ambigua, es decir 5.6 % de huecos;
- P3: 450, 25, 3 y 2, es decir 6.3 % de huecos;
- la mediana de `n_grupo` es igual al número verdadero de emisores en cada secuencia (`grupos_por_secuencia.csv`).

**Precisión sobre la ROI del clásico:** el docstring dice «desplazado 1.5 px», pero el código usa $(+1, -1)$ px, es decir 1.41 px (`single_objeto.py:365`). La ROI sale **del GT**.

### 9.3 Comparación con el centroide clásico

- **Es el mismo estimador.** Las diferencias vienen de la semilla y de los criterios de aceptación (§3.11).
- **Puntuales:** single-object cubre más (0.76 frente a 0.66) y con menor RMSE (65 frente a 72 nm), porque deja huecos donde la región es ambigua o incluye el reflejo. Esta diferencia no tiene un intervalo de confianza calculado en el repositorio.
- **Grupos:** el clásico cubre más (0.98 frente a 0.91), porque no pasa por la asociación, pero usa una ROI tomada del GT; su RMSE es algo mayor (46.5 frente a 41.3 nm). Tampoco hay intervalo de confianza para esta diferencia.

### 9.4 Yeast6_1 (adquisición experimental, sin GT)

**Fuente:** `figuras/single_objeto/yeast_comparacion.csv`, `yeast_grupos_z.csv`, `figuras/seguimiento_clasico_single/yeast_descriptivo.csv` y `localizacion/datos/yeast6_1_objeto/auto/cuadros_objeto_{a45,p3}.csv`.

**Referencia:** **no hay GT.** Se compara con el «par clásico» (centroide $r=10$, `analisis_datos_reales.py`), que es **otra estimación del mismo tipo**: coincidir con él es consistencia, no exactitud.

| | single A45 | centroide clásico $r=6$ | **single-object A45 / P3** |
|---|---|---|---|
| cuadros con posición (de 100) | 92 | 99 | **95 / 95** |
| rechazados | 8 | 1 (cuadro 48) | 5: 42 `sin_asignar`, 48 `imagen_ambigua`, 91–93 `ambiguo` |
| paso máximo entre cuadros | 5.2 px | 3.8 px | 3.8 px |
| distancia al centroide $r=6$, mediana (0–99 / 60–80) | 2.4 / 3.2 px | 0 | 0 / 0 |
| distancia al par $r=10$, mediana (0–99 / 60–80) | 1.25 / 2.71 px | 1.22 / 0.67 px | 1.34 / 0.67 px |
| detecciones de la red por grupo | — | — | 1 (37 cuadros), 2 (33), 3 (10), 4 (13), 6 (2) [A45] |

**Lo que agrega esta auditoría** **[auditoría]**:
- **Coincidencia con el clásico:** single-object y el clásico $r=6$ coinciden en 69 de 95 cuadros (diferencia $<10^{-3}$ px). En 26 difieren; en 6 de ellos por más de 0.1 px, con un máximo de 0.37 px (36 nm). Es la sensibilidad del punto fijo a la semilla (§10).
- **Ruido de localización:** no hay medida válida. Por la ordenada del MSD sale negativa, recortada a 0, para todos los centroides. No se usa (`resultados_diagnostico_lobulo_yeast6_1.md` §4.2).
- **Sistemático según el estimador:** $r = 4$, 6 y 10, o un ajuste de 1 gaussiana, dan puntos separados 1.1–2.0 px en mediana, es decir **~100–200 nm** (`diagnostico_lobulo_resumen.csv`). Es la mejor cota disponible de la incertidumbre **de definición** del «centro».

### 9.5 Tests

**[código]**:
- `tracking/tests/test_tracking.py:258-271`: dos lóbulos gaussianos simétricos (σ = 1.3 px, separados 4.1 px) más una mancha lejana 3 veces más brillante. El centroide $r=6$ queda a $<0.05$ px del centro y estima el fondo a $\pm0.5$.
- `localizacion/tests/test_tracking_objeto.py:51-62`: un objeto de dos manchas con flujo 2:1 separadas 4 px. El centro queda a $<0.15$ px del centro de luz, `n_grupo` = 2 y la z se reporta como rango.

Los dos tests son sin ruido de Poisson y con fondo uniforme.

---

## 10. Verificaciones hechas en esta auditoría

Solo lectura. Los scripts están en el *scratchpad* de la sesión, no en el repositorio.

Sobre los 95 cuadros aceptados de single-object (A45) en Yeast6_1, con la imagen en e⁻:

| cantidad | mín. | mediana | máx. |
|---|---|---|---|
| iteraciones hasta converger (sembrando en el ancla) | 3 | 5 | 12 |
| fondo $b$ [e⁻/px] | 8.7 | 16.8 | 28.0 |
| flujo $S$ en el disco [e⁻] | 1276 | 3199 | 6563 |
| píxeles del disco / del anillo | 110 / 358 | 113 / 361 | 116 / 365 |
| SNR del disco (fórmula de §4) | 26.6 | 44.6 | 67.5 |
| parte truncada en cero [e⁻] | 0.5 | 17.6 | 41.0 |

**Dependencia de la semilla.** Sembré desde 24 puntos a 1, 2 y 3 px del resultado guardado (8 direcciones):
- la dispersión máxima del punto fijo resultante es de **0.015 px en mediana, 0.12 px en el percentil 90 y 0.37 px como máximo**;
- 3 de 2280 arranques no convergieron.

**Por qué ocurre** **[interpretación]**: la pertenencia de cada píxel al disco es binaria, así que el punto fijo no es único a escala subpíxel. A eso se suma la convergencia lenta cuando el patrón es plano.

**Invariancia a la cámara:** el resultado sobre ADU crudos es idéntico al resultado en e⁻.

**Separación real–reflejo en Yeast6_1:** 40.9–54.3 px (`localizacion/datos/yeast6_1/clasico.csv`).

---

## 11. Limitaciones

### Físicas

1. **El centro de luz no es la posición del emisor.** Para un patrón asimétrico o para varias fuentes es el baricentro de los fotones dentro de la ventana. En Yeast6_1 la imagen de la partícula no la reproduce el modelo de emisor puntual con la PSF esférica: parte no axisimétrica de 0.13–0.23 frente a $\le 0.044$ del modelo (`resultados_psf_esferica_yeast6_1.md`). Por lo tanto, la relación entre el centro de luz y la posición física **no está determinada**.
2. **Dependencia del radio $r$.** El centro cambia 1–2 px (~100–200 nm) entre $r = 4$, 6 y 10. Esa es la incertidumbre de definición, mayor que cualquier error estadístico.
3. **Fondo local constante.** No modela el gradiente de autofluorescencia de la célula (10–17 e⁻/px cerca, 2.3 lejos). Un gradiente dentro del disco sesga hacia el lado más brillante **[hipótesis; no cuantificado]**.
4. **Contaminación sin mancha.** El halo del reflejo, los anillos de la aberración esférica u otra estructura difusa dentro del disco o del anillo **no se detectan** si no forman una mancha. Es la causa documentada de la cobertura de 0.05 con el reflejo cerca en simulación. En Yeast6_1 el reflejo está a ≥ 41 px y no interviene.
5. **Recorte de pupila por el espejo.** Vuelve asimétrica la PSF del real y del reflejo, lo que desplaza su centroide respecto del emisor. El repositorio midió el efecto en el reflejo (`resultados/memoria_tecnica_completa_proyecto.md:399, 418`), pero no para el centro de luz del real.
6. **Desenfoque de movimiento.** Yeast6_1 tiene 100 ms de exposición; el centro de luz estima la posición promedio durante ese tiempo. Las simulaciones de validación **no** tienen desenfoque de movimiento.
7. **La referencia de los grupos simulados es idealizada.** La media ponderada por fotones no incluye la luz del reflejo ni la asimetría por el recorte de pupila. Tampoco incluye la fracción del halo que cae fuera del disco, distinta según la z de cada emisor. El RMSE de 41 nm mide la recuperación de **esa** cantidad, no de un centro de luz «óptico».
8. **Sin corrección de campo plano.** No se corrige la no uniformidad de la respuesta por píxel, que Castelblanco sí corrigió.

### Computacionales y metodológicas

1. El punto fijo depende de la semilla a escala subpíxel (§10): mediana 0.015 px y máximo 0.37 px.
2. **El RMSE se calcula solo sobre los aciertos** (≤ 150 nm). Está condicionado y acotado por construcción, así que siempre hay que leerlo junto con la cobertura.
3. **$r_\text{grupo}$ se eligió con los mismos datos de Yeast6_1** en que se usa: hay circularidad leve. El valor de $r_\text{luz}$ = 6 viene de la medida del núcleo en ese mismo archivo.
4. **`single-object` no tiene umbral de SNR.** Un cuadro débil se acepta si la asociación lo acepta y el centroide converge.
5. **No hay una incertidumbre por cuadro** (ni CRLB del centroide ni bootstrap). La ordenada del MSD no sirvió.
6. **Bordes de la imagen.** No hay tratamiento explícito: si el disco o el anillo se salen, se truncan en silencio. En Yeast6_1 el objeto está a ≥ 18 px del borde.
7. **La métrica de «saltos» > 2.5 px** es comparable al paso rms 2D verdadero de $D = 0.08$ µm²/s a 10 Hz ($\sqrt{4D\Delta t} \approx 1.8$ px). Por eso en los grupos cuenta sobre todo la difusión real (86 «saltos» en 449 cuadros para A45) y no es un diagnóstico de error.
8. **La geometría del espejo de Yeast6_1** ($\beta$, la línea) está supuesta. Afecta a la compuerta del reflejo y a la z triangulada, no a la posición lateral.

---

## 12. Propuesta de redacción para la metodología de la tesis

> **Estimación del centro de luz.** En la adquisición Yeast6_1 la partícula no produce la imagen de un emisor puntual: su núcleo se fragmenta en dos o tres manchas compactas, y la red de localización devuelve una detección por mancha. Por ello no se reporta la posición de una detección individual, sino el *centro de luz* de la estructura, definido como el primer momento de la intensidad por encima del fondo local en una ventana circular centrada en el propio estimador.
>
> Las imágenes se convierten a fotoelectrones, $I = g(A - o)$, con la ganancia ($g = 0.45$ e⁻/ADU) y el offset ($o = 97.75$ ADU) medidos en la propia adquisición; la posición estimada no depende de esta calibración. En cada cuadro, la asociación temporal (camino de máxima verosimilitud sobre las detecciones de la red) identifica la estructura, y las detecciones a menos de $r_g = 5$ px de la elegida se agrupan como parte de ella. La semilla $\mathbf c^{(0)}$ es el centro de ese grupo ponderado por la confianza de la red. A partir de ella se itera
>
> $$\mathbf c^{(k+1)} = \frac{\sum_{\mathbf p \in \mathcal R^{(k)}} \max\bigl(I(\mathbf p) - b^{(k)}, 0\bigr)\,\mathbf p}{\sum_{\mathbf p \in \mathcal R^{(k)}} \max\bigl(I(\mathbf p) - b^{(k)}, 0\bigr)} ,$$
>
> donde $\mathcal R^{(k)}$ es el conjunto de píxeles cuyo centro dista $\le r = 6$ px (0.59 µm) de $\mathbf c^{(k)}$, y $b^{(k)}$ es la mediana de la intensidad en el anillo $9 < \lVert \mathbf p - \mathbf c^{(k)} \rVert \le 14$ px. La iteración se detiene cuando el desplazamiento es menor que $10^{-4}$ px, con un máximo de 50 iteraciones. En Yeast6_1 converge en 3 a 12 iteraciones.
>
> El cuadro se descarta y se deja como hueco en cualquiera de estos casos:
> - la asociación es ambigua (probabilidad posterior < 0.9);
> - el estimador no converge o se aleja más de 5 px de la semilla;
> - una mancha compatible con el reflejo especular (sobre la línea epipolar del centro, del lado del espejo) cae a menos de 9 px del centro.
>
> Las posiciones se convierten a unidades físicas con 98.48 nm/px (6.5 µm / 66×).
>
> Este estimador equivale a la medida *Center of Mass* de ImageJ aplicada a la imagen sin fondo local y truncada en cero, en un ROI circular recentrado iterativamente (con el desplazamiento de convención $x_\text{ImageJ} = x + 0.5$ px). Difiere del *Centroid* de ImageJ, que no pondera por intensidad, y de la posición del máximo de intensidad, que en un patrón con varias manchas salta entre ellas.
>
> **Validación y alcance.** En simulaciones con grupos conocidos de 2–3 emisores puntuales separados 3.5–5 px y renderizados con la PSF del modelo, el procedimiento recupera la media de las posiciones ponderada por fotones en el 91 % de los cuadros, con un RMSE lateral de 41 nm entre los cuadros dentro de 150 nm. Con un único emisor puntual localiza peor que la red (cobertura 0.76 frente a 0.94; RMSE 65 frente a 23 nm), porque los anillos de la PSF y el halo del reflejo entran en la ventana. En Yeast6_1, que no tiene posición de referencia, da posición en 95 de 100 cuadros sin saltar entre manchas; difiere en 0.67 px (mediana, cuadros 60–80) de un centroide independiente de radio 10 px. Sin embargo, distintas definiciones razonables del centro (radio 4, 6 o 10 px, o un ajuste gaussiano) difieren entre sí 1–2 px (100–200 nm), y esa es la incertidumbre sistemática de la definición. El centro de luz es, por tanto, un descriptor de la distribución de fotones de la estructura y no una medida validada de la posición física del emisor. Establecer esa relación requiere una calibración de la PSF del montaje, por ejemplo con un barrido axial de microesferas.

**Lo que no conviene escribir:**
- que el método «es el de ImageJ» sin precisar las diferencias de fondo, región e iteración;
- que «es el de Castelblanco»: su tesis documenta TrackMate (detector Hessiano + LAP), pero no cómo obtiene la posición.

---

## 13. Precisiones a documentos existentes

Ninguno se modificó.

| documento | dice | precisión |
|---|---|---|
| `resultados/resultados_single_objeto.md` §3 y notebook `visualizacion_modelo_physics_informed.ipynb` celda 157 | «coincide con el del centroide clásico existente en todos los cuadros con posición» / «distancia 0» | la mediana es 0, pero difieren $>10^{-3}$ px en 26 de 95 cuadros (máximo 0.37 px): es el mismo estimador con distinta semilla |
| `resultados/resultados_single_objeto.md` §4.1 | «258 cuadros … solapa_reflejo y 138 … imagen_ambigua» | suma de A45 y P3; por modelo son 129 y 69 |
| `figuras/single_objeto.py:363` (comentario) | ROI «desplazado 1.5 px» | el código usa $(+1, -1)$ px = 1.41 px |
| `resultados/resultados_single_objeto.md` §4.1 | «distancia mediana» | es la mediana de las medianas por secuencia (`_agregar`), no la mediana global |
