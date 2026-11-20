# Etapa 0: ¿son complementarias la z de la PSF y la z geométrica del reflejo?

Análisis sin entrenar, sin modificar el simulador ni los datos, previo a una posible red physics-informed (Etapa 1, pendiente de aprobación).

**Pregunta.** ¿Los errores en z de la red (información de la PSF esférica) y de la triangulación con el reflejo (geometría del espejo) son lo bastante independientes, y de precisión comparable, como para que combinarlos mejore a cada fuente? ¿En qué regímenes, y con qué tolerancia a errores de calibración?

**Datos** (todos existentes):
- `localizacion/datos/test_celula_b45_cerca`: 2000 imágenes, semilla 3. Es el mismo test de `resultados_celula.md`.
- Su gemelo `test_celula_b45_cerca_sin_reflejo`, con `ratio_reflejo` = 0.
- Red A: `hypatia_celula_b45_cerca_20261110-234627`, con las `predicciones.csv` de sus evaluaciones locales (umbral 0.4).
- CRLB por emisor: `figuras/crlb_espejo/crlb_celula_b45_cerca.csv`.

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/fusion_espejo.py detectar     # manchas en los dos tests (~45 s, 14 procesos) -> localizacion/datos/fusion_espejo/
$PY figuras/fusion_espejo.py analisis     # brazos, metricas, sensibilidad, control (~70 s) -> figuras/fusion_espejo/
$PY figuras/fusion_espejo.py verificar    # 12 comprobaciones (~1 s)
```

## Supuestos y advertencias previas

- **β en estos datos no es fijo.** `celula.yaml`, el checkpoint de A y los dos tests usan β sorteado en [40, 50]° por muestra (media 44.97°). «b45» quiere decir «centrado en 45°». El montaje real tendrá β = 45° fijo.
  - Para la geometría, reconstruir con el β verdadero de cada muestra equivale a un β fijo y conocido (sin 2β ∈ [0.985, 1]).
  - **La red A, en cambio, se entrenó sin conocer β.** Sus errores no tienen por qué ser los de una red entrenada a 45° fijo. Todo lo que sigue sobre A vale para esta A.
- **Geometría.** Con la convención del repo (z_ref = 0), s' = −s cos 2β − z sin 2β, así que z = −(s' + s cos 2β)/sin 2β. A 45°, **s' = −z** exactamente (verificado, V1c).
- **Calibración perfecta.** El caso base supone β, la línea p0 y φ perfectamente calibrados. La sección 5 acota qué pasa cuando no lo están.
- **Mitades.** Toda la calibración sale solo de las imágenes 0–999: detector, σ_t, σ_A(conf), σ_tri(snr), σ(fotones del reflejo) y la correlación. **Todas las cifras son de las imágenes 1000–1999.**
- **IC 95 %** por bootstrap pareado de imágenes (2000 remuestreos).
- **Identidad de cada detección.** Primero se asocia con el cilindro de `evaluate.py` (150/300 nm, así los TP son los mismos). Después, entre lo que queda libre, se asocia solo en lateral (≤ 150 nm), y así entran las detecciones con |dz| > 300 nm de un emisor no detectado. Es la misma identidad para todos los brazos.
- **Las RMSE «sobre todas» las detecciones de A** (~259 nm) están dominadas por el 2.4 % con |e| > 300 nm (errores gruesos de A). Por eso se dan también la mediana de |e|, σ robusta (1.4826 MAD) y la fracción con |e| > 300 nm.

## Brazos

| brazo | qué es |
|---|---|
| **A** | z de la red |
| **B** | triangulación existente, por cuadro. Manchas de `tracking/reflejos.py` (DoG + ajuste gaussiano; r = 2, k = 4.5, elegidos en 0–999; Jaccard de detección de reflejos 0.46), sin las que están a ≤ 2 px de una detección de A. Emparejamiento `tracking/espejo.emparejar_pistas` con un solo cuadro (\|Δt\| < σ_t = 20.7 nm, lado s' < s), sin usar la z de A |
| **D_iv** | fusión por varianza inversa con emparejamiento epipolar: \|Δt\| < 3σ_t, \|z_tri − z_A\| < 3σ_comb y lado. Si no hay un reflejo consistente, se queda con z_A |
| D_cov | igual, con la fusión que usa la covarianza calibrada (BLUE) |
| D_sel | z_tri donde D encuentra par y z_A en el resto (selección, sin promediar) |
| D_sin_comp | emparejamiento de B y fusión sin compuerta en z |
| **B_corrGT, D_corrGT** | control: las mismas manchas, pero con la correspondencia del GT (sin errores de emparejamiento) |
| **B_oráculo, D_oráculo** | **control idealizado:** el reflejo GT con ruido gaussiano σ(fotones del reflejo), sin detección ni emparejamiento. No es una cota física. La referencia teórica es la CRLB, bajo sus supuestos: emisor aislado, geometría exacta y sin prior |

## Resumen

| | resultado |
|---|---|
| **independencia de errores** | ρ(e_A, e_tri) ≈ 0. En la calibración: núcleo −0.002, todos −0.019, Spearman −0.008. En la evaluación: núcleo +0.026, todos +0.042. La covarianza, 32 nm², es despreciable frente a σ_A·σ_tri ≈ 830 nm². **D_cov = D_iv** (diferencias < 0.01 nm): con β y la línea exactos no hace falta modelar la covarianza |
| **precisión de cada fuente** | En los pares correctos de D (n = 2607): σ robusta 47 nm la red, 18 nm la triangulación, 17 nm la fusión (19.8 nm la teórica). **Donde hay un reflejo localizable, la geometría es ~2.6× más precisa que la PSF** |
| **D sobre los mismos emisores** | Cobertura 53 %, 1.4 % de emparejamientos incorrectos. **RMSE z 62.2 → 33.3 nm (−29.0 [−32.3, −25.5])**. Frente a la triangulación sola sobre los mismos pares (36.1 nm), la fusión mejora poco: −2.8 [−3.5, −2.2] nm |
| **D global** (cilindro de `evaluate.py`) | Recall 0.756 → 0.756 y precisión 0.947 → 0.947 (ΔJaccard [−0.0013, +0.0008]). RMSE z de los TP 78.1 → 67.8 nm. **No recupera emisores:** la compuerta en z deja fuera justo los errores gruesos de A |
| **B (triangulación existente)** | Cobertura 37 %, **5.9 % de pares incorrectos**. RMSE 445 nm frente a 97 nm de A (mediana \|e\| 11 frente a 29 nm). Como en `resultados_tracking_3d.md`, la geometría es excelente cuando el par es correcto y catastrófica cuando no |
| **qué aporta la PSF** | **Sobre todo el emparejamiento:** los incorrectos bajan de 5.9 % (B) a 1.4 % (D). En pares ambiguos (otro real a \|Δt\| < 3σ_t) bajan de 23 % a 4 %. También aporta la z donde no hay reflejo (47 % de las detecciones). Como promedio, donde los dos existen, agrega ~3 nm |
| **correspondencias GT** | D_corrGT, sobre todas las detecciones asociadas: 258.8 → 211.9 nm (−46.9 [−71.5, −26.3]). La fracción con \|e\| > 300 nm baja de 2.4 % a 1.8 %, y el recall sube 0.5 puntos. Con un emparejamiento correcto, la geometría **sí** corregiría parte de los errores gruesos de A. La fusión sin compuerta queda 8.3 nm [2.1, 15.6] peor que la triangulación sola, porque σ_A(conf) subestima las colas de A |
| **control sin reflejo** | Hay 1123 manchas candidatas, frente a 4295, y solo 6 están sobre reflejos GT. D empareja 6 detecciones (0.1 %). D − A sobre todas: +0.015 nm [−0.000, +0.035], y las métricas globales son idénticas. B hace 28 pares, el 96 % incorrectos. **La mejora de D depende de observar el reflejo** |
| **régimen** | La ganancia es mayor donde la PSF es débil: pocos fotones (1000–1530: 127 → 57 nm); el agujero de +400 nm de A (z ∈ [250, 500]: 99 → 49 nm); z ∈ [−2250, −2000] (172 → 29 nm, cobertura 28 %). Por distancia al espejo, cobertura y ganancia son máximas a 0.5–2 µm (60 → 29 nm). La cobertura cae cerca del espejo (38 % a < 0.5 µm: real y reflejo superpuestos) y lejos (27 % a 4–6 µm: reflejo desenfocado) |
| **sesgo del centroide** | El ajuste gaussiano corre el reflejo +4.5 a +20 nm a lo largo de m, y más cuanto más negativa es z' (recorte de pupila más desenfoque). Eso da un sesgo de z de −5 a −20 nm. Explica los −10 nm de sesgo de B_corrGT y D |
| **calibración (sistemática)** | En el caso base, el ruido aleatorio de la triangulación es 20 nm (σ robusta). Los errores sistemáticos que se suman: **β: 116 nm por grado**; **línea: 100 nm por px** (1:1); **φ: 21 nm RMS por grado** (de media ≈ 0, depende de t). Además, un error de φ rompe el emparejamiento: la cobertura de D baja de 53 % a 33–35 % con ±1° y a 13–14 % con ±2° |
| **empate D = A** (sobre la cobertura de D) | **δβ ≈ −0.5° / +0.65°; línea ≈ −0.5 / +0.7 px (−50 / +70 nm).** Es asimétrico por el sesgo de −10 nm del centroide |
| **subconjunto \|β − 45\| ≤ 1°** (exploratorio, 990 detecciones asociadas) | D_iv −25.5 [−34.1, −16.6] nm, con cobertura 53 % y 1.5 % de incorrectos. Mismo signo y orden de magnitud que el conjunto completo |
| **frente a la CRLB** | Sobre los emisores que cubre, D está por debajo de la CRLB del real solo y entre 1.5 y 4.6× por encima de la conjunta. Por ejemplo, con más de 19 600 fotones: 24.7 nm frente a 5.3 nm. Cerca de z ≈ 0, D llega a la CRLB conjunta (24 frente a 25 nm), porque la compuerta selecciona los pares consistentes (no es una violación de la cota) |

## 1. Correlación y fusión

![](../figuras/fusion_espejo/fig_fusion_espejo_errores.png)

Pares correctos de D en la evaluación (`fusion_espejo_correlacion.csv`):

| | red | triangulada | fusión iv | fusión cov | teórica iv |
|---|---|---|---|---|---|
| σ robusta [nm] | 46.9 | 17.7 | 17.04 | 17.03 | 19.8 (RMS de la σ predicha) |

- **ρ del núcleo:** +0.026 (con \|e\| < 4σ en los dos); con todos, +0.042.
- **No hay estructura común en los errores:** la red se equivoca por la forma de la PSF, y la triangulación por el centroide del reflejo.
- **La fusión con covarianza es pertinente solo si ρ deja de ser ~0.** Eso podría pasar con una red que use el reflejo (Etapa 1), o con errores de calibración, que son comunes a todas las partículas. En el caso base no cambia nada.

## 2. Mismos emisores y métricas globales

Por separado (`fusion_espejo_mismos.csv` y `fusion_espejo_globales.csv`).

**Mismos emisores:** detecciones de A asociadas a un emisor evaluable (n = 4972 en la evaluación). Cada brazo se compara con A sobre las que él cubre:

| brazo | cobertura | incorrectos | RMSE A | RMSE brazo | Δ [IC] | mediana \|e\| A / brazo | \|e\| > 300 nm A / brazo |
|---|---|---|---|---|---|---|---|
| B | 0.371 | 0.059 | 96.9 | 445.2 | +348 [+261, +432] | 29.0 / 11.3 | 0.3 % / 4.6 % |
| B_corrGT | 0.602 | 0 | 196.3 | 34.7 | −162 [−208, −114] | 34.2 / 14.0 | 1.3 % / 0 |
| B_oráculo (idealizado) | 0.998 | 0 | 259.1 | 23.2 | −236 | 40.8 / 13.8 | 2.4 % / 0 |
| **D_iv** | **0.532** | **0.014** | **62.2** | **33.3** | **−29.0 [−32.3, −25.5]** | 31.4 / 12.3 | 0.1 % / 0.1 % |
| D_cov | 0.532 | 0.014 | 62.2 | 33.3 | −29.0 [−32.3, −25.5] | | |
| D_sel | 0.532 | 0.014 | 62.2 | 36.1 | −26.1 [−29.7, −22.6] | | |
| D_sin_comp | 0.371 | 0.059 | 96.9 | 386.0 | +289 [+206, +368] | | |
| D_corrGT | 0.602 | 0 | 196.3 | 43.0 | −153 [−194, −110] | | |

Las mismas fusiones, con la z de A en las detecciones sin reflejo:

| brazo | RMSE A → brazo, sobre todas las asociadas | Δ [IC] |
|---|---|---|
| D_iv | 258.8 → 256.0 | −2.9 [−3.5, −2.4] |
| D_corrGT | 258.8 → 211.9 | −46.9 [−71.5, −26.3] |
| D_oráculo (idealizado) | 258.8 → 41.9 | −217 |

**Globales** (cilindro de 150/300 nm, todas las detecciones de cada brazo; B sin z no cuenta):

| brazo | recall | precisión | Jaccard | ΔJaccard frente a A [IC] | RMSE z TP |
|---|---|---|---|---|---|
| A | 0.756 | 0.947 | 0.726 | — | 78.1 |
| B | 0.276 | 0.956 | 0.272 | [−0.469, −0.438] | 32.8 |
| D_iv | 0.756 | 0.947 | 0.725 | [−0.0013, +0.0008] | 67.8 |
| D_sin_comp | 0.745 | 0.933 | 0.707 | [−0.023, −0.014] | 71.7 |
| D_corrGT | 0.761 | 0.953 | 0.734 | [+0.005, +0.011] | 63.0 |
| D_oráculo (idealizado) | 0.773 | 0.968 | 0.754 | [+0.023, +0.034] | 30.3 |

## 3. Desgloses

![](../figuras/fusion_espejo/fig_fusion_espejo_rangos.png)

`fusion_espejo_rangos.csv`, sobre la cobertura de D:

| | n | cobertura D | incorrectos D | RMSE A | RMSE D | CRLB solo / conjunta |
|---|---|---|---|---|---|---|
| fotones 1000–1530 | 167 | 0.14 | 0.04 | 127 | 57 | 152 / 63 |
| fotones 3580–5480 | 730 | 0.48 | 0.01 | 77 | 37 | 50 / 23 |
| fotones 19 600–30 000 | 708 | 0.75 | 0.01 | 36 | 25 | 12 / 5.3 |
| z [−2250, −2000) | 57 | 0.28 | 0 | 172 | 29 | 98 / 35 |
| z [250, 500) (agujero de A) | 278 | 0.53 | 0.03 | 99 | 49 | 61 / 31 |
| d al espejo 0–0.5 µm | 143 | 0.38 | 0 | 65 | 46 | 80 / 18 |
| d 0.5–1 µm | 384 | 0.66 | 0 | 60 | 29 | 71 / 17 |
| d 4–6 µm | 495 | 0.27 | 0.01 | 53 | 35 | 48 / 37 |
| real vecino < 300 nm | 423 | 0.49 | 0.05 | 72 | 51 | 53 / 22 |
| par ambiguo (\|Δt\| < 3σ_t) | 898 | 0.48 | 0.04 (B: 0.23) | 68 | 49 | 57 / 25 |

- Por `ratio_reflejo`, la cobertura sube de 0.49 a 0.57 entre 0.45 y 1.0. El RMSE de D va de 30 a 36 nm, sin una tendencia clara.
- En z < −2250 nm no hay emparejamientos (n = 5).
- La cobertura de D crece con los fotones y es máxima a 0.5–2 µm del espejo.
- El sesgo de selección es inevitable: los emisores cubiertos son los de reflejo detectable. Por eso D también se da sobre todas las asociadas.

## 4. Sesgo del centroide del reflejo

`fusion_espejo_centroide.csv`, pares correctos de la evaluación. Error del ajuste gaussiano a lo largo de m frente a z' del reflejo:

| z' [µm] | (−6, −5] | (−5, −4] | (−4, −3] | (−3, −2] | (−2, −1] |
|---|---|---|---|---|---|
| n | 105 | 486 | 1008 | 997 | 386 |
| Δs' mediana [nm] | +20.0 | +11.8 | +7.1 | +5.7 | +4.5 |
| sesgo implícito en z [nm] | −20 | −12 | −7 | −6 | −4.5 |

`resultados_recorte_pupila.md` daba ≤ 9 nm para un ajuste MLE con la PSF completa. El ajuste gaussiano sesga más a z' muy negativas. Es un error sistemático pequeño frente a A, pero del orden de la precisión aleatoria de la triangulación (20 nm).

## 5. Sensibilidad a la calibración

![](../figuras/fusion_espejo/fig_fusion_espejo_sensibilidad.png)

`fusion_espejo_sensibilidad.csv`. La geometría de reconstrucción se perturba igual en todas las imágenes, que es un error **sistemático**. Las σ de calibración y el detector no cambian.

- **«Parte sistemática»:** el cambio de z_tri de los mismos pares GT (B_corrGT) debido a la perturbación.
- **«Aleatoria»:** el error de localización en el caso base, de 20.1 nm (σ robusta).

| | sistemático RMS (media) | cobertura de D (− / +) | RMSE D / RMSE A, sobre la cobertura de D |
|---|---|---|---|
| δβ = ±0.25° | 29 nm (±28) | 0.53 / 0.53 | 45 / 62 (−); 35 / 62 (+) |
| δβ = ±0.5° | 58 nm (±55) | 0.51 / 0.53 | 64 / 63 (−); 50 / 62 (+) |
| δβ = ±1° | 116 nm (±111) | 0.42 / 0.46 | 106 / 66 (−); 91 / 62 (+) |
| línea ±0.5 px (49 nm) | 50 nm (±50) | 0.52 / 0.53 | 61 / 63 (−); 46 / 61 (+) |
| línea ±1 px | 100 nm (±100) | 0.46 / 0.49 | 101 / 64 (−); 84 / 61 (+) |
| δφ = ±1° | 21 nm (media ≈ 0) | **0.33 / 0.35** | 52 / 68 (−); 100 / 116 (+) |
| δφ = ±2° | 42 nm (media ≈ 0) | **0.13 / 0.14** | 124 / 124 (−); 154 / 168 (+) |

- **Errores de β y de la línea:** son casi un desfase común (la media ≈ el RMS, porque s > 0 siempre), y escalan como predice la geometría. Para β, dz/dβ ≈ 2s a 45° (V2, error relativo < 1 %). Para la línea, 1 px ≈ 98 nm en z.
- **Empate con A:** δβ ≈ −0.5° / +0.65° y línea ≈ −0.5 / +0.7 px. Para que la geometría aporte lo que aporta con calibración perfecta (≥ 25 nm de mejora), hace falta |δβ| ≲ 0.25° y una línea con error ≲ 0.25 px (~25 nm).
- **φ actúa sobre todo a través del emparejamiento.** Con δφ el par real–reflejo deja de ser paralelo a m, y aparece un Δt ≈ L·δφ que supera la compuerta de 3σ_t = 62 nm. D se vuelve más conservador, y no peor que A sobre lo que cubre. Una calibración de φ peor que ~0.5° obligaría a ensanchar σ_t, con más pares incorrectos.
- **Propagación de σ_β y σ_p0 a la fusión:** no se incluyó como varianza en σ_tri. Un error común no es aleatorio y no se promedia: es un sesgo. Las curvas de arriba son la respuesta correcta para ese caso.

## 6. Comprobaciones (`$PY figuras/fusion_espejo.py verificar`)

| | resultado |
|---|---|
| V1: triangulación con el reflejo GT y el β verdadero reproduce z | **pasa**: max \|z_tri − z\| = 5.4·10⁻¹² nm (13 109 emisores) |
| V1b: fórmula general −(s' + s cos 2β)/sin 2β, implementación independiente | **pasa**: 5.6·10⁻¹² nm |
| V1c: s' = −z a 45° con `GeometriaEspejo` | **pasa**: 1.3·10⁻¹² nm |
| V2: error por δβ frente al primer orden dz/dβ (0.25° y 1°) | **pasa**: error relativo 0.001 y 0.006 (a 45°, frente a 2s·δβ: 0.003 y 0.006) |
| V3a/b/c: límites de la fusión (σ_tri → ∞ da A; σ_A → ∞ da z_tri, y A sin reflejo; pesos de varianza inversa) | **pasan** (diferencias 0) |
| V4: la evaluación de A se reproduce (TP 9799, RMSE z 78.478 nm; TP por mitad 4946 / 4853) | **pasa** (idéntica a `gt_eval.csv`) |
| V5: la asociación en dos pasos contiene a los TP del cilindro | **pasa** (10 036 ≥ 9799) |
| `$PY tracking/tests/test_tracking.py` | **pasa** (17 tests; no se tocó `tracking/`) |

No falló ninguna. Durante el desarrollo apareció y se corrigió un problema de diseño:
- **El problema:** la primera asociación lateral pura podía asignar a un emisor su detección duplicada (otra z), en lugar de la correcta.
- **La corrección:** se pasó a la asociación en dos pasos.
- **El efecto:** las cifras de D sobre su cobertura cambiaron de −26.4 a −29.0 nm; las conclusiones no cambiaron.

## Conclusiones

1. **Sí son complementarias, pero no como dos medidas que se promedian.**
   - **La PSF resuelve la correspondencia:** pares incorrectos 5.9 % → 1.4 %, y 23 % → 4 % en los ambiguos.
   - **La PSF cubre la z donde no hay reflejo útil:** 47 % de las detecciones.
   - **La geometría aporta la precisión donde el reflejo se localiza:** σ 18 nm frente a 47 nm. El RMSE baja 29 nm [25, 32] sobre esos emisores.
   - Los errores son independientes (ρ ≈ 0), pero la fusión sobre la triangulación sola agrega solo ~3 nm, porque la geometría domina el peso.
   - El criterio preregistrado «fusión < min(A, triangulación) con IC que excluye 0 y ρ baja» se cumple: −29.0 nm frente a A y −2.8 nm frente a la triangulación sola.
2. **La ganancia está donde se predijo** (PSF débil y reflejo bueno):
   - pocos fotones;
   - los dos defectos de z de A (agujero de +400 nm y z ≈ −2.1 µm);
   - d = 0.5–2 µm.

   Se anula cerca del espejo (superposición) y con el reflejo muy desenfocado.
3. **La robustez es el punto débil, y no depende del método:**
   - con un error de calibración de ~0.5° en β, o de ~0.5 px (50 nm) en la línea, la geometría deja de aportar;
   - un error de φ ≥ 1° rompe el emparejamiento.

   Una red physics-informed entrenada con β = 45° fijo heredaría la misma sensibilidad. Lo que permite β fijo es medirla, no evitarla.
4. **Dónde queda margen para aprender (Etapa 1):**
   - **cobertura del reflejo:** 53 %. El detector clásico detecta el 52 % de los reflejos;
   - **precisión del reflejo:** D está 1.5–4.6× por encima de la CRLB conjunta a muchos fotones;
   - **errores gruesos de A:** el 2.4 % con |e| > 300 nm, que la compuerta de D no corrige. D_corrGT muestra que un emparejamiento correcto sin compuerta los corregiría en parte (−47 nm sobre todas).

   Una red C tendría que **superar a D**, no solo a A. D no requiere aprendizaje y es la línea base mínima.
5. **Recomendación para decidir la Etapa 1:** la complementariedad justifica explorarla, con dos condiciones:
   - reentrenar la referencia a 45° fijo (A45) antes de comparar;
   - acotar con beads la calibración de β (≲ 0.25°), de la línea (≲ 25 nm) y de φ (≲ 0.5°). Sin eso, ninguna combinación con la geometría, aprendida o explícita, se sostiene en datos reales.

## Limitaciones

- **A se entrenó con β variable y sin conocerlo.** La complementariedad medida es la de esta red; no se sabe la de una red a 45° fijo (A45, no entrenada).
- **Todo es simulación,** con el mismo modelo geométrico del espejo ideal que usa la triangulación: la geometría se cumple exactamente salvo el ruido. No modela:
  - no planitud del espejo;
  - una línea que no sea la intersección espejo/plano focal (el borde de la franja forma ~5° con t en Yeast6_1);
  - una PSF real fuera de la familia simulada.
- **Calibración perfecta en el caso base.** La sensibilidad trata errores sistemáticos fijos; la distribución real de esos errores es desconocida hasta calibrar con beads.
- **Solo la variante cerca.** En lejos el reflejo cae del lado de los anillos (la CRLB conjunta gana menos, ×1.5).
- **Por cuadro, sin tracking.** El emparejamiento temporal de `resultados_tracking_3d.md` podría bajar los incorrectos de B, pero no se evalúa aquí.
- **Detector y fusión:**
  - el detector clásico se eligió en la mitad 0–999 por Jaccard de detección de reflejos, no por el error final de z;
  - σ_A(conf) es una σ robusta: subestima las colas de A. Por eso la fusión sin compuerta hereda errores gruesos (D_corrGT, D_oráculo);
  - la compuerta de 3σ es una elección fijada a priori; no se ajustó.
- **Sesgo de selección.** Las métricas sobre la cobertura de D condicionan a reflejos detectables y consistentes. La comparación justa con A sobre todas las detecciones asociadas da una mejora mucho menor (−2.9 nm), dominada por los errores gruesos de A que D no toca.
- **Lo que no se puede concluir:**
  - si una red **aprende** a combinar las dos fuentes;
  - el rendimiento en datos reales;
  - la variante lejos;
  - la dinámica temporal.
