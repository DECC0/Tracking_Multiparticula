# P2 (cabeza auxiliar de reflejos) frente a A45

Análisis de las dos corridas completas de P2, sin entrenar nada y sin modificar checkpoints, datos, evaluaciones anteriores ni scripts de etapas cerradas. **P2 + D no se implementó ni se corrió.**

**Preguntas**

1. ¿P2 mantiene el rendimiento de localización de A45?
2. ¿La cabeza auxiliar detecta los reflejos mejor que el detector clásico de D?
3. ¿Los resultados son consistentes entre semillas?
4. ¿Qué efecto tiene usar `mejor.pt` en lugar de `mejor_reales.pt`?
5. ¿Justifican pasar a P2 + D?

**Resumen**

| pregunta | respuesta |
|---|---|
| 1 | **No del todo.** P2 pierde 3.3 / 2.6 puntos de recall y de Jaccard en s0 / s1, con IC que excluyen 0, y la precisión no cambia. El RMSE z global no cambia de forma significativa (+0.7 / +0.9 nm). Pero sobre los **mismos** emisores es 3.3 / 3.9 nm peor, con IC que excluyen 0, y el RMSE lateral 0.6 / 0.8 nm peor. La pérdida se concentra en el borde axial z < −1875 nm y cerca del espejo, pero aparece en todo el rango. |
| 2 | **Sí, en precisión, cobertura de los visibles y localización.** Frente al clásico, la cabeza tiene: precisión 0.995 / 0.997 frente a 0.826 / 0.827; recall de visibles 0.929 / 0.919 frente a 0.729 / 0.730; RMSE lateral sobre los mismos reflejos 21 frente a 42 nm, sin el sesgo de +9 nm del centroide; FP 0.017 / 0.010 frente a 0.69 por imagen. El recall sobre **todos** los reflejos en el FOV es igual (0.51 frente a 0.50): el clásico encuentra el 25 % de los no visibles y la cabeza solo el 4 %. |
| 3 | **Sí en la dirección de todos los efectos,** y en la magnitud de los de reflejos. El daño a la localización varía entre semillas en el borde z < −1875 nm: recall −0.43 en s0 frente a −0.15 en s1. Fuera de ese rango, las dos semillas pierden 1.6–2.1 puntos de recall. |
| 4 | **Ninguno.** En las dos semillas, `mejor.pt`, `mejor_reales.pt` y `ultimo.pt` tienen **los mismos pesos** (época 99). Las evaluaciones y las predicciones de reflejos son idénticas byte a byte. |
| 5 | **Sí por la cabeza; con una condición por la localización** (ver Conclusiones). P2 + D debe compararse con **A45 + D**, no con A45, y medir también el recall de reales. La regresión de P2 en reales es un costo real que P2 + D tiene que superar. |

## Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/p2_comparacion.py manifiesto                                    # sha256 de las 45 entradas de solo lectura
LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 $PY figuras/p2_comparacion.py evaluar reflejos   # ~22 min en la RTX 3060
$PY figuras/p2_comparacion.py visibilidad analisis verificar                # ~1 min + 15 s + 30 s
```

**Corridas:**
- A45: `hypatia_celula45fijo_b45_cerca_s{0,1}_20261118-075106`, `mejor.pt`, con su evaluación local de `resultados_a45_espejo.md`.
- P2: `hypatia_celula45fijo_p2_b45_cerca_s{0,1}_20261119-110826`, con `mejor_reales.pt` como checkpoint principal y `mejor.pt` como secundario.

La única diferencia de configuración es `datos.reflejos`, `modelo.cabeza_reflejos` y el nombre (V3). Las dos redes ven las mismas imágenes, los mismos objetivos de reales y el mismo orden de datos (`figuras/p2_verificacion.py`, D1).

**Test.** `localizacion/datos/test_celula45fijo_b45_cerca`: semilla 4, 2000 imágenes, β = 45°, 12 968 emisores evaluables y 13 066 reflejos en el FOV.

**Localización de reales.** El mismo protocolo que la evaluación local de A45:
- `localizacion/evaluate.py` sin cambios, en la RTX 3060 local con fp16;
- `postproc` del checkpoint: umbral 0.4, confianza `masa`;
- cilindro de 150 / 300 nm;
- las 2000 imágenes.

Las evaluaciones nuevas de P2 están en `<corrida P2>/evaluacion_local_{mejor_reales,mejor}_test_celula45fijo_b45_cerca/`. Las de Hypatia no se tocaron y coinciden con las locales (V5).

**Reflejos.** No se usó GT en la inferencia; el GT solo entra en la evaluación.
- **Cabeza de P2.** `infer.reflejos_de`, la misma pasada de la red que da los reales. La red recibe solo la imagen y el canal de distancia al espejo, igual que en `evaluate.py`. `postproc.detectar_reflejos` usa `reflejo_umbral` = 0.4, el valor fijado en la config **antes** de entrenar; no se ajustó.
- **Clásico de D.** `tracking/reflejos.detectar_manchas` (manchas ya calculadas en `localizacion/datos/fusion_espejo_a45/manchas_con.csv.gz`) con r = 2 y k = 4.5, elegidos en las imágenes 0–999 en `resultados_fusion_espejo_a45.md`. Se quitan las manchas a ≤ 2 px de una detección de A45 de la misma semilla, exactamente como en D (V7 reproduce su tabla).
- **Correspondencia, igual para los dos detectores.** Húngaro por imagen, solo lateral, con radio de 150 nm, contra **todos** los reflejos GT en el FOV (`fusion_espejo.asociar`).
- **Métricas:**
  - precisión = asociadas / detecciones;
  - recall de todos los reflejos en el FOV;
  - recall de visibles (cobertura de los visibles): un reflejo no visible detectado no es FP ni FN, como los emisores fuera del FOV en `evaluate.py`;
  - F1;
  - RMSE lateral de los pares;
  - sesgo a lo largo de m (s) y de la línea (t).
- **Clases de FP:** sobre un emisor real (≤ 150 nm de cualquier emisor GT), duplicado de un reflejo (≤ 150 nm de un reflejo GT ya asignado) u otro.
- **Visible.** Es el objetivo de P2: reflejo en el FOV con SNR del píxel pico ≥ 3.46, la definición del Paso 0 (`resultados_physics_informed_paso0.md`). Se regeneró con la config de P2 (V8).
- **Imágenes 1000–1999 para todas las cifras.** Las 0–999 son las de calibración del detector clásico. En ellas solo hay un barrido descriptivo y la elección de un umbral alternativo de la cabeza (§4.4).

**Bootstrap.** IC 95 % por bootstrap de imágenes (`video_id`), B = 2000, semilla 20261123. Todos los emisores y reflejos de una imagen entran o salen juntos. Los pesos son los mismos para todos los modelos y detectores, así que todas las diferencias son **pareadas por imagen**. Los IC miden la variabilidad entre imágenes, no entre entrenamientos. Esta se ve en la diferencia entre semillas, con un grado de libertad.

### Verificaciones

`figuras/p2_comparacion/p2c_verificacion.csv`: 9 de 9 pasan.

| | comprobación | resultado |
|---|---|---|
| V1 | archivos: `mejor.pt`, `mejor_reales.pt`, `log.csv` y las evaluaciones de Hypatia y locales de P2; A45 con su evaluación local | todos presentes |
| V2 | época de cada checkpoint frente al argmin de `log.csv` | s0 y s1: `mejor` = `mejor_reales` = `ultimo` = época 99, con **pesos idénticos** (82 tensores) |
| V3 | config de la corrida P2 frente a A45 | solo `datos.reflejos`, `modelo.cabeza_reflejos` y el nombre |
| V4 | las 10 evaluaciones (A45 ×2; P2 ×2 checkpoints ×2 semillas ×{local, Hypatia}) | mismo GT fila a fila; sha256 del test OK; 2000 imágenes y 12 968 evaluables; mismos parámetros (150 / 300 nm, fp16, umbral 0.4, radios, `masa`) |
| V5 | local frente a Hypatia (tolerancias de A45); `mejor` frente a `mejor_reales` en local | concordancia de `detectado` 1.00000; \|ΔJaccard\| ≤ 5.5·10⁻⁵; \|ΔRMSE z\| ≤ 0.017 nm; `predicciones.csv` de `mejor` = las de `mejor_reales` |
| V6 | pasada de la cabeza | los reales son idénticos a los de `evaluate.py` (diferencia máxima 0); filtrar la pasada con umbral 0.1 por conf ≥ 0.4 da exactamente la de 0.4; `mejor` = `mejor_reales` |
| V7 | clásico evaluado aquí frente a `fusion_espejo_detector.csv` en 0–999 | TP 3437 / 3440 y FP 690 / 678 (s0 / s1), **idénticos**; pares 1:1 dentro de 150 nm |
| V8 | `reflejo_visible` de P2 regenerado frente al Paso 0 | SNR idéntica (diferencia 0). 7049 frente a 7045 visibles: el Paso 0 usó SNR50 sin redondear (3.4636) y P2 usa 3.46. Los 4 reflejos distintos tienen 3.4615 ≤ SNR < 3.4636 |
| V9 | entradas de solo lectura (checkpoints, logs, configs, evaluaciones previas, test, manchas, visibilidad) | 45 archivos, sha256 igual antes y después |

## 1. Selección de checkpoints y entrenamiento

| | P2 s0 | P2 s1 | A45 s0 | A45 s1 |
|---|---|---|---|---|
| época de `mejor.pt` (mínimo de val_total) | 99 | 99 | 98 | 97 |
| época de `mejor_reales.pt` (mínimo de val_reales) | 99 | 99 | — | — |
| val de reales en la época elegida (MSE + Dice del volumen) | 0.29588 | 0.29566 | 0.28951 | 0.28748 |
| val de reflejos en la época elegida | 0.39357 | 0.40046 | — | — |
| ¿val de reflejos mínima en la época 99? | sí | sí | — | — |
| lr final | 6.25·10⁻⁵ | **1·10⁻⁵ (mínimo)** | 1.25·10⁻⁴ | 1.25·10⁻⁴ |
| reducciones de lr (primera en la época) | 4 (72) | **7 (23)** | 3 (68) | 3 (58) |

`val_reales` de P2 es la misma cantidad que `val_total` de A45: MSE + Dice del volumen, con los mismos pesos y sobre las mismas 1000 muestras de validación. Las curvas son directamente comparables.

![Curvas de entrenamiento](../figuras/p2_comparacion/fig_p2c_curvas.png)

*`fig_p2c_curvas`. a) Pérdida del volumen (reales) de P2 y A45, en validación (línea continua) y entrenamiento (punteada); el triángulo marca `mejor_reales.pt`. b) Diferencia P2 − A45 por época, con A45 s0 − s1 como referencia de la variabilidad entre semillas. c) Pérdida de la cabeza de reflejos. d) Tasa de aprendizaje: ReduceLROnPlateau sobre val_total, paciencia 3.*

**Observaciones** (`p2c_entrenamiento.csv`):

- **Al final, la pérdida de reales de P2 queda por encima de la de A45 en las dos semillas.**
  - En las últimas 10 épocas: +0.0062 (s0) y +0.0081 (s1) en validación, y +0.0060 / +0.0082 en entrenamiento.
  - La diferencia entre las dos semillas de A45 en el mismo tramo es 0.0025.
  - La brecha es igual en entrenamiento y en validación, así que no es sobreajuste: P2 ajusta peor el volumen también en entrenamiento.
- **La trayectoria difiere entre semillas:**
  - **s0:** P2 bajó más lento que A45 entre las épocas 8 y 38 (hasta +0.06), y desde la época 39 se mantuvo ~0.006 arriba. Los dos calendarios de lr son casi iguales (primera reducción en la época 72 frente a 68).
  - **s1:** P2 estuvo **por debajo** de A45 entre las épocas 19 y 50. Su lr bajó desde la época 23, porque el plateau se mide sobre val_total, que incluye la pérdida de reflejos. Llegó al mínimo (1·10⁻⁵) en la época 83, y su pérdida de reales quedó plana en ~0.2957 desde la época ~60. A45 s1 siguió bajando con lr 10⁻³ hasta la época 58.
- **No hay evidencia de un conflicto época a época.** Los cambios de las dos pérdidas de P2 entre épocas están positivamente correlacionados: ρ = 0.42 / 0.71 en validación y 0.89 / 0.92 en entrenamiento. En entrenamiento, la correlación está inflada porque las muestras se renuevan cada época y su dificultad afecta a las dos pérdidas.
- **Interferencia.** La brecha final consistente es compatible con interferencia: la capacidad compartida del decoder ahora también codifica reflejos, y el volumen ajusta peor. **No queda establecida como causa única:**
  - en s1 la confunde el calendario de lr, que el criterio de plateau sobre la pérdida total hizo bajar antes;
  - las dos corridas terminaron en la época 99 con la pérdida aún mejorando: el mínimo de las dos pérdidas está en la última época.

  Un control directo sería, por ejemplo, el plateau sobre val_reales o igualar el calendario de lr. No se corrió, porque implica entrenar.
- **Una diferencia de pérdida no es una diferencia de precisión.** La consecuencia en localización se mide en la sección 2, y sí aparece.

## 2. Localización de reales: P2 (`mejor_reales.pt`) frente a A45

### 2.1 Global

Cada red con sus propias detecciones, en las 2000 imágenes (`p2c_localizacion.csv`).

| | A45 s0 | P2 s0 | A45 s1 | P2 s1 |
|---|---|---|---|---|
| TP / FP / FN | 10 333 / 484 / 2635 | 9908 / 504 / 3060 | 10 339 / 522 / 2629 | 10 002 / 542 / 2966 |
| recall | 0.7968 [0.7883, 0.8054] | 0.7640 [0.7551, 0.7731] | 0.7973 [0.7888, 0.8061] | 0.7713 [0.7624, 0.7803] |
| precisión | 0.9553 [0.9506, 0.9594] | 0.9516 [0.9468, 0.9560] | 0.9519 [0.9471, 0.9561] | 0.9486 [0.9436, 0.9533] |
| Jaccard | 0.7681 [0.7588, 0.7776] | 0.7355 [0.7257, 0.7452] | 0.7664 [0.7567, 0.7757] | 0.7403 [0.7307, 0.7503] |
| RMSE lateral [nm] | 21.25 [20.69, 21.82] | 21.41 [20.80, 22.00] | 21.42 [20.84, 22.01] | 21.39 [20.81, 21.94] |
| RMSE z [nm] | 73.82 [72.07, 75.73] | 74.56 [72.84, 76.41] | 74.33 [72.43, 76.33] | 75.20 [73.41, 77.13] |
| sesgo z [nm] | +1.69 | +3.23 | +1.36 | +0.77 |

**Diferencias pareadas, P2 − A45** (IC 95 %, bootstrap pareado por imagen):

| | s0 | s1 | media de semillas | (P2 − A45)s0 − (P2 − A45)s1 | A45 s0 − A45 s1 (referencia) |
|---|---|---|---|---|---|
| recall | **−0.0328 [−0.0366, −0.0291]** | **−0.0260 [−0.0295, −0.0224]** | −0.0294 [−0.0324, −0.0265] | −0.0068 [−0.0115, −0.0024] | −0.0005 [−0.0034, +0.0025] |
| precisión | −0.0037 [−0.0075, +0.0004] | −0.0033 [−0.0072, +0.0006] | −0.0035 [−0.0063, −0.0005] | −0.0003 | +0.0033 |
| Jaccard | **−0.0327 [−0.0374, −0.0279]** | **−0.0261 [−0.0304, −0.0215]** | −0.0294 [−0.0330, −0.0258] | −0.0066 [−0.0124, −0.0007] | +0.0017 [−0.0024, +0.0057] |
| TP | −425 [−475, −375] | −337 [−385, −290] | | | −6 |
| FP | +20 [−26, +63] | +20 [−24, +63] | | | −38 |
| RMSE z [nm] | +0.74 [−0.54, +2.02] | +0.88 [−0.40, +2.22] | +0.81 [−0.11, +1.79] | −0.13 [−1.93, +1.54] | −0.51 [−1.68, +0.73] |
| RMSE lateral [nm] | +0.16 [−0.20, +0.49] | −0.03 [−0.37, +0.31] | +0.06 [−0.21, +0.31] | +0.19 | −0.17 |

- P2 pierde ~3 puntos de recall y de Jaccard en las dos semillas. Es 15 a 65 veces la diferencia entre las semillas de A45 (−0.0005 en recall, +0.0017 en Jaccard).
- Los FP no cambian. La precisión baja ≤ 0.4 puntos, y en cada semilla su IC incluye 0.
- El RMSE z global **no** cambia de forma significativa. Pero no es una métrica sobre los mismos emisores: P2 deja de detectar emisores que A45 sí detecta (sección 2.2).

### 2.2 Mismos emisores: detectados por las dos redes

Este resultado está condicionado a los emisores comunes; no es global.

| | s0 (n = 9794) | s1 (n = 9884) |
|---|---|---|
| RMSE z A45 / P2 [nm] | 69.62 / 72.97 | 69.86 / 73.76 |
| **ΔRMSE z, P2 − A45** [nm] | **+3.35 [+2.40, +4.33]** | **+3.90 [+3.02, +4.89]** |
| RMSE lateral A45 / P2 [nm] | 20.18 / 20.81 | 20.11 / 20.90 |
| **ΔRMSE lateral** [nm] | **+0.62 [+0.45, +0.80]** | **+0.79 [+0.58, +0.97]** |
| mediana de \|dz\| A45 / P2 [nm] | 31.6 / 31.9 | 32.1 / 32.6 |
| mediana de conf P2 / conf A45 | 0.999 | 1.022 |
| detectados solo por A45 / solo por P2 | 539 / 114 | 455 / 118 |
| mediana de la SNR: solo A45 / solo P2 / ambas | 4.7 / 3.1 / 7.7 | 3.6 / 3.2 / 7.8 |

**Común a las cuatro redes** (n = 9586), RMSE z:
- A45 s0 67.71, A45 s1 68.04, P2 s0 70.96 y P2 s1 70.88 nm;
- P2 − A45: +3.25 [+2.34, +4.21] y +2.84 [+2.00, +3.76] nm;
- entre semillas: A45 −0.33 [−1.10, +0.45] y P2 +0.08 [−0.80, +0.95] nm.

**Lectura.**
- Sobre los mismos emisores, P2 es ~3–4 nm peor en z y ~0.7 nm peor lateralmente en las dos semillas. El efecto es pequeño, pero sus IC excluyen 0 y es ~10 veces la diferencia entre semillas.
- La mediana de |dz| casi no cambia (+0.3 a +0.6 nm). El aumento del RMSE viene sobre todo de errores más grandes en una parte de los emisores (sección 2.3: borde axial y cerca del espejo).
- En el global, este empeoramiento se compensa con un efecto de selección: P2 pierde emisores, y sus errores pesaban en el RMSE de A45. Por eso el RMSE z global parece igual. **La conclusión correcta sale de la tabla pareada, no de la global.**
- La razón de confianzas es ~1. La pérdida de recall no es un corrimiento uniforme de la escala de confianza. No se comprobó si esos emisores quedan bajo el umbral con un pico débil (ver Limitaciones).

### 2.3 Por SNR, z y distancia al espejo

Las tablas completas, con IC, están en `p2c_localizacion_rangos.csv`.

![Localización](../figuras/p2_comparacion/fig_p2c_localizacion.png)

*`fig_p2c_localizacion`. a, b) Diferencias globales P2 − A45 con IC 95 %; los cuadrados blancos son las diferencias sobre los mismos emisores, y las x grises, A45 s0 − s1. c) Recall por SNR del real. d–f) ΔRMSE z sobre los mismos emisores por SNR, z y distancia al espejo.*

**z del real.** Δrecall [IC] y ΔRMSE z sobre los mismos emisores; las celdas dan s0 / s1.

| z [nm] | n | Δrecall | ΔRMSE z mismos emisores [nm] |
|---|---|---|---|
| −2500 a −1875 | 536 | **−0.427 [−0.470, −0.385] / −0.147 [−0.179, −0.117]** | **+50.3 [+43.0, +57.5] / +31.5 [+23.3, +39.3]** |
| −1875 a −1250 | 1415 | −0.020 / −0.016 | −0.1 / +1.5 |
| −1250 a −625 | 2089 | −0.022 / −0.029 | −1.2 / +2.7 |
| −625 a 0 | 2413 | −0.008 / −0.015 | +6.8 / +3.7 |
| 0 a 625 | 2450 | −0.006 / −0.023 | −2.6 / +4.6 |
| 625 a 1250 | 2079 | −0.015 / −0.022 | +3.9 / +3.6 |
| 1250 a 1875 | 1454 | −0.018 / −0.010 | +2.1 / −5.8 |
| 1875 a 2500 | 532 | −0.058 / −0.039 | +12.5 / +1.1 |

- **Borde axial negativo (z < −1875 nm, el más lejano del objetivo).** Es el efecto más grande y el más variable entre semillas: A45 detecta 422 / 433 de 536 emisores, P2 solo 193 / 354.
  - Ese rango explica 229 de los 425 TP perdidos en s0 y 79 de los 337 en s1.
  - Los emisores perdidos ahí **no** son débiles: mediana de SNR 8.3 (s0) y 6.9 (s1), frente a 7.4 del rango.
  - La cabeza de reflejos no los marca como reflejo: 2 % / 6 % tienen un reflejo de la cabeza a ≤ 1.5 px.
  - Solo el 9 % / 29 % tiene alguna detección de P2 a ≤ 3 px. Es decir, el volumen no responde ahí; no es que los ponga en otra z.

  Por qué ocurre **no está establecido**. Una hipótesis: en ese rango la PSF del real se parece a la de reflejos con z′ similar, que el decoder compartido aprendió a asignar a la otra salida. No se probó.
- **Fuera de ese rango**, P2 pierde 1.6 (s0) y 2.1 (s1) puntos de recall: de 0.7972 a 0.7815 y de 0.7968 a 0.7761. La pérdida es consistente en las dos semillas y en casi todos los rangos de z.

**SNR del real.**
- La pérdida de recall está en todos los rangos con SNR ≥ 2: −2 a −5 puntos en s0 y −0.6 a −5 en s1. Es mayor entre SNR 2 y 7.
- Con SNR ≥ 15, s0 pierde 4.5 puntos, por el borde axial.
- ΔRMSE z sobre los mismos emisores: +2 a +6 nm desde SNR 3, con IC que excluyen 0 en 9 de esos 10 rangos (las dos semillas).

**Distancia al espejo.** Δrecall y ΔRMSE z sobre los mismos emisores; las celdas dan s0 / s1.

| d [nm] | n | Δrecall | ΔRMSE z mismos emisores [nm] |
|---|---|---|---|
| 0–500 | 373 | **−0.121 / −0.078** | **+13.0 [+6.1, +19.1] / +11.5 [+3.2, +19.7]** |
| 500–1000 | 1060 | **−0.091 / −0.045** | **+7.8 / +9.3** |
| 1000–1500 | 1494 | −0.056 / −0.034 | +2.9 / +5.4 |
| 1500–2000 | 1823 | −0.028 / −0.022 | +3.4 / +4.6 |
| 2000–3000 | 3800 | −0.015 / −0.020 | +1.2 / +3.2 |
| 3000–4000 | 3039 | −0.016 / −0.017 | +2.2 / +0.8 |
| 4000–6000 | 1379 | −0.032 / −0.030 | +5.9 / +2.3 |

**El daño crece hacia el espejo en las dos semillas.** Es justo donde el reflejo se superpone al real y donde la triangulación tendría más valor (`resultados_crlb_espejo.md`): a menos de 1 µm, P2 pierde 5–12 puntos de recall y es 8–13 nm peor en z.

### 2.4 `mejor.pt` frente a `mejor_reales.pt`

En las dos semillas, los dos archivos tienen los mismos pesos (V2), porque los mínimos de val_total y de val_reales cayeron en la misma época, la última. Todas las métricas son idénticas: diferencia 0 en todo, incluidos los IC (`p2c_localizacion.csv`, `P2mejor_s* − P2_s*`), y las predicciones de reflejos también (V6). **La elección del criterio de selección no tuvo efecto en estas corridas.** Con este entrenamiento no se puede saber si lo tendría en otro con un mínimo anterior a la última época.

## 3. Cabeza de reflejos frente al detector clásico de D

Imágenes 1000–1999: 6503 reflejos en el FOV, 3461 de ellos visibles (`p2c_reflejos.csv`). El clásico es el de D: exclusión de 2 px alrededor de las detecciones de A45 de la misma semilla.

### 3.1 Global

| | P2 s0 | clásico s0 | P2 s1 | clásico s1 |
|---|---|---|---|---|
| detecciones | 3353 | 3975 | 3297 | 3969 |
| asociadas a un reflejo (TP) / a uno visible | 3336 / 3214 | 3284 / 2524 | 3287 / 3179 | 3282 / 2525 |
| **precisión** | **0.9949** | 0.8262 | **0.9970** | 0.8269 |
| recall, todos los reflejos en el FOV | 0.5130 | 0.5050 | 0.5055 | 0.5047 |
| **recall de visibles** (cobertura) | **0.9286** | 0.7293 | **0.9185** | 0.7296 |
| recall de no visibles | 0.040 | 0.250 | 0.036 | 0.249 |
| F1, todos | 0.677 | 0.627 | 0.671 | 0.627 |
| **F1, visibles** | **0.961** | 0.756 | **0.956** | 0.757 |
| FP (por imagen) | 17 (0.017) | 691 (0.69) | 10 (0.010) | 687 (0.69) |
| FP sobre un real / duplicados / otros | 6 / 0 / 11 | 73 / 1 / 617 | 4 / 0 / 6 | 69 / 1 / 617 |
| RMSE lateral, todos sus TP [nm] | 27.3 | 47.5 | 27.4 | 47.5 |
| RMSE lateral, TP visibles [nm] | 26.0 | 42.0 | 25.9 | 42.1 |
| sesgo a lo largo de m (s′) [nm] | +0.16 | +10.2 | +0.07 | +10.1 |
| sesgo a lo largo de la línea (t) [nm] | +0.05 | −0.33 | −0.36 | −0.38 |

**Diferencias pareadas, P2 − clásico** (IC 95 %):

| | s0 | s1 |
|---|---|---|
| precisión | +0.169 [+0.155, +0.183] | +0.170 [+0.156, +0.185] |
| recall, todos | +0.008 [−0.009, +0.026] | +0.001 [−0.017, +0.018] |
| recall de visibles | **+0.199 [+0.183, +0.217]** | **+0.189 [+0.172, +0.206]** |
| recall de no visibles | −0.210 [−0.228, −0.192] | −0.213 [−0.231, −0.195] |
| F1, visibles | +0.204 [+0.192, +0.217] | +0.199 [+0.187, +0.212] |
| F1, todos | +0.050 [+0.034, +0.066] | +0.044 [+0.028, +0.060] |
| FP por imagen | −0.674 [−0.741, −0.611] | −0.677 [−0.745, −0.613] |
| RMSE lateral, todos sus TP [nm] | −20.2 [−21.8, −18.5] | −20.1 [−21.8, −18.5] |
| sesgo en s′ [nm] | −10.0 [−11.2, −8.8] | −10.0 [−11.2, −8.8] |

**Mismos reflejos** (detectados por los dos; condicionado):

| | s0 (n = 2527) | s1 (n = 2507) |
|---|---|---|
| RMSE lateral P2 / clásico [nm] | 21.1 / 41.7 | 21.4 / 41.6 |
| **Δ** [nm] | **−20.6 [−22.2, −19.0]** | **−20.2 [−21.9, −18.6]** |
| sesgo en s′, P2 / clásico [nm] | −0.34 [−0.94, +0.23] / +8.96 [+7.90, +10.07] | −0.36 / +8.86 |
| solo P2 / solo clásico | 809 / 757 | 780 / 775 |
| recall de visibles de la unión | 0.947 | 0.941 |

**Sensibilidad** (`p2c_reflejos.csv`):

| variante | qué cambia | resultado |
|---|---|---|
| clásico con exclusión alrededor de los reales **de P2** (`clasico_excl_P2`) | lo que vería un pipeline P2 + D con manchas clásicas | 804 / 723 FP (más que con A45, porque P2 detecta menos reales). Las conclusiones no cambian |
| cabeza con la misma exclusión de 2 px (`P2_excl`) | | quita 2 / 1 FP sobre reales y 14 / 14 TP |
| clásico sin exclusión | | precisión 0.43, con 3850 FP sobre reales |

**Mitad de calibración (0–999), umbral fijo** (`p2c_reflejos_calibracion.csv`): P2 tiene precisión 0.998 / 0.998, recall de visibles 0.925 / 0.920 y 8 / 7 FP; el clásico, 0.833 / 0.835, 0.741 / 0.742 y 690 / 678 FP. Las dos mitades del test dan lo mismo.

### 3.2 Por SNR del reflejo y distancia al espejo

`p2c_reflejos_rangos.csv`; recall sobre todos los reflejos en el FOV de cada rango; las celdas dan s0 / s1.

| SNR del reflejo | n (visibles) | recall P2 | recall clásico | Δ [IC] | RMSE lateral mismos reflejos, P2 / clásico [nm] |
|---|---|---|---|---|---|
| 0–1 | 642 (0) | 0.000 / 0.000 | 0.006 | −0.006 | — |
| 1–2 | 1110 (0) | 0.002 / 0.002 | 0.159 / 0.157 | −0.157 / −0.155 | (n = 1) |
| 2–3.46 | 1290 (0) | 0.093 / 0.082 | 0.450 / 0.449 | **−0.357 [−0.394, −0.322] / −0.367** | 40.3 / 53.9 (n = 65) |
| 3.46–6 | 1347 (1347) | 0.866 / 0.843 | 0.625 / 0.626 | **+0.241 [+0.212, +0.271] / +0.217** | 28.5 / 47.8 |
| 6–12 | 1659 (1659) | 0.963 / 0.960 | 0.775 / 0.775 | **+0.188 / +0.185** | 16.0 / 38.4 |
| 12–25 | 455 (455) | 0.989 / 0.991 | 0.870 / 0.870 | **+0.119 / +0.121** | 10.3 / 36.0 |

| distancia al espejo [nm] | n (visibles) | recall P2 | recall clásico | Δ [IC] | RMSE lateral mismos reflejos, P2 / clásico [nm] |
|---|---|---|---|---|---|
| 0–500 | 183 (134) | 0.645 / 0.645 | 0.344 / 0.339 | **+0.301 [+0.218, +0.382] / +0.306** | 19.3 / 52.1 |
| 500–1000 | 537 (361) | 0.639 / 0.642 | 0.585 / 0.587 | +0.054 [+0.008, +0.100] / +0.056 | 18.6 / 43.3 |
| 1000–1500 | 757 (498) | 0.661 / 0.650 | 0.629 | +0.032 / +0.021 (IC incluye 0) | 19.2 / 41.3 |
| 1500–2000 | 916 (560) | 0.596 / 0.585 | 0.591 / 0.590 | ≈ 0 | 19.2 / 39.1 |
| 2000–3000 | 1917 (1059) | 0.530 / 0.524 | 0.545 | −0.015 / −0.021 (IC incluye 0) | 21.5 / 40.1 |
| 3000–4000 | 1470 (632) | 0.413 / 0.403 | 0.429 | −0.016 / −0.026 (IC incluye 0) | 22.5 / 43.0 |
| 4000–6000 | 723 (217) | 0.285 / 0.277 | 0.297 | −0.012 / −0.021 (IC incluye 0) | 28.7 / 47.6 |

![Reflejos](../figuras/p2_comparacion/fig_p2c_reflejos.png)

*`fig_p2c_reflejos`. a) Recall por SNR del reflejo; la línea punteada es el umbral de visibilidad 3.46. b) Recall por distancia al espejo. c) RMSE lateral sobre los reflejos detectados por los dos. d) Precisión frente a recall de visibles en las imágenes de calibración (0–999), con el barrido del umbral de la cabeza y de k del clásico; los círculos son los puntos fijados de antemano (0.4 y k = 4.5).*

![Ejemplos](../figuras/p2_comparacion/fig_p2c_ejemplos.png)

*`fig_p2c_ejemplos`. Las tres primeras imágenes de evaluación con ≥ 6 reflejos en el FOV (regla fija, P2 s0). La línea discontinua es la intersección del espejo con el plano focal.*

### 3.3 Lectura

- **La cabeza aprendió exactamente su objetivo.** Sobre el umbral de visibilidad detecta 87–99 % de los reflejos, frente a 63–87 % del clásico. Por debajo casi no responde, aunque el clásico encuentra el 16–45 % de esos reflejos. La curva de recall es un escalón en SNR = 3.46: es la huella de haber entrenado solo con los reflejos visibles.
- **Cobertura total igual, composición distinta.**
  - Los dos detectan ~51 % de todos los reflejos en el FOV.
  - P2 cubre los visibles: 93 % frente a 73 %. El clásico compensa con un 25 % de no visibles, de baja SNR y peor localizados (RMSE lateral de 57–89 nm en los rangos de SNR < 3.46).
  - Los dos son complementarios: la unión cubre el 94–95 % de los visibles.
- **Precisión y FP.**
  - El clásico tiene 0.69 FP por imagen, 617 de ellos "otros" (estructura del fondo o halos).
  - La cabeza tiene 0.01–0.02 FP por imagen y casi ninguno sobre reales: 6 / 4 frente a 73 / 69.
  - Para D esto importa, porque la compuerta epipolar acepta reflejos ajenos coherentes con una z errónea de la red (`resultados_fusion_espejo_a45.md`, nota 1).
- **Localización.**
  - La cabeza tiene la mitad de error lateral sobre los mismos reflejos (21 frente a 42 nm), en todos los rangos de SNR y de distancia.
  - No tiene el sesgo de +9 a +10 nm del centroide clásico a lo largo de m. A 45°, z = −s′, así que ese sesgo es coherente con el de −7 a −8 nm que D muestra en z.
  - Como z_tri = −s′ a 45°, el error lateral a lo largo de m pasa 1:1 a z.
- **Cerca del espejo** (d < 500 nm), la cabeza detecta 64.5 % frente a 34 %. Ahí el reflejo está pegado al real y la exclusión de 2 px del clásico lo elimina. Lejos del espejo (> 2 µm), los dos son iguales dentro del IC.
- **Umbral calibrado (secundario, `P2_ucal`).** El umbral que maximiza el Jaccard en 0–999, el mismo criterio con que se eligió el clásico, es 0.1. Es el **borde** de la rejilla: la pasada de umbral bajo se hizo con 0.1. En 1000–1999 da:
  - recall de visibles 0.963 / 0.961;
  - recall total 0.566 / 0.558;
  - precisión 0.974 / 0.975;
  - 0.10 FP por imagen;
  - RMSE lateral 32 nm.

  El punto de operación fijado de antemano (0.4) es conservador. Cualquier umbral entre 0.1 y 0.85 domina al clásico en precisión y en recall de visibles en la calibración (panel d); con 0.9 o más, el recall de visibles cae por debajo del clásico en s1.

## 4. Consistencia entre semillas

| efecto | s0 | s1 | ¿consistente? |
|---|---|---|---|
| `mejor` = `mejor_reales` | sí | sí | sí |
| brecha final de val_reales frente a A45 | +0.0062 | +0.0081 | en signo y en orden de magnitud. s1 tiene un calendario de lr muy distinto |
| Δrecall de reales | −0.033 | −0.026 | sí en signo. La diferencia entre semillas, −0.0068 [−0.0115, −0.0024], viene del borde axial |
| Δrecall en z < −1875 nm | −0.427 | −0.147 | **no** en magnitud |
| Δrecall fuera de ese borde | −0.016 | −0.021 | sí |
| ΔRMSE z, mismos emisores | +3.35 | +3.90 | sí |
| ΔRMSE lateral, mismos emisores | +0.62 | +0.79 | sí |
| cabeza frente a clásico: precisión, recall de visibles, RMSE lateral | +0.169 / +0.199 / −20.2 nm | +0.170 / +0.189 / −20.1 nm | sí, casi idénticos |

Con dos semillas, la variabilidad de entrenamiento se estima con un grado de libertad. Los efectos de la cabeza son ~20 veces mayores que cualquier diferencia entre semillas. Los efectos sobre los reales son pequeños pero del mismo signo en las dos, salvo la magnitud del borde axial.

## 5. Conclusiones

1. **P2 no mantiene del todo la localización de A45.**
   - Pierde 2.6–3.3 puntos de recall y de Jaccard, con FP iguales.
   - Sobre los mismos emisores, es 3–4 nm peor en z y 0.6–0.8 nm peor lateralmente.
   - El RMSE z global igual es un artefacto de selección.
   - El daño es mayor en el borde axial z < −1875 nm (muy variable entre semillas) y cerca del espejo (< 1 µm: −5 a −12 puntos de recall y +8 a +13 nm en z), que es la zona que más le interesa a la fusión geométrica.
   - La causa más probable es la interferencia en el decoder compartido, pero no queda establecida: en s1 la confunde el calendario de lr, y las dos corridas terminaron todavía mejorando.
2. **La cabeza auxiliar detecta los reflejos mucho mejor que el clásico** en todo lo que D necesita: precisión (0.995 frente a 0.83), cobertura de visibles (0.92–0.93 frente a 0.73), error lateral (21 frente a 42 nm en los mismos reflejos), sesgo (≈ 0 frente a +9 nm) y cerca del espejo (64 % frente a 34 %). No supera al clásico en reflejos débiles bajo el umbral de visibilidad, que no estaban en su objetivo.
3. **Los efectos de la cabeza son consistentes entre semillas;** los efectos sobre los reales lo son en signo.
4. **`mejor.pt` y `mejor_reales.pt` son el mismo checkpoint** en las dos semillas: la elección no cambia nada.
5. **¿Pasar a P2 + D?** Sí, con una condición. Las mejoras de la cabeza atacan dos de las tres limitaciones de D (`resultados_fusion_espejo_a45.md`): la precisión de la localización del reflejo y la asociación, por tener menos FP. No mejoran la cobertura total (≈ 51 % en los dos). Pero:
   - **la comparación válida es P2 + D frente a A45 + D, sobre los mismos emisores y también en global** (recall, Jaccard y RMSE z). Una ganancia de P2 + D sobre P2 sola no basta, porque P2 sola es peor que A45 sola;
   - el déficit de P2 en reales cerca del espejo (−5 a −12 puntos de recall) puede comerse parte de la ganancia de D justo donde D más aporta;
   - una alternativa que separa los dos efectos, a discutir y **no** implementada: **A45 (reales) + cabeza de P2 (reflejos) + D**. Usa la red de reales intacta y las detecciones de reflejos de P2, que salen de la misma red, en una pasada aparte. Mide el valor de la cabeza sin el costo de la interferencia.

## Limitaciones

- **Dos semillas.** La variabilidad de entrenamiento se estima con un grado de libertad, y es justo la que separa s0 de s1 en el borde axial.
- **Las dos corridas terminaron en la época 99, todavía mejorando** (el mínimo de las dos pérdidas está en la última época). P2 s1 llegó al lr mínimo en la época 83, y su pérdida de reales está plana desde la ~60. La brecha frente a A45 podría ser en parte de optimización (calendario de lr guiado por la pérdida total) y no de capacidad. No se puede separar sin entrenar.
- **El objetivo de la cabeza y la métrica "recall de visibles" usan la misma definición de visibilidad.** La cabeza está optimizada para esa métrica, y el clásico no. Por eso se reportan también el recall sobre todos los reflejos en el FOV (iguales) y el de los no visibles (clásico mejor).
- **Diferencia de umbral de visibilidad.** P2 usa 3.46 y el Paso 0, 3.4636: 4 de 13 066 reflejos cambian de clase (V8), un efecto despreciable.
- **El umbral alternativo de la cabeza (0.1) está en el borde de la rejilla calibrada.** El óptimo de Jaccard podría estar por debajo. El resultado principal usa 0.4, fijado de antemano.
- **No se comprobó si los reales que P2 pierde quedan bajo el umbral** con un pico débil o si el volumen está realmente vacío ahí. Hacerlo requiere evaluar los reales con un umbral más bajo; como diagnóstico, en la mitad de calibración, no como selección.
- **La hipótesis del borde axial** (confusión entre reales defocalizados y reflejos) no está probada.
- **Lo que no se midió:**
  - la distancia lateral real–reflejo como variable explicativa;
  - la triangulación con los reflejos de la cabeza, que es justo P2 + D, pendiente por decisión;
  - el control sin luz de reflejo para P2.
- **Simulación,** variante cerca, β exactamente 45°, geometría conocida por muestra y espejo ideal. Nada de esto es validación experimental.

## Archivos

| archivo | contenido |
|---|---|
| `figuras/p2_comparacion.py` | este análisis: `manifiesto`, `evaluar`, `reflejos`, `visibilidad`, `analisis`, `verificar` |
| `figuras/p2_comparacion/p2c_entrenamiento.csv` | épocas de los checkpoints, pérdidas, brechas, lr y correlaciones |
| `figuras/p2_comparacion/p2c_localizacion.csv`, `p2c_localizacion_rangos.csv` | reales: global, diferencias, mismos emisores (par y 4 redes), desgloses con IC |
| `figuras/p2_comparacion/p2c_reflejos.csv`, `p2c_reflejos_rangos.csv` | reflejos: global, diferencias, mismos reflejos, sensibilidad, desgloses con IC (1000–1999) |
| `figuras/p2_comparacion/p2c_reflejos_calibracion.csv`, `p2c_reflejos_barrido_calibracion.csv` | punto fijo y barridos en 0–999 |
| `figuras/p2_comparacion/p2c_verificacion.csv`, `p2c_entradas_sha256.json`, `p2c_meta.json`, `p2c_tiempos_evaluacion.csv` | comprobaciones, manifiesto, parámetros y tiempos |
| `figuras/p2_comparacion/fig_p2c_{curvas,localizacion,reflejos,ejemplos}.{png,pdf}` | figuras |
| `<corrida P2>/evaluacion_local_{mejor_reales,mejor}_test_celula45fijo_b45_cerca/` | evaluaciones locales nuevas (`evaluate.py` sin cambios) |
| `localizacion/datos/p2_comparacion/` (ignorado por git) | reales y reflejos de la cabeza por checkpoint y umbral; visibilidad regenerada |
