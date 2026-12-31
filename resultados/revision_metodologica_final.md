# Revisión metodológica final (2026-11-24)

Respuesta, observación por observación, a la revisión crítica de `resultados/resumen_general_proyecto.md` y `resultados/memoria_tecnica_completa_proyecto.md`. El objetivo es corregir la interpretación y verificar los controles del modelo final, **no** mejorar números.

**Restricciones respetadas:**

- no se entrenó nada;
- no se cambió la PSF esférica, ni A45, P2, P3, S45 o sus checkpoints, ni los trackers;
- no se usó el test de semilla 14 con S45;
- no se cambió ningún parámetro ni umbral;
- no se reemplazó ninguna métrica original;
- no se tocó `figuras/analisis_corridas.ipynb`;
- no se hizo ningún commit.

**Controles nuevos** (todos solo inferencia o lectura de predicciones guardadas):

- **Script:** `figuras/revision_controles.py`, con tres subcomandos: `sin_reflejo`, `mismos` y `procedencia`.
- **Tablas:** `figuras/revision/*.csv`.
- **Datos crudos** (no versionados): `localizacion/datos/revision/`.

**Etiquetas:**

- **[conf]**: confirmatorio, conjunto independiente con protocolo previo;
- **[val]**: sobre la validación usada para elegir hiperparámetros o checkpoints;
- **[expl]**: exploratorio, posterior a la evaluación;
- **[rev]**: análisis complementario de esta revisión, que no reemplaza ninguna métrica original.

---

## 1. Correcciones documentales

### 1.1 El modo single y el oráculo

**Observación.** La cobertura comparable al oráculo solo vale sin espurias añadidas. Con espurias, la precisión de identidad es ~0.71 y no cumple el criterio de 0.95.

**Verificación** (`resultados/resultados_tracking_single.md`, semilla 10, 80 secuencias) **[conf]**:

| condición | cobertura | precisión de identidad |
|---|---|---|
| natural, single | 0.929 | 0.999 |
| natural, oráculo | 0.930 | 1 |
| con espurias inyectadas (~7 por cuadro), single | 0.577 | **0.706** |
| con espurias, pista más larga del multi | 0.281 | 0.365 |
| con espurias, máxima confianza por cuadro | 0.238 | 0.250 |

- El criterio fijado de antemano era una precisión de identidad ≥ 0.95, y **no se cumple**.
- En el conjunto de selección la precisión daba 0.88–0.90; ese conjunto era chico y resultó optimista.
- Falla sobre todo con $D_{\text{dif}}$ = 0.2 µm²/s frente a señuelos lentos y persistentes (0.56).

**Corrección.** El resumen ejecutivo, las conclusiones del resumen, las secciones A.14, F.3, J.7 y K de la memoria, y las secciones 0 (introducción), 14.3, 14.5, 15 y 16 del notebook dicen ahora las dos cosas juntas:

- con las detecciones naturales, la cobertura es comparable al oráculo;
- con espurias inyectadas, la precisión de identidad es 0.71 y el criterio no se cumple.

### 1.2 «La mejora viene de la física, no del aprendizaje»

**Observación.** P3 fijo no tiene parámetros entrenados propios, pero depende de A45 y de P2, que sí son redes entrenadas.

**Corrección.** La frase se retira. En su lugar dice:

> El operador P3 fijo no tiene parámetros entrenados propios: su única regla es la ecuación del espejo. Opera sobre el volumen $V$ de A45 y sobre candidatos de reflejo que vienen en parte de la cabeza de P2, y las dos son redes entrenadas. Sus constantes ($\sigma_s$, $\sigma_t$ y los umbrales de la unión) se calibraron en las imágenes 0–999 del test 4 (§3.3). Lo que muestra la ablación es que entrenar parámetros **adicionales** de P3 (P3.0) no mejora a la operación fija.

También se matizan otras dos frases del notebook:

- «Toda la mejora axial sale de una operación sin parámetros entrenados» (secciones 0 y 10);
- «el entrenamiento redescubrió la operación física fija» (sección 8).

### 1.3 Reclasificación de la ablación de P3.0 frente a P3 fijo

**Observación.** La ablación se hizo sobre la validación que se usó para elegir λ y los checkpoints.

**Verificación.**

- `resultados/resultados_p3.md` dice que el checkpoint de P3.0 se eligió por la menor pérdida en la validación (semilla 2, imágenes 1000–2999).
- λ se eligió solo con la validación de s0: 0.1 dio 56.46 nm y 1.0 dio 59.70 nm.
- `resultados/ablacion_p3_fijo_vs_aprendido.md` usa esa misma validación (semilla 2, 2000 imágenes).

**Corrección.**

- La ablación pasa a ser **[val]**, un resultado de validación y no una confirmación: P3.0 − P3 fijo = −0.03 [−0.35, +0.27] / −0.22 [−0.47, −0.02] nm.
- La evidencia independiente son los **tests 5 y 6** **[conf]**:

  | P3 fijo − P3.0 | 5 s0 | 5 s1 | 6 s0 | 6 s1 |
  |---|---|---|---|---|
  | ΔRMSE z de los TP [nm] | +0.17 [−0.23, +0.56] | −0.26 [−0.71, +0.07] | +0.05 [−0.29, +0.46] | +0.02 [−0.18, +0.23] |

  Todos los IC incluyen el 0 (`figuras/p3/p3_fijo_evaluacion.csv`).

Se cambió en:

- la memoria: la tabla de etiquetas, A.11 y E.4;
- el resumen: la Tabla B y la sección 8;
- el notebook: la etiqueta de la sección 8 y la tabla de la 16.

### 1.4 El RMSE z de los TP tiene un criterio de 300 nm

**Observación.** El RMSE z de los TP se calcula con un emparejamiento axial de 300 nm y no equivale al RMSE global sin restricción.

**Verificación.** `localizacion/metricas.py` empareja dentro de un cilindro de 150 nm lateral × 300 nm axial. Un emisor con $|dz|$ > 300 nm no es TP: queda como FN y su detección como FP. Por eso el RMSE z de los TP excluye los errores gruesos por construcción, y cada sistema lo calcula sobre **sus propios** TP.

**Corrección.** La definición quedó en las convenciones de los tres documentos, junto con dos datos:

- el RMSE sin restricción sobre los mismos emisores es de ~210–260 nm (control B), porque lo domina el ~2 % de errores gruesos;
- los errores gruesos se cuentan aparte, con la asociación de dos pasos.

### 1.5 Tracking multi: la mejora de z y la asociación

**Observación.** La ausencia de una mejora significativa de la asociación se obtuvo con una incertidumbre axial común para A45 y P3.

**Verificación** (`resultados/resultados_tracking_p3.md`):

- σ = (15.4, 15.7, **72.0**) nm, el RMS de los TP de los dos modelos juntos, para A45 **y** para P3. Por separado serían 79.9 (A45) y 63.1 nm (P3).
- La prueba de sensibilidad con la σ propia de cada modelo (`tracking_p3_sensibilidad_sigma.csv`) no cambia las conclusiones.

**Corrección** (memoria F.2; resumen §9; notebook 12.0 y 16). La conclusión vale **en este régimen**:

- σ lateral de ~15 nm frente a pasos de 63–200 nm;
- 4–12 partículas en 96 px;
- $D_{\text{dif}}$ verdadero.

**No se afirma** que una mejor $z$ nunca pueda mejorar la asociación. Podría hacerlo en escenas más densas, con más superposición lateral, con $D_{\text{dif}}$ mayor o con una incertidumbre por detección, y nada de eso se probó.

### 1.6 Interpretación de Δχ² en el diagnóstico axial

**Observación.** Hay que comprobar las unidades, y Δχ² < 25 por sí solo no demuestra una confusión probable entre profundidades.

**Unidades** (comprobadas en `figuras/errores_axiales_single.py`, función `distinguibilidad`):

$$\Delta\chi^2(z) = \sum_{ij}\frac{(\mu_{ij}(z) - \mu_{ij}(z_{GT}))^2}{\mu_{ij}(z_{GT}) + \sigma^2_{\text{lect}}}$$

- $\mu$ son fotoelectrones por píxel: el fondo exacto de la muestra más `PSFRecortada` × fotones.
- $\sigma^2_{\text{lect}} = (\sigma_r^2 + 1/12)\,g^2$ en e⁻² (`simulador._var_lectura_e2`).
- Las unidades son consistentes y Δχ² es adimensional.
- La imagen esperada en $z_{GT}$ reproduce la imagen sin ruido (diferencia máxima < 10⁻⁶).

**Cómo se interpreta** (memoria G.4; notebook 14.1.3; resumen §12). Para dos hipótesis con ruido gaussiano de igual covarianza, el error del test ideal es $\Phi(-\sqrt{\Delta\chi^2}/2)$:

| Δχ² | 1 | 4 | 9 | 16 | 25 |
|---|---|---|---|---|---|
| error pareado ideal | 31 % | 16 % | 6.7 % | 2.3 % | **0.6 %** |

- **Δχ² < 25 no implica una confusión probable.** Solo dice que, en ese par, un observador ideal se equivocaría más del 0.6 % de las veces.
- **Valores medidos:**
  - mejor alternativa a ≥ 300 nm en los cuadros gruesos: mediana 6.8 (~10 %);
  - ídem en $z$ < −2 µm: 5.0 (~13 %);
  - cuadros de control correctos: 96 (~10⁻⁶).

  Son cuadros de información **baja**, no de confusión probable.
- **La $z$ que eligió la red es en general distinguible de la verdadera:** mediana de Δχ² 16 en los gruesos (~2 %), 9.5 en $z$ < −2 µm y 23 fuera. Así que una parte de los errores es probablemente **algorítmica**, no solo falta de información.
- **Sesgos del indicador:**
  - es pareado: con muchas alternativas, la probabilidad de confundir alguna es mayor;
  - fija $x$, $y$, fotones y fondo en su valor verdadero, lo que **sobrestima** la distinguibilidad;
  - no incluye el prior de la célula ni la información temporal, que la **aumentarían**.
- **«Límite físico»:** se retira la expresión. Se dice «compatible con información baja; no demostrado como límite».

### 1.7 Dirección de los errores cerca de −2.5 µm

**Observación.** La dirección de los errores axiales cerca de −2.5 µm está condicionada por el borde del rango de predicción.

**Verificación:**

- los emisores evaluables tienen $z_{GT}$ ≥ −2.5 µm;
- los planos de la red llegan a −2.7 µm;
- en las secuencias single, A45 nunca predice por debajo de −2.33 µm (P3, −2.37 µm).

Un error de más de 300 nm **hacia abajo** desde $z_{GT}$ < −2.03 µm caería bajo −2.33 µm, así que es imposible para esta red.

**Corrección** (memoria G.2; notebook 14.1.3 y 16; resumen §12). El «74 de 74 hacia arriba» se presenta como una consecuencia, en buena parte, de la ventana de predicción, y no como evidencia de un sesgo físico. Se mantiene el exceso de ~28 cuadros a igual Δχ² como observación exploratoria. No es independiente del mismo borde.

### 1.8 La estimación de ~5000 imágenes para un S45 nuevo y la diferencia D1 − B

**D1 − B, con la precisión original** (`figuras/s45/s45_val_s45_comparaciones.csv`):

- imágenes correctas: +0.010000000000000009 [+0.0030, +0.0190], es decir, **exactamente 10 imágenes de 1000** (0.948 − 0.938);
- el valor de la tabla es 0.01 más el redondeo binario.

La condición 1 (≥ +0.01 con IC > 0) se cumple **por igualdad** con el umbral: con una imagen menos no se cumpliría. Las otras diferencias D1 − B, con su precisión original:

| métrica | D1 − B | IC 95 % |
|---|---|---|
| recall | +0.00719 | [−0.00118, +0.01667] |
| fracción con $\lvert dz\rvert$ > 300 nm | −0.00385 | [−0.01008, +0.00119] |

**La cifra de ~5000** salía de escalar como $1/\sqrt n$ el semiancho actual del IC de la condición 3b: $h_0$ = 0.625 puntos con $n_0$ = 795 emisores, hasta $h$ = 0.25 puntos. La justificación es esta:

- **Supuestos:** imágenes i.i.d., la misma tasa de eventos (~1.6 %), la misma varianza pareada por emisor, diferencia verdadera nula y aproximación normal.
- **Tamaño:** $n(h) = n_0(h_0/h)^2$.
- **Condición para pasar:** el límite superior queda ≤ +0.5 puntos con probabilidad (potencia) $P$ si $h \le 0.5/(1 + z_P/1.96)$, con $z_P$ el cuantil normal de $P$ (no se escribe $1 - \beta$ para no confundirlo con el ángulo del espejo).

| potencia $P$ (si la diferencia es 0) | semiancho $h$ necesario | emisores evaluables |
|---|---|---|
| 50 % | 0.50 puntos | ~1 240 |
| 80 % | 0.35 puntos | **~2 500** |
| 90 % | 0.30 puntos | ~3 450 |
| ~97.5 % | 0.25 puntos | ~5 000 |

**Corrección.** «~5000» deja de presentarse como un requisito. Se sustituye por esta tabla y queda como una estimación condicionada a los supuestos, no como un cálculo de potencia formal.

En cualquier caso haría falta un **conjunto nuevo**, no ampliar la validación ya vista. El número de **imágenes** es mayor que el de emisores: en la validación hubo 795 emisores evaluables en 1000 imágenes, 166 de ellas vacías.

### 1.9 La tabla de single-object y la línea base clásica

**Verificación** (`resultados/resultados_single_objeto.md`, `figuras/single_objeto/*_metricas.csv`, semilla 11) **[conf]**:

| conjunto | método | ¿ROI manual? | cobertura | precisión | RMSE lateral |
|---|---|---|---|---|---|
| emisores puntuales | single A45 / P3 | no | 0.943 / 0.945 | 1.000 | 22.9 / 22.8 nm |
| | single-object A45 / P3 | no | 0.755 / 0.757 | 0.857 | 65.4 / 65.5 nm |
| | centroide clásico $r$ = 6 | **sí** (simulada: GT del cuadro 0 desplazado ≤ 2 px) | 0.659 | 0.712 | 72.2 nm |
| grupos de 2–3 emisores | single A45 / P3 | no | 0 / 0 | 0 | — (mediana 252 / 264 nm del centro) |
| | single-object A45 / P3 | no | 0.910 / 0.904 | 0.965 / 0.964 | 41.3 / 41.3 nm |
| | centroide clásico $r$ = 6 | **sí** | **0.979** | **0.981** | 46.5 nm |

**Corrección** (memoria F.4; resumen §9; notebook 14.5):

- **La línea base clásica cubre más en los grupos.** No pasa por la asociación, pero necesita una ROI manual, y en esta prueba no hay espurias ni otras estructuras que la confundan.
- **Single no estima el centro del grupo porque resuelve otro problema.** Su modelo es «un emisor puntual + espurias», así que elige una detección por cuadro, la de un emisor del grupo.

### 1.10 Ambigüedades de notación

Se adoptó una notación única en los tres documentos (tabla de notación en las convenciones de la memoria y del resumen, y en la sección 1.2 del notebook):

| antes | ahora |
|---|---|
| $\rho$ como reflectividad | $\eta$ (`ratio_reflejo`) |
| $\rho$ como radio de la pupila | $\rho$, solo con este sentido |
| $\rho$ como correlación de errores | $\operatorname{corr}(e_A, e_{\text{tri}})$ |
| $D$ como coeficiente de difusión | $D_{\text{dif}}$ |
| «D» como sistema | **fusión D** / «A45 + unión + D» (nombre propio); la condición D de S45 se nombra «condición D (S45)» |
| $M$ = 256 (rejilla FFT) | $N_{\text{FFT}}$ |
| $M$ = 66× (aumento) | «aumento nominal 66×», sin símbolo |
| $M(\mathbf f)$ (máscara de recorte) | $T(\mathbf f)$ |
| $K$ = 256 px (recorte de la PSF) | $K_{\text{PSF}}$ |
| $K$ = 3 (ventana de P3) | $K_{P3}$, el semiancho, ±300 nm |

En el notebook no se renombró ninguna variable del código. Solo cambian el texto y las fórmulas de las celdas Markdown.

---

## 2. Controles cuantitativos

**Antes de ejecutar** se comprobó qué había disponible:

- el gemelo sin reflejo (`localizacion/datos/test_celula45fijo_sinrefl_b45_cerca`, 2000 imágenes);
- las predicciones de A45 en él (`evaluacion_local_test_celula45fijo_sinrefl_b45_cerca/predicciones.csv`);
- los candidatos precalculados de P3 para ese test (`localizacion/datos/p3/test4sin_s*.npz`);
- las predicciones guardadas de A45, A45 + unión + D y P3 fijo en los tests 5 y 6.

P3 fijo **nunca se había evaluado** en el gemelo completo: solo en 24 imágenes (notebook, sección 9) y, como P3.0, en las imágenes 1000–1999 (`resultados_p3.md`). Hacía falta una corrida de inferencia por semilla, de 3 a 6.5 minutos en GPU, que se ejecutó.

### 2.1 Control A: P3 fijo sin luz de reflejo **[rev · exploratorio]**

**Protocolo:**

- **Inferencia:** `localizacion/infer_p3.py --modo fijo --semilla {0,1}`, sin cambiar nada. El YAML de procedencia registra π = 1, K = 3, σ_s = 60 / 70.7, σ_t = 51 / 67, ε0 = 0.05, umbral P2 0.4, clásico r = 2 / snr ≥ 4.5, exclusión 2 px y r_dup 175 / 200 nm, más el sha256 de los checkpoints.
- **Imágenes:** las 2000 del gemelo. P3 fijo no calibra nada, así que no hay imágenes de calibración. También se reporta el subconjunto 1000–1999, comparable con el control de P3.0.
- **Comprobaciones:** las imágenes precalculadas de P3 son las del test, bit a bit, y las detecciones de A45 del `.npz` son las de `evaluate.py`.
- **Métricas:** las de `p3_fijo_evaluacion.py` (cilindro 150 / 300 nm; gruesos por la asociación de dos pasos), con bootstrap pareado por imagen (2000 réplicas, semilla 20261127).
- **Tablas:** `figuras/revision/control_a_sin_reflejo.csv`, `control_a_casos_resumen.csv` y `control_a_casos_por_imagen.csv.gz`.

**Métricas globales, 2000 imágenes** (s0 / s1):

| | A45 | A45 + P3 fijo | P3 fijo − A45 [IC 95 %] |
|---|---|---|---|
| detecciones | 10 816 / 10 804 | 10 816 / 10 803 | 0 / −1 |
| TP | 10 407 / 10 375 | 10 407 / 10 374 | 0 / −1 |
| FP | 400 / 421 | 400 / 421 | 0 / 0 |
| Jaccard | 0.7785 / 0.7749 | 0.7785 / 0.7748 | 0.0000 / −0.0001 [−0.0004, +0.0002] |
| RMSE z de los TP [nm] | 73.29 / 72.44 | 73.41 / 72.48 | **+0.11 [+0.04, +0.20]** / +0.04 [−0.06, +0.15] |
| RMSE z sin restricción, mismos emisores [nm] | 210.31 / 209.28 | 210.35 / 209.32 | +0.04 [+0.01, +0.07] / +0.04 [+0.01, +0.08] |
| mediana de $\lvert dz\rvert$, mismos emisores [nm] | 33.44 / 32.78 | 33.51 / 32.82 | +0.07 / +0.04 |
| errores gruesos, mismos emisores | 199 / 214 | 199 / 215 | 0 / +1 |
| RMSE lateral de los TP [nm] | 20.95 / 21.19 | 20.94 / 21.19 | −0.003 / −0.003 |

En las imágenes 1000–1999 el ΔRMSE z de los TP es +0.21 [+0.07, +0.38] / +0.07 [−0.14, +0.28] nm. Para P3.0 en las mismas imágenes `resultados_p3.md` daba +0.18 [+0.05, +0.34] / +0.08 [−0.13, +0.28] nm.

**Casos donde los candidatos espurios modifican la predicción** (s0 / s1). Sin luz de reflejo, todo candidato es espurio.

| | s0 | s1 |
|---|---|---|
| imágenes con algún candidato tras la exclusión | 970 | 977 |
| candidatos (clásico / P2) | 1 788 (1 782 / 6) | 1 794 (1 789 / 5) |
| imágenes cuya salida cambia | **48 (2.4 %)** | **52 (2.6 %)** |
| de ellas, sin ningún candidato | 0 | 0 |
| de ellas, con candidatos solo del detector clásico | 48 | 52 |
| imágenes con distinto número de detecciones | 0 | 1 |
| detecciones con $z$ distinta | 55 | 59 |
| $\lvert\Delta z\rvert$ respecto de A45: mediana / máximo | 1.2 / 236 nm | 0.07 / 253 nm |
| imágenes con $\lvert\Delta z\rvert$ > 100 nm | 6 | 7 |
| emisores cuyo error cambia: mejora / empeora | 19 / 33 | 22 / 34 |
| errores gruesos nuevos / corregidos | 0 / 0 | 1 / 0 |

**Lectura:**

- **Lo que se mantiene.** Sin luz de reflejo no hay ninguna ganancia: todas las diferencias son ≥ 0 o compatibles con 0. La mejora de 16–19 nm en los tests con reflejo **no es un artefacto** de la operación: necesita reflejos reales.
- **Lo que se corrige.** «P3 fijo = A45 sin reflejo» y «tampoco hay daño» eran ciertos en el bloque de 24 imágenes del notebook, pero **no en el test completo**:
  - en el 2.4–2.6 % de las imágenes, candidatos espurios del **detector clásico** (P2 casi no da falsos positivos: 5–6 en 2000 imágenes) cambian la $z$ de alguna detección;
  - empeora más veces de las que mejora (33 / 34 frente a 19 / 22 emisores);
  - el costo medio es pequeño (+0.04 a +0.21 nm en el RMSE z de los TP; IC > 0 en s0), pero existe;
  - algunos cambios individuales son grandes (hasta ~250 nm), y aparece 1 error grueso nuevo y se pierde 1 detección en s1.
- **Riesgo.** Es el caso «candidato espurio sobre la recta epipolar» que el diseño ya había identificado, ahora medido. En datos reales, con más espurias clásicas, el costo podría ser mayor.

### 2.2 Control B: los mismos emisores en los tests 5 y 6 **[rev]**

**Protocolo:**

- **Sistemas:** A45, A45 + unión + D y A45 + P3 fijo, con las predicciones guardadas que dan las cifras originales: `evaluate.py` de A45, `union_test*_s*.csv.gz` con `z_D_iv` y `p3fijo_test*_s*_gpu.csv`.
- **Imágenes:** tests 5 y 6, imágenes 1000–1999, semillas 0 y 1.
- **Bootstrap:** pareado por imagen, como en `p3_fijo_evaluacion.py` (2000 réplicas, semilla 20261127).
- **Selección de los emisores** (la misma para los tres sistemas en cada test y semilla). Se usan dos conjuntos:
  - **TP comunes:** los emisores evaluables que son TP (cilindro 150 / 300 nm) en **los tres** sistemas. Sigue condicionado a $\lvert dz\rvert$ ≤ 300 nm en los tres.
  - **Asociados comunes:** los emisores evaluables asociados en los tres con la asociación de dos pasos (`fusion_espejo.asociar_dos_pasos`): primero el cilindro y luego, con lo que queda libre, solo lateral ≤ 150 nm. Este **sí admite errores > 300 nm** y no depende del error de ningún sistema en particular, salvo que exige una detección a ≤ 150 nm lateral en los tres.
- **Tablas:** `figuras/revision/control_b_mismos_emisores.csv` y `control_b_conteos.csv`.

**Tamaños** (5 s0 / 5 s1 / 6 s0 / 6 s1):

- TP comunes: 5211 / 5227 / 5059 / 5052, frente a 5217–5254 TP propios en el test 5 y 5063–5095 en el 6;
- asociados comunes: 5321 / 5326 / 5176 / 5179.

| métrica | A45 | A45 + unión + D | P3 fijo | P3 fijo − A45 | P3 fijo − (unión + D) |
|---|---|---|---|---|---|
| **RMSE z de los TP, original** [nm] | 73.27 / 73.51 / 74.08 / 74.20 | 60.30 / 61.78 / 62.96 / 62.87 | 54.29 / 55.33 / 58.05 / 58.12 | −18.98 / −18.18 / −16.03 / −16.08 | −6.01 / −6.45 / −4.91 / −4.75 |
| RMSE z, TP comunes [nm] | 73.18 / 73.15 / 73.99 / 73.90 | 60.19 / 61.40 / 62.80 / 62.46 | 53.92 / 55.03 / 57.35 / 57.36 | −19.27 [−21.02, −17.59] / −18.12 [−19.67, −16.56] / −16.63 [−18.30, −15.07] / −16.54 [−18.20, −14.87] | −6.27 [−7.83, −4.76] / −6.37 [−7.68, −5.12] / −5.45 [−6.87, −4.03] / −5.10 [−6.43, −3.79] |
| RMSE z sin restricción, asociados comunes [nm] | 228.5 / 212.6 / 224.0 / 260.4 | 224.8 / 208.9 / 220.3 / 257.4 | 221.3 / 206.9 / 219.5 / 256.0 | −7.20 [−11.63, −4.52] / −5.64 [−7.40, −4.13] / −4.51 [−6.50, −2.01] / −4.41 [−5.69, −3.33] | −3.45 [−7.66, −1.03] / −1.95 [−3.02, −0.74] / −0.83 [−2.41, +1.56] / −1.41 [−2.28, −0.51] |
| mediana de $\lvert dz\rvert$, asociados comunes [nm] | 35.0 / 34.1 / 33.6 / 32.9 | **14.1 / 14.3 / 14.2 / 15.0** | 18.0 / 17.6 / 17.6 / 17.9 | −16.96 [−18.20, −15.78] / −16.52 [−17.69, −15.08] / −16.03 [−17.14, −14.98] / −15.02 [−16.38, −13.93] | **+3.92 [+3.19, +4.59] / +3.28 [+2.73, +3.93] / +3.43 [+2.72, +4.11] / +2.82 [+2.27, +3.54]** |
| fracción con $\lvert dz\rvert$ > 300 nm, asociados comunes | 0.0201 / 0.0182 / 0.0216 / 0.0239 | 0.0201 / 0.0182 / 0.0205 / 0.0236 | 0.0173 / 0.0161 / 0.0191 / 0.0209 | −0.0028 [−0.0046, −0.0013] / −0.0021 [−0.0036, −0.0007] / −0.0025 [−0.0044, −0.0008] / −0.0031 [−0.0050, −0.0013] | −0.0028 [−0.0046, −0.0013] / −0.0021 [−0.0036, −0.0007] / −0.0014 [−0.0030, +0.0002] / −0.0027 [−0.0045, −0.0010] |
| errores > 300 nm, asociados comunes | 107 / 97 / 112 / 124 | 107 / 97 / 106 / 122 | 92 / 86 / 99 / 108 | −15 / −11 / −13 / −16 | −15 / −11 / −7 / −14 |

**Comprobación.** Los RMSE z originales se reproducen exactamente desde las predicciones guardadas, igual que los de `p3_fijo_evaluacion.csv`.

**Lectura:**

- **Sobre los mismos TP, las diferencias son las de la métrica original** (|Δ| ≤ 0.6 nm). El cambio del conjunto de TP entre sistemas no explica la mejora.
- **El RMSE sin restricción** está dominado por el ~2 % de errores gruesos (~210–260 nm en los tres sistemas). Ahí la mejora de P3 fijo es mucho menor en términos relativos:
  - frente a A45, −4.4 a −7.2 nm (todos los IC < 0);
  - frente a la fusión D, −0.8 a −3.5 nm, con un IC que incluye el 0 (6 s0).
- **La fusión D tiene menor mediana de $\lvert dz\rvert$ que P3 fijo** (14–15 nm frente a 17.6–18.0 nm, con IC > 0 en los cuatro casos). En el error típico, la fusión dura por triangulación es más precisa que la redistribución suave de P3. P3 fijo gana en el RMSE (menos errores de 60–300 nm) y en los errores gruesos. Por eso «P3 fijo mejora a la fusión D» queda acotado a esas métricas: no es mejor en todas.
  - **Hipótesis sin probar:** el ancho de 60 nm de la evidencia de P3 (elegido contra el aliasing de planos cada 100 nm) y la lectura por centro de masa en ±2 planos mezclan la $z$ triangulada con la forma de $V$, mientras que D usa la triangulación con su σ de 11.7 nm.
- **Errores gruesos.** P3 fijo tiene 11–16 menos que A45 (IC < 0). La fusión D no cambia ninguno en el test 5 y corrige 6 / 2 en el test 6.

### 2.3 Procedencia de las cifras de A45 + unión + D **[rev]**

**Observación.** Las cifras de unión + D en tests distintos se parecen mucho, en particular los errores gruesos de A45 y de A45 + unión + D, que coinciden en el test 5. Había que confirmar que salen de su propio CSV.

**Comprobación** (`figuras/revision/procedencia_union_D.csv`). Cada test y cada semilla tienen su archivo: `localizacion/datos/p3/eval/union_test{5,6}_s{0,1}.csv.gz`.

| test, semilla | filas (1000–1999) | sha256 | fracción con $z$ distinta de A45 | TP / FP / RMSE z / gruesos recalculados = tabla |
|---|---|---|---|---|
| 5 s0 | 5459 | c1d0f0dc055e7bc8… | 0.979 | 5217 / 239 / 60.295 / 108 ✔ |
| 5 s1 | 5500 | 13a128a4a1780e18… | 0.984 | 5237 / 258 / 61.780 / 99 ✔ |
| 6 s0 | 5334 | f17474465698863b… | 0.976 | 5072 / 259 / 62.956 / 108 ✔ |
| 6 s1 | 5359 | 668a90b2760f0d40… | 0.975 | 5065 / 289 / 62.867 / 124 ✔ |

- Los cuatro archivos son distintos.
- La $z$ de unión + D difiere de la de A45 en el ~98 % de las detecciones.
- Todas las cifras de `p3_fijo_evaluacion.csv` se reproducen leyendo cada CSV.

En el test 5, los errores gruesos de A45 y de unión + D coinciden (107 / 97 sobre los asociados comunes). Es coherente con el diseño de la fusión D: su compuerta χ² (3σ, ~135 nm según `diseno_p3_physics_informed.md`) rechaza los pares cuya triangulación está lejos de $z_A$, así que la fusión no suele tocar los errores gruesos. No se verificó caso por caso. En el test 6 corrige 6 / 2.

---

## 3. Revisión adicional de la física

### 3.1 Polarización y efectos vectoriales de NA alta en Yeast6_1

**Consultado:**

- `resultados_suma_canales.md`;
- `resultados_psf_real.md`, a través de las citas de los otros informes;
- `resultados_psf_esferica_yeast6_1.md`;
- `resultados_calibracion_pupila.md`;
- `resultados_multideteccion_yeast6_1.md`;
- `resultados_datos_reales.md`.

**La hipótesis está justificada como hipótesis**, y se incluyó en la memoria (H) y en el notebook (13.4). No está demostrada.

- **A favor:**
  - dos canales con un analizador de polarización por mitad del chip;
  - NA 1.1 en agua, con $\theta_{\max}$ ≈ 55.6°: con ese ángulo, la PSF después de un analizador lineal no es axisimétrica;
  - los lóbulos del reflejo **giran ~90° entre canales** y el segundo lóbulo del real no aparece en el izquierdo;
  - ninguna aberración escalar del camino común reproduce eso: con cinco Zernike, el residuo es ≥ ~40 %;
  - el espejo metálico refleja s y p de forma distinta.
- **En contra o incompleto:**
  - para un emisor isótropo, la suma de dos analizadores ortogonales debería ser axisimétrica, y la suma equilibrada mantiene lóbulos (flujo 2/1 0.29), un núcleo asimétrico y anillos excéntricos;
  - el registro entre canales (166 nm de mediana) y la transmisión distinta (~2.8×) contaminan la suma.

  El analizador solo no lo explica todo: haría falta además un dipolo con orientación fija o lenta, una aberración dependiente de la polarización o un objeto no puntual.
- **Prueba que decide:** un z-stack de perlas en los dos canales (`resultados_calibracion_espejo.md`).

### 3.2 Muestreo exacto del banco de PSF

`simulador.rejilla_z` se ejecutó con el `config_simulador.json` del test 5:

- **531 planos de −7600 a +3000 nm cada 20.000 nm**: 255 planos bajo −2500, 251 en [−2500, 2500] y 25 sobre +2500;
- la configuración pide `z_banco_nm` = [−7596.27, 3000]; el código extiende la rejilla de 20 nm que contiene exactamente los planos de ±2500 nm, así que el primer plano es −7600;
- `signo_q` = +1 (`anillos_hacia_objetivo` = True) y `K_psf_usado` = 256.

**Corrección.** Los documentos decían «−7596 a +3000 nm (531 planos)». Ahora dicen «531 planos de −7600 a +3000 nm (pedido: −7596.27)».

`resultados_a45_espejo.md` ya daba la cifra correcta.

### 3.3 Origen de las constantes de incertidumbre de P3

Verificado en `models/p3.py`, `diseno_p3_physics_informed.md`, `estado_p3.md` y `resultados_p2_union_detectores.md`:

| constante | valor | origen |
|---|---|---|
| $\sigma_{s,o}$ | 60.0 / 70.7 nm | $\sqrt{\sigma_{\text{loc},o}^2 + \sigma_{\text{aa}}^2}$, con $\sigma_{\text{loc}}$ = 11.7 nm (P2) y 39 nm (clásico tras la unión), la dispersión de la triangulación calibrada en las imágenes **0–999 del test 4**. $\sigma_{\text{aa}}$ ≈ 59 nm es un ancho mínimo contra el aliasing: el Paso 0 midió un error de lectura < 1 nm desde σ ≈ 60 nm con planos cada 100 nm en $s'$ |
| $\sigma_{t,o}$ | 51 / 67 nm | $\sqrt{\sigma_{t,o}^2 + (49\ \text{nm})^2}$, con $\sigma_{t,o}$ = 13.9 / 45.5 nm de la misma calibración y 49 nm = 2 vóxeles, el radio de la ventana del centro de masa |
| $K_{P3}$ | 3 planos | el radio de supresión axial del postproceso; decisión de diseño |
| $\varepsilon_0$ | 0.05 | diseño; no se barrió |
| unión | conf ≥ 0.4, snr ≥ 4.5, 2 px, $r_{\text{dup}}$ 175 / 200 nm | calibrados en 0–999 del test 4, en etapas anteriores |

**Conclusión:**

- ninguna constante se ajustó con los tests 5 / 6 ni con la validación;
- pero sí hay calibración con datos simulados (test 4, 0–999);
- $\varepsilon_0$ y $K_{P3}$ no se optimizaron, así que la sensibilidad del resultado a ellos **no se conoce**.

Se agregó como tabla en la memoria (D.4) y en el notebook (sección 4.4).

### 3.4 Procedencia de las cifras de unión + D

Ver §2.3: cada test sale de su propio CSV.

### 3.5 La magnificación de 66×

- **Es un valor nominal.** `magnificacion: float = 66.0` es el valor por defecto de todos los simuladores desde el primero (`legado/sim_imagenes.py`, `simulador_psf/config.py`, `simulador_nuevo/simulador.py`), y da 98.485 nm/px con el píxel de 6.5 µm.
- **No hay una medida en el repositorio:** ni rejilla, ni micrómetro de platina, ni perlas a distancias conocidas.
- **Yeast6_1:** se usan 98.48 nm/px porque los metadatos (0.4 µm/px) son incompatibles con el montaje. `analisis_datos_reales.py` dice que «el de los metadatos está mal», pero esa elección **tampoco es una calibración**.
- **Lo que no se pudo verificar:** un error de escala afectaría directamente la conversión lateral y, a través de $s' = -z$, la escala de la $z$ triangulada.

Se documentó en la memoria (B.1 y L.3), en el resumen (§4) y en el notebook (1.2).

---

## 4. Conclusiones: cuáles se mantienen, se matizan o se retiran

### Se mantienen

1. **A45 no usa el reflejo para $z$** (factorial; H1 rechazada) **[conf]**.
2. **P3 fijo mejora la $z$ de A45 en los tests independientes 5 y 6:**
   - −16 a −19 nm en el RMSE z de los TP, con la métrica original y sobre los mismos TP;
   - −4.4 a −7.2 nm en el RMSE sin restricción;
   - −11 a −16 errores gruesos;

   con todos los IC < 0 **[conf]** + **[rev]**.
3. **Sin luz de reflejo no hay ganancia:** la mejora necesita reflejos reales **[rev]**.
4. **Entrenar parámetros adicionales de P3 (P3.0) no mejora a P3 fijo** en los tests 5 y 6 (|Δ| ≤ 0.26 nm, IC con 0) **[conf]**.
5. **En el tracking multi**, P3 mejora la $z$ de las pistas (68.2 → 48.9 nm) y el control con oráculo atribuye la ganancia de α a la localización **[conf]**.
6. **Con detecciones naturales**, el modo single tiene una cobertura comparable al oráculo **[conf]**.
7. **S45 no se acepta** según el criterio pre-registrado. El test de semilla 14 no se usó con S45.
8. **Yeast6_1:**
   - el pipeline corre;
   - la $z$ no está validada;
   - la imagen de la partícula no corresponde al modelo de emisor puntual.

### Se matizan

1. **«P3 fijo es physics-informed sin parámetros entrenados»** → no tiene parámetros entrenados **propios**. Depende de A45 y de P2, y sus constantes se calibraron en el test 4 (0–999).
2. **«P3 fijo mejora a la fusión D»** → en el RMSE z (de los TP y sin restricción, salvo un IC) y en los errores gruesos, sí. En la mediana de $\lvert dz\rvert$, la fusión D es mejor por 3–4 nm.
3. **«La ablación muestra que el aprendizaje no aporta»** → en la validación **[val]**, donde P3.0 se eligió. La evidencia independiente son los tests 5 y 6.
4. **«La asociación del tracking multi no mejora»** → con una σ_z común (y también con la σ propia de cada modelo) en este régimen. No se generaliza.
5. **«El modo single iguala al oráculo»** → solo sin espurias añadidas. Con espurias, la precisión de identidad es 0.71 y el criterio de 0.95 no se cumple.
6. **«Los errores axiales grandes son compatibles con información limitada por fotones»** → son cuadros de información baja (error pareado ideal ~10 %), pero la $z$ elegida por la red suele ser distinguible de la verdadera. Una parte es probablemente algorítmica.
7. **«Los errores de $z$ < −2 µm van todos hacia arriba»** → en buena parte es una consecuencia del borde de la ventana de predicción.
8. **«S45 cumple la condición 1»** → por igualdad exacta con el umbral (10 de 1000 imágenes).
9. **Single-object** → recupera el centro de luz sin ROI. El centroide clásico con ROI manual cubre más (0.98 frente a 0.91) en grupos sin espurias.

### Se retiran

1. **«La mejora viene de la física, no del aprendizaje».**
2. **«Sin reflejo, P3 fijo = A45; tampoco hay daño»**, como afirmación sobre el test completo. Era cierta solo en el bloque de 24 imágenes: en el test completo cambia el 2.4–2.6 % de las imágenes, con un costo medio de +0.04 a +0.21 nm.
3. **«Δχ² < 25 = la imagen casi no distingue profundidades»** y cualquier mención de un «límite físico».
4. **«Hacen falta ~5000 imágenes para resolver S45»** como requisito. Se sustituye por la tabla de tamaños de §1.8.
5. **«El banco de PSF va de −7596 a +3000 nm»**. Va de −7600 a +3000 nm.

---

## 5. Archivos

**Nuevos:**

- `resultados/revision_metodologica_final.md` (este informe);
- `figuras/revision_controles.py` (controles A y B y procedencia; solo lee predicciones guardadas);
- `figuras/revision/`: `control_a_sin_reflejo.csv`, `control_a_casos_resumen.csv`, `control_a_casos_por_imagen.csv.gz`, `control_b_mismos_emisores.csv`, `control_b_conteos.csv` y `procedencia_union_D.csv` (en total, < 60 KB);
- `localizacion/datos/revision/`, no versionado: la salida de `infer_p3.py` en el gemelo sin reflejo (CSV + YAML de procedencia por semilla).

**Modificados:**

- `resultados/resumen_general_proyecto.md`;
- `resultados/memoria_tecnica_completa_proyecto.md`;
- `notebooks/visualizacion_modelo_physics_informed.ipynb`, que pasa de 165 a 168 celdas:
  - Markdown corregido en las celdas de documentación y en nueve celdas Markdown originales (secciones 1, 3, 8, 9, 10, 14.1.3 y 14.3) además del índice de la celda 0, solo texto; ninguna celda de código original cambió;
  - una sección nueva, **17. Revisión metodológica**, con las tablas de los controles leídas de `figuras/revision/` y 6 verificaciones;
  - las verificaciones finales pasan a la sección 18: **87 de 87 OK**;
  - la figura `doc_2_emisor_reflejo_simulado.png` se regeneró, solo con la etiqueta $\rho \to \eta$.

**Reproducción:**

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
for s in 0 1; do LD_PRELOAD=$LD $PY localizacion/infer_p3.py localizacion/datos/test_celula45fijo_sinrefl_b45_cerca \
    --modo fijo --semilla $s --dispositivo cuda --procesos 12 --salida localizacion/datos/revision/p3fijo_test4sin_s${s}_gpu.csv; done   # ~3-6.5 min por semilla
$PY figuras/revision_controles.py sin_reflejo     # control A, ~1 min
$PY figuras/revision_controles.py mismos          # control B, ~5 s
$PY figuras/revision_controles.py procedencia     # ~10 s
```
