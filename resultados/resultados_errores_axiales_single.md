# Errores axiales grandes del modo single (A45 y P3 fijo): diagnóstico (2026-11-22)

**Tipo de resultado: EXPLORATORIO.** Diagnóstico hecho después de la evaluación confirmatoria de `resultados_tracking_single.md` y sobre sus mismos datos. No reemplaza ni corrige ningún resultado confirmatorio; las cifras confirmatorias que se citan aquí están marcadas como tales.

- **Restricciones:** no se entrenó nada, y no se cambiaron A45, P2, P3, la PSF esférica, los trackers ni sus parámetros. No se tocó el test de la semilla 14.
- **Lo único nuevo que se corrió:**
  - la inferencia congelada, repetida paso a paso para ver el volumen, que no se había guardado. Reproduce exactamente las detecciones guardadas: 7787 de A45 y 7787 de P3, idénticas;
  - el simulador, para regenerar las mismas muestras (bit a bit iguales a `secuencias.npy`) y medir la distinguibilidad física.

**Preguntas:**
1. ¿Cómo depende el error axial de A45 y de P3 de la profundidad real, de los fotones y de la visibilidad del reflejo?
2. ¿Los errores grandes son fallos de detección, de la selección del máximo axial, de la asociación temporal o de una corrección P3 insuficiente?
3. ¿Las predicciones equivocadas tienen máximos secundarios cerca de la profundidad verdadera?
4. ¿Por qué P3 funciona con el reflejo visible pero no corrige ciertos errores?
5. ¿Por qué los informes de single dan reducciones de RMSE z de ~9.6 y ~3.4 nm?

## Respuesta corta

**Hay dos limitaciones algorítmicas menores, y el resto de los errores es compatible con información limitada por fotones** (interpretación exploratoria, no un límite demostrado):

- **Compatible con información limitada por fotones (la mayor parte):** los errores gruesos y los fallos de detección son de emisores débiles.
  - La mediana es de ~1000–1500 fotones por cuadro; con ≥ 2500 fotones, la fracción gruesa es ≤ 0.4 % fuera de z < −2 µm.
  - En esos cuadros la imagen casi no distingue la z verdadera de otra a ≥ 300 nm: en el 93 % de los cuadros gruesos existe una z alternativa con Δχ² < 25 (real + reflejo).
  - Es compatible con que la imagen no tenga información suficiente. **No demuestra un límite físico fundamental:** Δχ² es un indicador por cuadro, no una cota para todo estimador, y no incluye el prior de la célula ni la información temporal.
- **Algorítmica de la red, en el borde inferior del rango axial (z < −2 µm):**
  - A45 nunca predice por debajo de −2.33 µm, aunque el rango llega a −2.5 µm.
  - Ahí todos los errores gruesos van hacia arriba (100 %), y el 54 % tiene un segundo máximo del volumen cerca de la z verdadera que pierde frente al pico menos profundo.
  - A igual información física, la red falla 2–4 veces más en z < −2 µm que entre −2 y −1.5 µm.
  - Exceso atribuible a la red: ~28 cuadros, el 17 % de los gruesos y el 0.36 % de los cuadros evaluables.
- **Estructural de P3:**
  - P3 solo redistribuye la masa en ±3 planos (±300 nm) alrededor del máximo de A45, así que no puede corregir un error de más de ~300 nm por construcción;
  - en el 94 % de los cuadros gruesos, además, no hay ningún candidato de reflejo en la línea epipolar: el reflejo de un emisor débil no se detecta.

**Ni la asociación temporal ni la selección entre detecciones producen errores axiales grandes:** 7 cuadros de 7920.

**Decisión (2026-11-22, aprobada por el estudiante):** este diagnóstico es el resultado final de la etapa. Se conservan A45 + P3 fijo y los tres modos de tracking (multi, single y single-object). **No se implementan mejoras nuevas por ahora**: las de la sección final quedan solo como posibles trabajos futuros. Presentación en el notebook `notebooks/visualizacion_modelo_physics_informed.ipynb`, subsección 14.1.3.

## Datos y método

- **Datos:** las 80 secuencias de evaluación del modo single (`figuras/tracking_single_sim.py`, semilla 10). Son 100 cuadros a 10 Hz de una partícula en la célula con espejo a 45°: D = 0.02 / 0.2 µm²/s, reflejo visible (ratio 0.45–1) o débil (0.1–0.2), fotones de 1000 a 30 000 (log-uniforme), deteccion natural (sin espurias añadidas). 7920 cuadros evaluables.
- **Salidas:** las ya guardadas de A45 y P3 fijo (semilla 0) y del modo single (umbral de posterior 0.9).
- **Error grueso:** \|dz\| > 300 nm (el radio axial de la evaluación) en una salida a ≤ 150 nm lateral del emisor.
- **Script:** `figuras/errores_axiales_single.py`, con las partes:
  - `perfiles` (GPU, ~30 min): en cada cuadro, el perfil axial del volumen de A45 (V) y del corregido por P3 (V') en la columna del GT (máximo en ±1 px lateral), con la confianza «masa» del postproc, y la evidencia epipolar E de P3 en la posición del GT;
  - `distinguibilidad` (CPU, ~13 min): Δχ²(z) = Σ (μ(z) − μ(z_GT))² / (μ(z_GT) + σ²_lectura), con μ la imagen esperada (fondo exacto, recorte de pupila y la reflexión que corresponde a cada z). Se calcula con real + reflejo (la imagen) y con solo el real. Es el doble de la log-verosimilitud esperada a favor de la z verdadera: Δχ² = 25 significa que un estimador ideal confundiría esas dos z con probabilidad ~0.6 %;
  - `analisis`: clasificación de cada cuadro, tablas (`figuras/errores_axiales/*.csv`, `tablas.txt`) y figuras.
- **Clases de cada cuadro evaluable** (modo single):
  - **correcto:** la salida está a ≤ 150 nm lateral con \|dz\| ≤ 300 nm;
  - **detección:** ninguna detección de la red a ≤ 150 nm lateral del emisor;
  - **asociación:** había una detección del emisor con \|dz\| ≤ 300 nm, pero el tracker eligió otra cosa (otra detección, un hueco o una espuria);
  - **grueso, máximo secundario:** la única detección del emisor tiene \|dz\| > 300 nm, y el volumen tiene un máximo local a ≤ 300 nm de la z verdadera, fuera de la ventana de supresión del pico elegido y con confianza ≥ 0.1;
  - **grueso, sin alternativa en el volumen:** lo mismo, pero sin ese máximo.

## 1. Error axial frente a profundidad, fotones y reflejo

![](../figuras/errores_axiales/fig_errores_axiales_profundidad.png)

- **Profundidad** (paneles a–c):
  - **el error grueso se concentra en z < −2 µm:** 16–17 % de las detecciones laterales, frente a 0.2–3 % en el resto, igual con reflejo visible o débil y en A45 y P3;
  - **la red tiene un piso:** nunca predice z < −2.33 µm (A45) o −2.37 µm (P3), y en esa franja su sesgo mediano es de +118 nm incluso sin contar los gruesos. La nube se comprime hacia arriba;
  - hay además saltos aislados a z positiva (+0.2…+2 µm), que vienen sobre todo de emisores de ~1000 fotones.
- **Fotones** (panel d): con 1000–1500 fotones, el 60 % de las detecciones en z < −2 µm son gruesas (16 % en el resto). Con 1500–2500, 13 % frente a 3 %; con 2500–4000, 1.6 % frente a 0.4 %; desde 4000 fotones, 0 en los dos casos.
- **Reflejo** (panel e, sin los gruesos):
  - con reflejo visible, P3 baja la mediana de \|dz\| de ~27 a ~12 nm en casi todo el rango, y de 102 a 64 nm en z < −2 µm;
  - con reflejo débil no cambia nada;
  - la fracción gruesa no depende del reflejo (panel c).
- **Detección** (panel f): los cuadros sin ninguna detección del emisor (7 % del total) son de emisores con < 2000 fotones, en todo el rango de z; con > 2000 fotones se detecta el 97–100 %.
- **Datos de entrenamiento:** solo el 2.8 % de los emisores del simulador de A45 cae en z < −2 µm (la densidad uniforme en la esfera cae hacia los polos). En z > +2 µm hay lo mismo (2.7 %), pero ahí la red no falla, porque es el lado de los anillos de la PSF.

## 2. ¿De dónde vienen los errores grandes?

![](../figuras/errores_axiales/fig_errores_axiales_clases.png)

| P3 fijo + single (7920 cuadros) | cuadros | % |
|---|---|---|
| correcto | 7194 | 90.8 |
| **detección** (ninguna detección del emisor) | 555 | 7.0 |
| asociación temporal / elección entre detecciones | 7 | 0.09 |
| grueso, con máximo secundario cerca de la verdad | 54 | 0.68 |
| grueso, sin alternativa en el volumen | 110 | 1.39 |

A45 + single da prácticamente lo mismo: 7183 / 557 / 7 / 52 / 121.

**Errores gruesos de P3 por franja y magnitud** (`errores_axiales_magnitud_gruesos.csv`):

| franja | moderados (300–600 nm) | saltos (> 600 nm) | hacia arriba | con máximo secundario | sin evidencia de reflejo | fotones (mediana) |
|---|---|---|---|---|---|---|
| z < −2 µm | 57 | 17 | **74 de 74** | 40 | 72 | 1032 |
| z ≥ −2 µm | 61 | 29 | 57 de 90 | 14 | 83 | ~1250 |

**Lectura:**
- **Asociación temporal:** casi no contribuye (7 cuadros). El modo single elige la misma detección que el oráculo en 164 de los 168 gruesos del oráculo, y nunca elige un grueso cuando había una detección del emisor con buena z.
- **Detección:** es el fallo más frecuente (7 %), pero no produce errores axiales: deja huecos. Ocurre con emisores de < 2500 fotones.
- **Errores gruesos:** son de la localización por cuadro de la red, y P3 no los corrige (sección 4). Hay dos poblaciones:
  - **en z < −2 µm**, todos hacia arriba y casi siempre moderados: el pico del volumen está desplazado unos 400 nm hacia el foco. Es una compresión en el borde del rango;
  - **en z ≥ −2 µm**, con los dos signos, más saltos y casi sin alternativa en el volumen: emisores débiles.

## 3. ¿Hay máximos secundarios cerca de la profundidad verdadera?

![](../figuras/errores_axiales/fig_errores_axiales_perfiles.png)

- **(a)** Perfil axial de A45 en la columna del GT de cada cuadro grueso, ordenado por la z verdadera (puntos celestes; trazos blancos: la z elegida). En z < −2 µm (abajo) se ve una sola masa ancha, corrida hacia arriba respecto de la verdad. Los saltos lejanos (arriba) son picos estrechos sin masa cerca de la verdad.
- **(b)** Perfil mediano alineado en la z verdadera:
  - en los cuadros correctos, un pico centrado en 0;
  - en los **gruesos moderados**, un pico de confianza alta (~0.85) centrado en +0.4 µm, con algo de masa en la verdad;
  - en los **saltos**, casi nada en la columna del GT (mediana < 0.12).
- **(c)** Confianza del máximo local más alto a ≤ 300 nm de la verdad, fuera de la ventana de supresión del pico elegido:
  - **P3:** hay un máximo con confianza ≥ 0.1 en el 33 % de los gruesos (54 de 164). En z < −2 µm es el 54 % (40 de 74), y fuera de ese borde solo el 16 % (14 de 90);
  - **sobre el umbral del postproc (0.4):** solo el 4 % de los gruesos (7 de 164). En el resto, ese máximo secundario es más débil que el umbral, así que no sale como detección y no hay nada que el tracker pueda elegir.

**Respuesta:** en la mitad de los errores del borde inferior, la red sí pone algo de masa en la profundidad verdadera, pero casi siempre por debajo del umbral y mucho más baja que la del pico desplazado. Fuera del borde y en los saltos casi nunca: ahí la red no tiene una segunda hipótesis.

## 4. Por qué P3 funciona con reflejo visible y no corrige estos errores

![](../figuras/errores_axiales/fig_errores_axiales_p3.png)

- **(a) Cuando hay evidencia, apunta a la z verdadera.** Hay evidencia epipolar (un candidato de reflejo de P2 o del detector clásico en la línea epipolar) en el 79 % de los cuadros con reflejo visible y en el 35 % con reflejo débil. Su máximo cae en la z verdadera a la resolución de un plano.
- **(c) P3 solo corrige dentro de ±300 nm.** Reduce errores de A45 de hasta ~300 nm, a veces casi por completo, y más allá no mueve la z. Es la ventana W = {\|k − k_A\| ≤ 3} de `models/p3.py`, con dz = 100 nm: la masa se redistribuye solo cerca del máximo de A45, así que una evidencia fuera de la ventana no tiene efecto.
- **(b) Por qué no corrige los 164 gruesos de P3:**

  | | sin evidencia | evidencia en otra z | evidencia en z_GT, fuera de la ventana | evidencia en z_GT, dentro |
  |---|---|---|---|---|
  | gruesos de P3 | **155 (94 %)** | 1 | 8 (5 %) | 0 |
  | gruesos de A45 | 155 | 1 | 10 | 7 (P3 los corrigió) |

  - **Sin evidencia:** el reflejo de un emisor de ~1000 fotones (ratio · N, recortado y más desenfocado que el real) no lo detectan ni P2 ni el detector clásico. P3 no tiene con qué corregir.
  - **Fuera de la ventana:** en 8 cuadros la evidencia señalaba la z verdadera, pero a > 300 nm del máximo de A45.
  - **Evidencia en otra z (1 cuadro: secuencia 9, cuadro 10):** solo hay una mancha del detector clásico, desplazada ~400 nm (~4 px) a lo largo de la línea epipolar respecto del reflejo verdadero, que está muy desenfocado (z′ = −4.24 µm). Indica z = −1.90 µm, que coincide con la z equivocada de la red (verdadera −2.30 µm, elegida −1.91 µm), y cae dentro de la ventana: P3 confirma el error en vez de corregirlo.
  - **Total:** 155 + 1 + 8 + 0 = 164.
- **Por qué funciona con reflejo visible:** los errores típicos de A45 (25–35 nm, sin los gruesos) caen dentro de la ventana, y la evidencia del reflejo está y apunta bien. Con reflejo débil la evidencia existe en solo un tercio de los cuadros y P3 casi no actúa.

## Información de la imagen frente a algoritmo: distinguibilidad (exploratorio)

![](../figuras/errores_axiales/fig_errores_axiales_distinguibilidad.png)

| Δχ² (mediana) | z predicha, real + reflejo | z predicha, solo real | mejor z alternativa a ≥ 300 nm, real + reflejo | ídem, solo real |
|---|---|---|---|---|
| cuadros gruesos (193) | 16 | 6.9 | 6.8 | 2.1 |
| gruesos, z_GT < −2 µm (76) | 9.5 | 5.2 | 5.0 | 0.8 |
| gruesos, z_GT ≥ −2 µm (117) | 23 | 9.1 | 11.5 | 4.1 |
| cuadros de control correctos (300) | — | — | 96 | 27 |

- **(a, b) Los gruesos ocurren donde la imagen casi no distingue profundidades.** En el 93 % de los cuadros gruesos (100 % en z < −2 µm) hay una z a ≥ 300 nm con Δχ² < 25 frente a la verdadera; en los de control, solo en el 27 %. El reflejo duplica la información (Δχ² con / sin), pero en estos cuadros no alcanza.
- **(c) A igual información, la red falla más en el borde** (`errores_axiales_igual_informacion.csv`, todos los cuadros con detección y z_GT < −1.5 µm, IC de Wilson):

  | mín. Δχ² a ≥ 300 nm | z < −2 µm | −2 a −1.5 µm |
  |---|---|---|
  | 0–3 | 0.37 [0.27, 0.49] (70) | 0.44 [0.29, 0.61] (34) |
  | 3–10 | **0.22** [0.16, 0.29] (174) | **0.08** [0.04, 0.13] (142) |
  | 10–30 | **0.11** [0.06, 0.18] (109) | **0.03** [0.01, 0.07] (174) |
  | > 30 | 0 (125) | 0 (824) |

  - Con Δχ² < 3 las dos franjas fallan igual: es compatible con que ahí la imagen casi no tenga información.
  - Con Δχ² de 3 a 30, la franja z < −2 µm falla 2.8–3.8 veces más.
  - Con las tasas de −2 a −1.5 µm se esperarían 47.5 gruesos en z < −2 µm; hay 76. **Exceso: ~28 cuadros**, el 17 % de los gruesos de P3 y el 0.36 % de los cuadros.
- **(d) La ambigüedad física y el error de la red van en sentidos opuestos.** En z < −2 µm, la alternativa físicamente más parecida suele estar **más abajo** (mediana −316 nm, hacia el borde del rango, donde la PSF del lado compacto casi no cambia). La red se equivoca **hacia arriba** (+458 nm); coinciden en signo solo en el 21 % de los gruesos. La red no confunde las dos z más parecidas: no puede ir más abajo (piso en −2.33 µm) y se corre hacia el foco.

**Interpretación** (hipótesis, no probada aquí): el exceso del borde es coherente con
- el piso aprendido en el extremo del rango (el mismo comportamiento que `resultados_celula.md` describió para la red `celula`: «nunca predice z < −1982 nm»);
- muy pocos emisores de entrenamiento allí (2.8 %);
- el lado compacto de la PSF, donde la forma cambia poco con z;
- solo 2 planos de margen bajo −2.5 µm.

Separar estos factores necesitaría un experimento con reentrenamiento, que no se hizo.

## 5. Las dos reducciones de RMSE z: métricas y subconjuntos distintos

![](../figuras/errores_axiales/fig_errores_axiales_rmse.png)

Todas sobre las mismas 80 secuencias, con detección natural (IC 95 % por bootstrap de secuencias; `errores_axiales_conciliacion_rmse.csv`):

| comparación | RMSE z de los correctos en el plano (la de los informes) | RMSE z con \|dz\| ≤ 300 nm | mediana de \|dz\| | fracción \|dz\| > 300 nm |
|---|---|---|---|---|
| P3 − A45, modo single | **−3.4** [−6.3, −2.0] (219 → 216) | **−9.6** [−13.7, −6.0] (76 → 67) | −9.6 [−13.0, −6.1] (34 → 24) | −0.001 |
| P3 − A45, oráculo | −3.3 [−6.0, −1.9] | −9.7 [−13.7, −5.9] | −9.6 | −0.001 |
| P3 − A45, asociación de A45 fija | −2.3 [−5.1, −0.8] | −9.5 [−13.7, −5.8] | −9.8 | −0.001 |
| A45: oráculo − single (**no es P3**) | +9.5 [+1.4, +18.3] | +0.09 | +0.01 | +0.0003 |
| P3: oráculo − single (**no es P3**) | +9.6 [+1.3, +18.8] | +0.03 | +0.02 | +0.0003 |

- **−3.4 nm** (confirmatorio, `resultados_tracking_single.md`): RMSE de todos los cuadros correctos en el plano, que incluye los ~2 % de errores gruesos (de cientos de nm a 4 µm). Esos errores dominan la RMSE (~220 nm), y P3 no los toca, así que la mejora queda diluida.
- **−9.6 nm** (exploratorio, condicionado): la misma comparación, en las mismas salidas, contando solo \|dz\| ≤ 300 nm. **No sustituye a la métrica global ni es confirmatorio:** el subconjunto se elige por el propio error. Esta es la métrica de las evaluaciones por imagen (cilindro 150/300 nm de `evaluate.py` y de `s45_evaluacion.py`: C − A = −12.8 nm en la validación de S45). La mediana de \|dz\| da lo mismo (−9.6 nm).
- **+9.6 nm de la tabla de comparaciones del informe de single** (`tracking_single_comparaciones.csv`, natural, oráculo − single): **no mide P3**. El oráculo elige la detección más cercana en el plano, sin mirar z, y cae en 2–3 cuadros gruesos de ~4 µm que el modo single deja de lado. Con el cilindro vale +0.0, así que lo producen esos pocos cuadros extremos.

**Conclusión:** no hay contradicción. P3 reduce el error axial típico unos 10 nm (−29 % en la mediana) y no cambia la fracción de errores gruesos. Cualquier RMSE que incluya los gruesos esconde esa mejora. Para comparar sistemas conviene informar las tres cosas por separado: la RMSE con \|dz\| ≤ 300 nm (o la mediana), la fracción gruesa y la cobertura.

## ¿Mejorar o conservar?

**Decidido: conservar el sistema como está** y no implementar mejoras nuevas por ahora. Razones:
- la mayoría de los errores grandes y de los huecos son de emisores débiles, en un régimen compatible con poca información en la imagen (no demostrado como límite fundamental);
- la parte algorítmica identificable es pequeña en número: ~28 cuadros del borde, más 8 que P3 podría haber corregido con una ventana más ancha, sobre 7920. Es grande por cuadro (cientos de nm), pero no cambia ninguna conclusión;
- la asociación temporal no es el problema.

**Posibles trabajos futuros** (ninguno se implementará por ahora; cada uno necesitaría una pregunta, una hipótesis y una línea base aprobadas):
1. **Borde inferior del rango axial.** Hipótesis: el piso y la compresión de z < −2 µm se deben al extremo del rango de entrenamiento y a pocos ejemplos. Prueba mínima: reentrenar A45 con el rango axial extendido (p. ej. ±3 µm), cambiando una sola variable, y comparar la fracción gruesa a igual Δχ² en z < −2 µm. Si el exceso de ~28 cuadros no baja, la hipótesis se refuta. Requiere entrenar: no se hizo.
2. **Una marca de fiabilidad sin GT** (postproceso, sin cambiar el modelo). Con las mismas detecciones, la fracción gruesa es del 37–39 % con conf de 0.4–0.7, del 8–16 % con conf de 0.7–1 fuera de z_pred < −2 µm, y del 0–2.6 % con conf > 1 (`errores_axiales_fiabilidad.csv`). Marcar las z con conf < 1 como poco fiables cubriría el 65 % de los gruesos (125 de 192 detecciones gruesas) marcando el 13 % de las detecciones. Habría que fijar el umbral en el conjunto de selección (semilla 9) y comprobarlo en otro.
3. **Ventana de P3.** Ensanchar la ventana solo cuando la evidencia es fuerte rescataría como mucho 8 de 164 cuadros, y arriesga mover detecciones correctas hacia evidencia errónea. Por ahora no se justifica.

**Limitaciones de este diagnóstico:**
- es una sola semilla de red (s0) y un solo conjunto (semilla 10), ya usado en la evaluación confirmatoria; no se replicó en la semilla 11;
- la clasificación usa umbrales fijados aquí (máximo secundario ≥ 0.1, evidencia ≥ 0.1, \|dz\| > 300 nm);
- Δχ² es un indicador de información por cuadro, calculado con el modelo exacto del simulador; no es una cota para todo estimador, y no incluye el prior de la célula ni la información temporal;
- todo es en simulación: en datos reales (Yeast6_1), la z de la red tiene problemas de dominio distintos (`resultados_tracking_single.md`, sección Yeast6_1).

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
LD_PRELOAD=$LD $PY figuras/errores_axiales_single.py perfiles          # ~30 min GPU (verifica las detecciones guardadas)
$PY figuras/errores_axiales_single.py distinguibilidad analisis        # ~13 min CPU + ~1 min
```
