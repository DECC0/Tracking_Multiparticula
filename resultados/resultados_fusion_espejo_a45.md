# Control de la Etapa 0 sobre A45: ¿la fusión geométrica D sigue aportando información axial?

Análisis sin entrenar y sin correr ninguna CNN. Completa el criterio que quedó pendiente en `resultados_a45_espejo.md`: la ganancia de D sobre A45 frente a la que tuvo sobre A.

**Pregunta.** Con una CNN entrenada con β = 45° fijo (A45), ¿la triangulación con el reflejo y su fusión D (`figuras/fusion_espejo.py`, sin cambios en su algoritmo) siguen mejorando la z de la red como mejoraban la de A?

**Hipótesis previa (H_D).** Sí, de forma comparable, y sin correlación entre los errores de la red y los de la triangulación. Es lo que predice el experimento A45: esa red no usa el reflejo para z.

## Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/fusion_espejo_a45.py manifiesto                          # sha256 de las entradas que solo se leen
$PY figuras/fusion_espejo_a45.py detectar --procesos 14              # manchas en los dos tests de semilla 4 (~45 s)
$PY figuras/fusion_espejo_a45.py analisis                            # fusion_espejo.analisis para A, A45_s0, A45_s1 (~3.5 min)
$PY figuras/fusion_espejo_a45.py comparar verificar                  # comparaciones pareadas y 18 comprobaciones (~25 s)
```

- **Algoritmo.** `figuras/fusion_espejo_a45.py` no reimplementa nada: importa `fusion_espejo`, apunta sus constantes al test de semilla 4 y a las evaluaciones locales de cada red, y llama a sus funciones. Son las mismas funciones de detección, emparejamiento B y D, calibración, fusión, métricas, desgloses, sensibilidad y control sin reflejo. Las figuras de la Etapa 0 no se repiten por red.
- **Único cambio en `fusion_espejo.py`.** El archivo de CRLB pasa a ser opcional: si no existe, solo las columnas `crlb_solo` y `crlb_conjunta` quedan en NaN. Con el archivo presente, el comportamiento es idéntico.
  - **Regresión:** volví a correr el `analisis` original hacia una carpeta temporal. Sus 13 CSV son **idénticos byte a byte** a los de `figuras/fusion_espejo/`.
  - `fusion_espejo.py verificar`: 12 de 12 pasan. `tracking/tests/test_tracking.py`: 17 tests OK.
- **Datos, todos existentes y de solo lectura:**
  - `localizacion/datos/test_celula45fijo_b45_cerca`: 2000 imágenes, semilla 4, β = 45° en todas;
  - su gemelo `..._sinrefl_...`, el control sin luz de reflejo;
  - las `predicciones.csv` de las evaluaciones locales del experimento A45 (umbral 0.4) para **A, A45 s0 y A45 s1, sobre exactamente las mismas escenas**.

  No hay CRLB para este test: no se calculó, por decisión explícita.
- **Calibración, solo con las imágenes 0–999, por separado para cada red:** detector (r, k), σ_t, σ_red(conf), σ_tri(snr), σ(fotones del reflejo) y ρ. **Todas las cifras son de las imágenes 1000–1999.** Las compuertas de 3σ y la exclusión de 2 px son las de la Etapa 0 y no se ajustaron.
- **Bootstrap.** IC 95 % por bootstrap de imágenes, 2000 remuestreos.
  - Dentro de cada red, el de `fusion_espejo` (semilla 1).
  - Para las comparaciones entre redes, un bootstrap propio pareado por escena (semilla 20261120), con los mismos pesos para las tres redes. Los emisores se alinean por (`video_id`, `frame`, `particle_id`).
- **Variabilidad.** El IC mide la variabilidad entre imágenes. La variabilidad entre entrenamientos se ve como la diferencia entre A45 s0 y s1.

**Verificaciones** (`figuras/fusion_espejo_a45/fa45_verificacion.csv`: 18 de 18 pasan):

| | comprobación | resultado |
|---|---|---|
| E0 | entradas que solo se leen: `mejor.pt`, `predicciones.csv` y `gt_eval.csv` locales de las tres redes, los dos tests y los CSV de `figuras/a45_espejo/` y `figuras/fusion_espejo/`. Se compara el sha256 antes y después | 52 archivos, ninguno cambió |
| V0, V1 | β = 45 en todo el test; la triangulación con el reflejo GT reproduce z | max \|z_tri − z\| = 4.1·10⁻¹² nm (13 108 emisores) |
| V4 | la asociación de `fusion_espejo` reproduce la evaluación local de cada red | TP y RMSE z idénticos al `gt_eval.csv`: A 9735 y 79.353 nm; A45 s0 10 333 y 73.819; A45 s1 10 339 y 74.328 |
| V5, V6 | asociadas ≥ TP del cilindro; un emisor por detección, sin duplicados | pasan |
| V7 | los brazos recalculados para las comparaciones dan las mismas tablas que `analisis` (determinismo) | pasa |
| V8 | sin CRLB, solo las columnas `crlb_*` quedan en NaN | pasa |

Las tres redes eligieron en la calibración **el mismo detector que la Etapa 0** (r = 2, k = 4.5), con σ_t = 21.4–21.6 nm.

## Tabla principal: CNN sola frente a CNN + D

Imágenes 1000–1999 del test de semilla 4. La cobertura es la fracción de las detecciones asociadas a un emisor evaluable que D empareja con un reflejo.

| | A | A + D | A45 s0 | A45 s0 + D | A45 s1 | A45 s1 + D |
|---|---|---|---|---|---|---|
| detecciones asociadas | 4926 | | 5214 | | 5244 | |
| cobertura de D (% incorrectos) | | 53.9 % (1.36 %) | | 53.3 % (1.48 %) | | 52.9 % (1.19 %) |
| **RMSE z, cobertura propia de D** [nm] | 68.8 | 38.9 | 61.8 | 45.1 ¹ | 55.3 | 31.3 |
| ganancia de D sobre su cobertura [IC] | | **−29.9 [−32.9, −27.3]** | | **−16.7 [−24.7, −9.1]** ¹ | | **−24.1 [−27.0, −21.2]** |
| mediana \|e\|, cobertura de D [nm] | 30.1 | 12.9 | 26.1 | 12.5 | 26.9 | 12.8 |
| **mismos emisores, cubiertos por D en A y en A45 s** [nm] | 57.9 / 57.7 ² | 29.2 / 29.7 ² | 50.4 | 28.7 | 51.7 | 29.7 |
| ganancia de D, mismos emisores [IC] | | −28.7 [−31.2, −26.3] / −28.0 [−30.6, −25.6] ² | | −21.7 [−24.1, −19.4] | | −22.1 [−24.5, −19.6] |
| A45 + D − A + D, mismos emisores [IC] | | | | **−0.50 [−0.90, −0.10]** | | **−0.07 [−0.45, +0.31]** |
| ganancia D(A45) − ganancia D(A), mismos emisores [IC] | | | | +7.0 [+5.6, +8.6] | | +6.0 [+4.2, +7.8] |
| **todas las asociadas** (D con la z de la red donde no hay reflejo) [nm] | 249.1 | 245.6 | 242.4 | 240.4 | 246.3 | 244.0 |
| ganancia de D, todas [IC] | | −3.5 [−4.8, −2.6] | | −2.0 [−2.6, −1.4] | | −2.2 [−2.7, −1.9] |
| fracción con \|e\| > 300 nm, todas | 2.3 % | 2.2 % | 2.1 % | 2.1 % | 2.2 % | 2.2 % |
| global: Jaccard (cilindro 150/300 nm) | 0.719 | 0.720 | 0.763 | 0.763 | 0.764 | 0.764 |
| global: RMSE z de los TP [nm] | 78.9 | 68.9 | 73.5 | 65.7 | 74.6 | 66.5 |

¹ El valor de A45 s0 lo infla **un solo** par incorrecto que pasó la compuerta, con un error de −1666 nm. La red se equivocó por −1518 nm, y la compuerta aceptó un reflejo ajeno coherente con esa z errónea. Sin los emisores con |e_D| > 300 nm (1, 2 y 1 en A, s0 y s1), D queda en **32.0, 31.5 y 30.5 nm** en las tres redes, frente a 62.3, 54.4 y 55.1 nm de la red sola.

² Hay dos conjuntos de mismos emisores: el común entre A y A45 s0 (n = 2558) y el común entre A y A45 s1 (n = 2566). La columna de A da los dos valores.

**Entre semillas, mismos emisores:**
- ganancia D(s0) − ganancia D(s1): +0.9 [−0.5, +2.2] nm (n = 2559);
- A45 s0 + D − A45 s1 + D: −0.34 [−0.72, +0.06] nm;
- sobre todas las asociadas comunes, la diferencia de ganancias es +0.08 [−0.39, +0.55] nm.

## Descomposición de la ganancia

`fa45_resumen.csv`; fuente: `figuras/fusion_espejo_a45/<red>/fusion_espejo_mismos.csv`. Valores para A / A45 s0 / A45 s1.

**1. Triangulación geométrica**, sobre la cobertura de D:

| | A | A45 s0 | A45 s1 |
|---|---|---|---|
| triangulación sola (z_tri en la cobertura, D_sel) − red | −28.3 [−31.5, −25.1] | −14.3 [−21.8, −7.6] ¹ | −21.4 [−24.7, −18.3] |
| fusión D − triangulación sola | −1.6 [−3.0, −0.5] | −2.4 [−3.9, −1.4] | −2.6 [−3.4, −1.9] |
| σ robusta en los pares correctos: red / triangulación / D [nm] | 44.5 / 17.8 / 17.8 | 38.3 / 17.7 / 17.0 | 39.6 / 17.8 / 17.3 |

Casi toda la ganancia viene de la geometría. La fusión agrega apenas 2–3 nm sobre la triangulación sola, como en la Etapa 0, porque la triangulación pesa entre 5 y 6 veces más.

**2. Filtrado de asociaciones.** D no quita ni agrega detecciones: solo rechaza los pares reflejo–real inconsistentes con la z de la red.

| | A | A45 s0 | A45 s1 |
|---|---|---|---|
| incorrectos sin compuerta en z (emparejamiento de B) | 5.8 % | 5.6 % | 5.5 % |
| incorrectos con la compuerta de D | 1.36 % | 1.48 % | 1.19 % |
| fusión con los pares de B, sin compuerta (D_sin_comp), frente a la red sobre la cobertura de B | +285 [+209, +367] | +210 [+139, +282] | +194 [+115, +286] |
| D_corrGT (correspondencia del GT, sin compuerta) − red, sobre todas las asociadas | −14.3 | −23.6 | −26.1 |
| D − red, sobre todas las asociadas | −3.5 | −2.0 | −2.2 |

- **El aporte de la z de la red está en la asociación.** Sin ella, la triangulación empeora z en cientos de nm.
- La distancia entre D (−2 a −3.5 nm) y D_corrGT (−14 a −26 nm) es lo que queda por ganar con una asociación perfecta. Con un emparejamiento correcto, la geometría corregiría parte de los errores gruesos de la red, que la compuerta deja pasar sin cambios.

**3. Cobertura.**
- D cubre el 53–54 % en las tres redes; B, el 39 %; con la correspondencia GT, el 59–60 %.
- La cobertura no depende de la red. La fija la detectabilidad del reflejo: hay unas 4000 manchas candidatas en el test con reflejo frente a unas 900 en el test sin reflejo.

**4. Rendimiento global** (cilindro de `evaluate.py`):
- D no cambia la detección: ΔJaccard [+0.0003, +0.0025] en A y ≈ 0 en A45, con IC que incluyen 0.
- D baja el RMSE z de los TP 8–10 nm en las tres redes: 78.9 → 68.9 en A, 73.5 → 65.7 en A45 s0 y 74.6 → 66.5 en A45 s1.
- Sobre todas las asociadas, la ganancia es pequeña (−2 a −3.5 nm), porque el RMSE lo dominan el ~2 % de errores gruesos (|e| > 300 nm), y D no los corrige.

## Controles

| control | A | A45 s0 | A45 s1 |
|---|---|---|---|
| **sin reflejo** (`..._sinrefl_...`, misma calibración): cobertura de D | 0.06 % | 0.04 % | 0.02 % |
| sin reflejo: D − red, sobre todas las asociadas [nm] | +0.013 [−0.000, +0.048] | +0.005 [0, +0.016] | +0.000 [0, +0.000] |
| sin reflejo: Jaccard de la red = Jaccard de D | 0.723 | 0.779 | 0.773 |
| **correspondencia GT** (B_corrGT, D_corrGT): cobertura / incorrectos | 59.7 % / 0 | 59.1 % / 0 | 59.1 % / 0 |

La mejora de D desaparece sin la luz del reflejo, en las tres redes: depende de observar el reflejo.

## Correlación entre los errores de la red y los de la triangulación

Pares correctos de D en la evaluación (`<red>/fusion_espejo_correlacion.csv`):

| | A | A45 s0 | A45 s1 | Etapa 0 (A, semilla 3) |
|---|---|---|---|---|
| n | 2618 | 2736 | 2741 | 2607 |
| ρ del núcleo (\|e\| < 4σ en los dos) | +0.019 | −0.006 | +0.019 | +0.026 |
| ρ con todos | +0.049 | +0.046 | +0.069 | +0.042 |
| ρ en la calibración (imágenes 0–999) | +0.001 | +0.011 | +0.004 | −0.002 |

ρ es cercana a 0 en las tres redes y no cambia con A45. **Una correlación lineal cercana a cero no demuestra independencia estadística.** Es compatible con errores no correlacionados en el núcleo, pero no excluye dependencias no lineales ni en las colas. El caso de A45 s0 de la nota 1 es justamente una dependencia en la cola: un error grueso de la red arrastra a la triangulación a través de la asociación.

## Sensibilidad a errores sistemáticos de calibración

`fa45_sensibilidad.csv`, [`fig_fa45_sensibilidad`](../figuras/fusion_espejo_a45/fig_fa45_sensibilidad.png). Errores comunes a todas las imágenes; las σ son las de la calibración con la geometría verdadera.

- **El sesgo sistemático es puramente geométrico, igual para las tres redes:**
  - **β:** 27.4 nm por 0.25°, es decir, **~110 nm por grado**;
  - **línea:** **98.5 nm por px** (1 px = 98.48 nm).

  Coincide con la Etapa 0 (116 y 100 nm).
- **Error en el caso base.** Con calibración perfecta, el sesgo de D sobre su cobertura es de −7 a −8 nm, por el sesgo del centroide del reflejo que ya documentó la Etapa 0. Eso hace asimétrico el punto de empate.
- **Empate** entre D y la red sola sobre la cobertura de D (por interpolación de la rejilla de la Etapa 0):

| | A | A45 s0 | A45 s1 |
|---|---|---|---|
| δβ | ≈ −0.5° / +0.65° | ≈ −0.4° / +0.55° | ≈ −0.4° / +0.6° |
| línea | ≈ −0.6 / +0.7 px | ≈ −0.4 / +0.6 px | ≈ −0.45 / +0.65 px |

  Como A45 sola es 6–7 nm mejor, la ventana de tolerancia se **estrecha ~0.1° en β y 0.1–0.2 px en la línea** respecto de A.
- **Cobertura con δβ = ±1°:** baja de 53 % a 38–46 %. Con ±2°, a 15–24 %. Es igual en las tres redes.
- **φ:** las tablas están en el CSV y no se resumen aquí; la conclusión de la Etapa 0 (φ actúa sobre todo rompiendo el emparejamiento) no depende de la red.

## Comparación con la Etapa 0 original (contextual)

**No es la misma prueba.** Cambia el test (semilla 3 frente a semilla 4) y la distribución de β (sorteado en [40, 50]° frente a 45° fijo). Además, en la columna de A45 cambia la red.

| | Etapa 0: A, semilla 3, β 40–50° | A, semilla 4, β = 45° | A45 s0 / s1, semilla 4 |
|---|---|---|---|
| cobertura de D (incorrectos) | 53.2 % (1.4 %) | 53.9 % (1.36 %) | 53.3 % (1.48 %) / 52.9 % (1.19 %) |
| ganancia de D, cobertura propia [nm] | −29.0 [−32.3, −25.5] | −29.9 [−32.9, −27.3] | −16.7 [−24.7, −9.1] ¹ / −24.1 [−27.0, −21.2] |
| D − triangulación sola [nm] | −2.8 [−3.5, −2.2] | −1.6 [−3.0, −0.5] | −2.4 / −2.6 |
| ganancia de D, todas las asociadas [nm] | −2.9 [−3.5, −2.4] | −3.5 [−4.8, −2.6] | −2.0 / −2.2 |
| σ robusta red / triangulación / D [nm] | 46.9 / 17.7 / 17.0 | 44.5 / 17.8 / 17.8 | 38.3 / 17.7 / 17.0 · 39.6 / 17.8 / 17.3 |
| ρ del núcleo | +0.026 | +0.019 | −0.006 / +0.019 |

**A en el test nuevo reproduce la Etapa 0:** las diferencias están dentro de los IC. Por eso el cambio de test no explica lo que cambia con A45.

## Interpretación

**1. D sigue siendo complementaria a A45, y la información está en la geometría.**
- Sobre los mismos emisores, D baja el RMSE z de A45 en 22 nm (IC que excluye 0, en las dos semillas), y el de A en 28–29 nm.
- La triangulación sola explica casi toda la ganancia; la fusión agrega 2–3 nm.
- ρ ≈ 0, igual que con A.
- Ni la ganancia de D ni la correlación dicen nada sobre la PSF de A45: la ganancia viene del reflejo, y desaparece sin él (control).

**2. La ganancia menor de A45 no indica que haya aprendido la geometría del espejo.**
- La ganancia de D es 6–7 nm menor con A45 que con A, pero sobre los mismos emisores **A45 + D ≈ A + D**: −0.5 [−0.9, −0.1] y −0.07 [−0.45, +0.31] nm. Las dos fusiones llegan al mismo ~29 nm.
- Lo que cambia es el punto de partida: A45 sola es 6–7.5 nm mejor que A sobre esos emisores. La diferencia de ganancias (+7.0 y +6.0 nm) **es casi exactamente** esa ventaja.
- Esto es lo esperable cuando la triangulación domina el peso de la fusión: el resultado final lo fija la geometría, y mejorar la red no se suma.
- El experimento A45 mostró que esa ventaja de partida **también la tiene A45_sin**, la red sin luz de reflejo: no viene del reflejo.
- Que ρ siga ≈ 0 es coherente con esa lectura. Una red que hubiera incorporado la triangulación tendría errores que se parecen a los de la triangulación.
- Las dos son **evidencias de complementariedad, no pruebas de independencia ni de ausencia de aprendizaje geométrico**. Un control directo sería aplicar D a A45_sin. No se corrió, porque no era parte del plan aprobado. Además, A45_sin detecta el 71 % de los reflejos dentro de su rango como emisores, y eso alteraría la exclusión de manchas de D.

**3. Sobre el umbral de 3 nm.** El criterio previo («|Δ_D(A45) − Δ_D(A)| ≤ 3 nm») **no se cumple**: la diferencia es de +6 a +7 nm, con IC que excluyen 3. Pero tampoco se cumple la condición de la alternativa: Δ_D(A45) sigue siendo 75–79 % de Δ_D(A), no menos de la mitad.
- La lectura correcta no es «A45 absorbió parte de la información del reflejo». Es: **la ganancia de D depende del punto de partida de la red, y el sistema fusionado converge al mismo error, fijado por la geometría.**
- El criterio de 3 nm resultó mal planteado para esta situación. Comparar las ganancias es menos informativo que comparar los sistemas fusionados sobre los mismos emisores.
- Esto cierra el último criterio de rechazo de H1 de A45 en el sentido de H0: **la información axial del reflejo sigue sin explotar por la CNN y la recupera la geometría explícita.**

**4. Lo que D no resuelve, igual con A que con A45:**
- **Errores gruesos de la red** (~2 % con |e| > 300 nm): dominan el RMSE global, y la compuerta en z los deja pasar sin cambios. D_corrGT muestra que una asociación correcta corregiría parte: −14 a −26 nm sobre todas.
- **Cobertura:** 53 %, limitada por el detector clásico de reflejos.
- **Asociaciones incorrectas** que la compuerta acepta cuando la red está groseramente equivocada. Son pocas (1.2–1.5 %), pero cada una cuesta cientos de nm (nota 1).
- **Calibración:** ~110 nm de sesgo por grado de β y ~98 nm por px de línea, independientes de la red.

## Implicaciones para una futura arquitectura physics-informed (sin proponer implementación)

Esto describe lo observado; cualquier diseño sigue pendiente de discusión y aprobación.

- **El objetivo a superar es A45 + D, no A45.** Sobre los emisores con reflejo detectable, A45 + D ≈ 29 nm, y mejorar solo la PSF de la red apenas cambia ese número. Una red physics-informed tendría que mejorar alguna de estas tres cosas:
  1. la **cobertura** del reflejo (53 %);
  2. la **asociación**, sobre todo cuando la red está groseramente equivocada: es el margen D → D_corrGT;
  3. la **precisión de la localización del reflejo** (σ_tri ≈ 18 nm, más el sesgo de 7–8 nm del centroide).

  Ninguna de las tres la ataca hoy la CNN.
- **El problema central es la asociación, no la fórmula.** p_ref = p − 2[(p − p0)·n]n ya se aplica exactamente en D. Lo que falla es decidir qué mancha es el reflejo de qué real. Una restricción geométrica en la pérdida que suponga la correspondencia conocida no atacaría el modo de falla observado.
- **Una correlación distinta de cero entre la red y la geometría sería un diagnóstico útil**, no un problema. Si una red futura usara el reflejo, ρ(e_red, e_tri) debería dejar de ser ≈ 0, y la fusión con covarianza (D_cov) pasaría a ser relevante. Con A y A45, D_cov = D_iv.
- **La calibración limita a cualquier enfoque geométrico, aprendido o explícito.** Hace falta |δβ| ≲ 0.25° y una línea con error ≲ 0.25 px para conservar casi toda la ganancia, y en datos reales eso requiere el z-stack de beads (`resultados_calibracion_espejo.md`). Una red entrenada con β fijo hereda la misma sensibilidad.

## Limitaciones

- Simulación, variante cerca, β exactamente 45° y espejo ideal; el modelo geométrico de la triangulación es el mismo que el del simulador.
- No hay CRLB por emisor para este test: no se puede comparar D con la cota conjunta, como hizo la Etapa 0.
- Con dos semillas de A45, la variabilidad de entrenamiento es una estimación tosca. Aquí resultó pequeña frente a los efectos: ganancia s0 − s1 de +0.9 [−0.5, +2.2] nm.
- Las métricas sobre la cobertura de D condicionan a reflejos detectables y consistentes, que es un sesgo de selección. Por eso se dan también sobre todas las asociadas y en el cilindro global.
- Detector y compuertas fijados en la Etapa 0. El detector se volvió a elegir por red en las imágenes 0–999 y salió el mismo.
- Por cuadro, sin tracking.

## Archivos

| archivo | contenido |
|---|---|
| `figuras/fusion_espejo.py` | Etapa 0; único cambio: CRLB opcional (regresión byte a byte de sus 13 CSV) |
| `figuras/fusion_espejo_a45.py` | este experimento: `manifiesto`, `detectar`, `analisis`, `comparar`, `verificar` |
| `figuras/fusion_espejo_a45/<red>/fusion_espejo_*.csv` | las tablas de la Etapa 0 para cada red (A, A45_s0, A45_s1), incluidas la sensibilidad y el control sin reflejo |
| `figuras/fusion_espejo_a45/fa45_resumen.csv` | una fila por red con la descomposición (cobertura, triangulación, filtrado, global, controles, ρ) |
| `figuras/fusion_espejo_a45/fa45_comparacion.csv` | comparaciones entre redes pareadas por emisor, con IC (incluye semillas) |
| `figuras/fusion_espejo_a45/fa45_rangos.csv`, `fa45_sensibilidad.csv` | desgloses y sensibilidad de las tres redes juntas |
| `figuras/fusion_espejo_a45/fa45_verificacion.csv`, `fa45_entradas_sha256.json`, `fa45_meta.json` | comprobaciones, manifiesto de entradas y parámetros del bootstrap |
| `figuras/fusion_espejo_a45/fig_fa45_ganancias.{png,pdf}`, `fig_fa45_sensibilidad.{png,pdf}` | figuras |
| `localizacion/datos/fusion_espejo_a45/` (en .gitignore) | manchas de los dos tests y crudo por detección de cada red (z de cada brazo, corrección del par) |
