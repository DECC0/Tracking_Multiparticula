# Seguimiento de una sola partícula (modo single): simulación y Yeast6_1 (2026-11-22)

**Pregunta:** en secuencias con **una** partícula real (y su reflejo) entre muchas detecciones espurias, ¿se puede elegir en cada cuadro la detección que es el emisor (o ninguna) con criterios físicos y temporales, sin GT, mejor que con el tracking multipartícula o con reglas ingenuas? ¿La mejora es de **asociación** o de **localización axial**?

**Hipótesis (falsable):** una asociación temporal global con N = 1 (Viterbi sobre las detecciones, con evidencia de brillo y del espejo) aumenta la fracción de cuadros con la posición sobre el emisor y la precisión de identidad frente a (a) la pista más larga del tracker multi y (b) la detección de mayor confianza por cuadro, con las mismas detecciones. Se refutaría si su cobertura o su precisión no superan a esas líneas base en la evaluación (IC 95 % pareado que incluye el 0 o es negativo).

**Sin reentrenar** y sin modificar A45, P2, P3, checkpoints ni resultados anteriores. El tracking multipartícula (`--modo-tracking multi`, por defecto) no cambia (ver «Pruebas»).

## Alcance de la conclusión

- **Demostrado en simulación** (80 secuencias de evaluación, semilla 10, separadas de las de ajuste):
  - con las detecciones tal como salen de A45 / P3 (en dominio, pocas espurias), el modo single **iguala al oráculo de asociación**: cobertura 0.929 frente a 0.930 del oráculo y precisión de identidad 0.999;
  - con espurias inyectadas (~7 por cuadro, como en Yeast6_1), mejora mucho a las líneas base: cobertura 0.58 frente a 0.28 (pista más larga) y 0.24 (máx. conf), y precisión de identidad 0.71 frente a 0.37 y 0.25, con IC 95 % que excluyen el 0;
  - la evidencia del espejo aporta (+0.11 de cobertura y de precisión, IC [0.06, 0.16] y [0.05, 0.18]), sobre todo con el reflejo visible.
- **No demostrado / limitaciones medidas:**
  - **la precisión de identidad con espurias no llega al criterio fijado de antemano** (≥ 0.95): 0.71 en evaluación (0.88–0.90 en el conjunto de ajuste, que era chico y resultó optimista). Falla sobre todo con D = 0.2 µm²/s frente a señuelos persistentes más lentos (precisión 0.56);
  - **P3 no cambia la asociación** (cobertura P3 − A45 = −0.006 [−0.022, 0.002]); solo mejora un poco la z de los cuadros bien asociados (−7.6 nm [−15.3, −4.1] con espurias, −3.4 nm [−6.4, −2.0] sin ellas);
  - el estrato «cerca del espejo» (< 3 px entre real y reflejo) tiene **solo 22 cuadros**: no permite concluir nada.
- **Yeast6_1 (sin GT; descriptivo):** una sola trayectoria coherente en 92 (A45) / 91 (P3) de 100 cuadros, **nunca sobre el reflejo**, siempre a ≤ 3.5 px del real del par clásico. Desde el cuadro 68 sigue a una de las manchas en que se fragmenta el núcleo de la PSF real (~2.9 px del centro de luz clásico; diagnóstico en `resultados_diagnostico_lobulo_yeast6_1.md`). **La z de la red sigue siendo inconsistente** (ver abajo) y no se corrigió.

## Código

| archivo | qué hace |
|---|---|
| `localizacion/tracking_single.py` | el modo single (sin GT): `ParametrosSingle`, `rasgos_espejo`, `rastrear_single`, `rastrear_single_tabla` |
| `localizacion/infer_tracking_p3.py` | `--modo-tracking single` (el de por defecto sigue siendo `multi`, sin cambios): calcula las manchas clásicas para la evidencia del espejo y escribe `cuadros_single_<m>.csv`, `manchas.csv` y el diagnóstico en `tracking.yaml` |
| `localizacion/tests/test_tracking_single.py` | 9 tests (abajo) |
| `figuras/tracking_single_sim.py` | evaluación en simulación (`datos`, `localizar`, `perturbar`, `seleccion`, `analisis`); tablas en `figuras/tracking_single/`, crudos por cuadro en `localizacion/datos/tracking_single/evaluacion/` |
| `figuras/tracking_single_yeast6_1.py` | Yeast6_1 (`manchas`, `single`, `analisis`), sobre las detecciones de `tracking_p3_yeast6_1.py` |
| `figuras/tracking_interactivo.py` | `single_3d`: la trayectoria única 3D (cortada en los huecos) con una referencia opcional |

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
$PY figuras/tracking_single_sim.py datos                          # ~45 s
LD_PRELOAD=$LD $PY figuras/tracking_single_sim.py localizar        # ~40 min GPU (A45, P3 fijo y manchas clasicas)
$PY figuras/tracking_single_sim.py perturbar seleccion analisis    # ~5 min
$PY figuras/tracking_single_yeast6_1.py manchas single analisis    # ~20 s, sin GPU
# uso directo sobre una secuencia propia:
LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py video.tif --modelos p3 a45 --D-um2-s 0.08 \
    --modo-tracking single [--roi X Y R] --salida salida/
```

## Método (`localizacion/tracking_single.py`)

**Qué información hay por cuadro** (de `infer_tracking_p3.localizar` / `infer_p3.inferir`, sin cambios): las detecciones de A45 o de P3 fijo (x, y, z, conf) y la geometría del espejo (β, φ, línea). Los candidatos de reflejo de P2 y del detector clásico se usan **dentro** de `infer_p3.inferir` y no salen de él. Para no modificar la inferencia, el modo single recalcula las manchas clásicas (`infer_p3.manchas_clasicas`, el mismo detector y los mismos parámetros); son las mismas para A45 y para P3.

**Modelo:** hay un emisor siempre presente; cada detección es el emisor o es espuria.

- **Estado del cuadro t:** una detección del cuadro o ninguna. La trayectoria puede saltar cuadros (hasta `max_gap` = 30).
- **Movimiento:** browniano entre detecciones aceptadas separadas g cuadros, con varianza 2σ² + g·paso² por eje (el mismo modelo de error que el tracker multi) y una compuerta lateral χ²_xy < 4.29².
- **z robusta:** en z se usa la mezcla (1 − ε_z)·N + ε_z/Z, con ε_z estimada como la fracción de saltos de z incompatibles.
- **Espurias:** uniformes en el volumen, con n_c por cuadro estimado en la secuencia.
- **Evidencia por detección** (log razón de verosimilitud emisor/espuria, acotada a ±4):
  - **Brillo:** densidades de log conf del emisor y de las espurias, estimadas en la secuencia.
  - **Espejo:**
    - *a*: hay una mancha en su línea epipolar, del lado del espejo (|Δt| < 3·150 nm, 200 nm < Δs < 9 µm). Su razón se estima en la secuencia, pero solo puede favorecer al emisor.
    - *b*: parece el reflejo de una mancha al menos tan brillante del lado opuesto. Se penaliza con log(0.05) fijo, porque el emisor no es el reflejo de otro más brillante.
  - Solo usa diferencias de s y t, así que depende de φ pero **no de la línea del espejo, de β ni de la z de la red**: supuestos no validados en Yeast6_1.
- **Puntaje de un camino:** la log-verosimilitud frente a «todo es espurio».
  - **Viterbi** (programación dinámica exacta sobre el grafo de detecciones) da el mejor camino.
  - **Forward–backward** da la probabilidad posterior de cada detección.
  - Si la posterior de la elegida (sumando sus duplicados a ≤ 250 nm, ~ el FWHM de la PSF) es menor que el umbral, el cuadro queda como **hueco ambiguo**.
- **Estimación (EM duro, solo con la secuencia):**
  - el pase 1 usa solo la cinemática lateral;
  - el pase 2 estima P_D, n_c, ε_z, brillo y espejo sobre un camino inicial y vuelve a resolver. Se corre desde 4 caminos iniciales disjuntos (reinicios) y se queda con el de mayor puntaje.
- **Inicialización:** automática, o con una ROI en el cuadro 0, que es un prior gaussiano lateral propagado con la difusión: indica qué partícula seguir, no una trayectoria.
- **Diagnósticos:**
  - el margen frente al mejor camino que evita al elegido (un margen chico = inicialización ambigua);
  - el margen entre reinicios.

**Qué no se usa:** el GT (solo evalúa), posiciones futuras conocidas, el par clásico de Yeast6_1, ni la z para elegir la evidencia del espejo.

**Cambio hecho durante el ajuste, documentado:**
- **Primera versión:** EM sin reinicios, 2 pases.
- **Qué falló en el conjunto de selección (semilla 9):** la pista elegida era a veces un **señuelo** persistente, y lo estimado sobre él lo reforzaba (la evidencia del espejo quedaba en 0 por su restricción de signo).
- **Cambio:** se agregaron los reinicios (primero 2, luego 4) **antes** de mirar la evaluación.
- **Efecto en el conjunto de selección:** la cobertura con espurias pasó de 0.67 a 0.74 (A45, umbral 0.9).

## Simulación

**Datos:** `figuras/tracking_single_sim.py datos`, con la config de A45 (`celula_b45fijo`, variante cerca).
- **Secuencias:** un emisor por secuencia, 100 cuadros a 10 Hz, browniano 3D en la célula, espejo a 45°.
- **Condiciones** (la misma muestra base en las cuatro):
  - D = 0.02 y 0.2 µm²/s;
  - reflejo **visible** (ratio_reflejo 0.45–1.0, el de entrenamiento) o **débil** (0.1–0.2). ratio tiene su propio flujo aleatorio: la escena es la misma y solo cambia la luz del reflejo.
- **Conjuntos:** selección, semilla 9 (32 secuencias); evaluación, semilla 10 (80 secuencias).

**Prueba de estrés de la asociación** (`perturbar`): las mismas filas para A45 y P3, con su propia semilla. El GT solo construye la perturbación y no entra en el tracker.
- **Cuadros vacíos:** 5 % de los cuadros sin ninguna detección.
- **Real perdido:** 10 % de los cuadros sin las detecciones a ≤ 2 px del real. Quedan las espurias, así que lo correcto es un hueco.
- **Halo:** Poisson(3) espurias por cuadro a 3–10 px del real.
- **Uniformes:** Poisson(2) espurias por cuadro.
- **Señuelos:** 2 pistas persistentes, lentas (D = 0.02) y sin reflejo, presentes el 80 % de los cuadros.
- **conf de cada espuria:** la de un TP de la secuencia × U(0.6, 1.1).
- **Resultado:** 7.1 detecciones por cuadro, como en Yeast6_1. Es un modelo sintético de las espurias de Yeast6_1, **no física de imagen**.

**Selección** (`seleccion`, semilla 9), con el criterio fijado de antemano: el umbral de posterior en {0, 0.3, 0.5, 0.7, 0.9} de mayor cobertura con precisión de identidad ≥ 0.95 (media de A45 y P3, natural y perturbado).
- **Ningún umbral lo cumple:** la mejor media es 0.944, con 0.9.
- **Se usa la regla de respaldo fijada:** la mayor precisión, umbral_posterior = 0.9 (`figuras/tracking_single/tracking_single_parametros.yaml`).
- **Resto de los parámetros:** σ_loc de `tracking_p3_parametros.yaml`; el paso, del D de cada secuencia (como en `tracking_p3.py`), igual para todos los métodos.

**Métricas** (por cuadro evaluable del emisor, `en_fov` y `en_rango_z`):
- **correcto:** la salida está a ≤ 150 nm lateral del real.
- **cobertura** = correctos / cuadros.
- **precisión de identidad** = correctos / salidas.
- **errores** = salidas espurias o sobre el reflejo, por 100 cuadros.
- **huecos justificados** = cuadros sin una detección del real en la entrada donde el método no da salida.
- **RMSE** de los correctos.
- **IC 95 %:** bootstrap pareado de secuencias (2000).

### Resultados (evaluación, `figuras/tracking_single/`)

![](../figuras/tracking_single/fig_tracking_single_metodos.png)

| A45 | cobertura | precisión id. | errores /100 | sobre reflejo /100 | huecos just. | cambios id. /100 | RMSE lat / z (nm) |
|---|---|---|---|---|---|---|---|
| **natural** | | | | | | | |
| multi: pista más larga | 0.866 | 0.997 | 0.28 | 0 | 0.98 | 0.28 | 19.6 / 89 |
| máx. conf por cuadro | 0.927 | 0.991 | 0.87 | 0.01 | 0.91 | 1.43 | 22.1 / 236 |
| single | 0.929 | 0.999 | 0.11 | 0 | 0.98 | 0.20 | 22.0 / 219 |
| oráculo (usa GT) | 0.930 | 1 | 0 | 0 | 1 | 0 | 22.0 / 229 |
| **perturbado** | | | | | | | |
| multi: pista más larga | 0.281 | 0.365 | 49.0 | 0.08 | 0.52 | 1.10 | 19.1 / 86 |
| máx. conf por cuadro | 0.238 | 0.250 | 71.5 | 0.08 | 0.23 | 32.7 | 22.3 / 164 |
| single sin espejo | 0.471 | 0.592 | 32.4 | 0.08 | 0.56 | 1.28 | 17.7 / 120 |
| **single** | **0.577** | **0.706** | **24.0** | 0.01 | 0.60 | 1.82 | 17.7 / 129 |
| single + ROI | 0.587 | 0.731 | 21.6 | 0.01 | 0.61 | 2.06 | 17.9 / 130 |
| oráculo (usa GT) | 0.796 | 1 | 0 | 0 | 1 | 0 | 22.5 / 241 |

**P3 fijo:**
- natural: single con cobertura 0.929, precisión 0.999 y RMSE z 216 nm;
- perturbado: cobertura 0.571, precisión 0.701 y RMSE z 122 nm.

Las demás filas, en `tracking_single_metricas.csv`.

**Tracker multi con todas sus pistas** (`tracking_single_multi.csv`):
- natural: 1.26 pistas por secuencia de una partícula, y el 98.5 % de las detecciones enlazadas son el emisor;
- perturbado: **16.8 pistas por secuencia** (hasta 26), 6.2 identidades por partícula, y solo el 18.5 % de las detecciones enlazadas son el emisor. Es el patrón de Yeast6_1.

**Comparaciones pareadas** (perturbado, A45; `tracking_single_comparaciones.csv`):

| single frente a | Δ cobertura | Δ precisión id. | Δ errores /100 |
|---|---|---|---|
| multi: pista más larga | +0.296 [0.213, 0.382] | +0.342 [0.239, 0.443] | −25.0 [−32.5, −16.8] |
| máx. conf por cuadro | +0.339 [0.266, 0.412] | +0.457 [0.375, 0.532] | −47.5 [−53.8, −40.9] |
| single sin espejo | +0.106 [0.055, 0.161] | +0.114 [0.053, 0.181] | −8.4 [−13.3, −3.8] |
| single + ROI (ROI − single) | +0.011 [−0.002, 0.027] | +0.025 [0.002, 0.056] | −2.4 [−5.3, −0.2] |
| oráculo (oráculo − single) | +0.219 [0.157, 0.285] | +0.294 [0.208, 0.385] | −24.0 [−31.4, −17.1] |

**Por estrato** (perturbado, A45 + single; `tracking_single_estratos.csv`, `fig_tracking_single_estratos.png`):

| estrato | cuadros | cobertura | precisión id. | errores /100 | huecos just. |
|---|---|---|---|---|---|
| D = 0.02 | 3932 | 0.710 | 0.844 | 13.1 | 0.69 |
| D = 0.2 | 3988 | 0.446 | 0.562 | 34.7 | 0.51 |
| reflejo visible | 3960 | 0.670 | 0.804 | 16.3 | 0.60 |
| reflejo débil | 3960 | 0.483 | 0.604 | 31.7 | 0.59 |
| real perdido (lo correcto es un hueco) | 783 | — | — | 36.0 | 0.64 |
| cerca del espejo (< 3 px) | **22** | 0.727 | 0.762 | 22.7 | — |

- **Sin espejo**, el reflejo visible no ayuda: cobertura 0.505 y precisión 0.615. **Con espejo**, 0.670 y 0.804. Con el reflejo débil la evidencia del espejo casi no aporta (0.437 → 0.483), como se espera, porque su razón se estima en cada secuencia.
- **Ningún método sigue al reflejo** (≤ 0.08 salidas sobre el reflejo por 100 cuadros); con espejo, 0.01.

**Asociación frente a localización axial:**
- **Asociación:**
  - el modo single cambia **qué detección se elige**: la cobertura y la identidad mejoran con las mismas detecciones;
  - P3 no cambia la asociación: cobertura P3 − A45 = −0.006 [−0.022, 0.002] y precisión −0.006 [−0.024, 0.005].
- **Localización axial:**
  - con la asociación fija (la selección de A45 + single con la z de P3 en las mismas detecciones), la RMSE de z baja 5.7 nm [−10.6, −3.2] con espurias y 2.3 nm [−5.3, −0.7] sin ellas;
  - con el oráculo de identidad, −3.2 nm.
  
  Es la misma mejora axial pequeña de P3 que en `resultados_tracking_p3.md`, y no depende del modo de tracking.
- **La RMSE de z de los correctos es alta** (~220 nm sin espurias). La razón: «correcto» se define en el plano, así que incluye los errores grandes de z de la red (2.4 % de los cuadros con |e_z| > 300 nm). La pista más larga del multi tiene menos (89 nm) porque su compuerta en z descarta esos cuadros: es un sesgo de selección, no mejor localización.

**Por qué falla con espurias** (diagnóstico en selección y en `fig_tracking_single_ejemplo.png`):
- Casi todos los errores son **señuelos** persistentes: lentos, sin reflejo y con conf comparable a la del emisor.
- El modelo trata las espurias como independientes de cuadro a cuadro. Con D = 0.2 el emisor da pasos de ~200 nm y un señuelo de ~60 nm, así que la verosimilitud browniana prefiere el señuelo.
- Solo el brillo y el reflejo visible lo compensan, y no siempre.
- Es una limitación del modelo, no de parámetros: para resolverla haría falta un modelo de espurias persistentes o un D conocido con precisión.
- La ROI casi no ayuda (+0.01 de cobertura), porque el prior se diluye con la difusión en pocos cuadros.

## Yeast6_1 (sin GT; descriptivo)

**Datos y parámetros:**
- **Datos:** las mismas detecciones de A45 y P3 fijo de `resultados_tracking_p3_yeast6_1.md` (100 cuadros, ventana de 96 px del canal derecho), sin volver a correr las redes.
- **Manchas clásicas:** sobre la misma ventana.
- **Parámetros:** los de simulación (umbral 0.9, σ de `tracking_p3`) con D = 0.08 µm²/s (el de `tracking_p3_yeast6_1`).
- **Referencia:** el **par clásico**, otra estimación y **no GT**; solo se usa para describir.

![](../figuras/tracking_single_yeast6_1/fig_tracking_single_yeast6_1.png)

| | A45 + single | P3 fijo + single |
|---|---|---|
| cuadros con posición aceptada / ambiguos / sin asignar | 92 / 7 / 1 | 91 / 8 / 1 |
| aceptadas a ≤ 3 px del real clásico / del reflejo clásico / en otro lugar | 76 / **0** / 16 | 78 / **0** / 13 |
| distancia al real clásico: mediana / p90 / máxima | 1.25 / 3.19 / 3.5 px | 1.23 / 3.09 / 3.5 px |
| ídem, cuadros 0–67 / 68–99 (mediana) | 0.99 / 2.88 px | 0.99 / 2.88 px |
| descartadas: sobre el real (duplicados, lóbulos) / sobre el reflejo / otras | 46 / 28 / 686 | 47 / 30 / 685 |
| margen frente al mejor camino alternativo | 298 nats | 300 nats |
| margen entre reinicios del EM | 10 nats | 18 nats |
| D lateral por MSD | 0.079 µm²/s | 0.078 µm²/s |
| z media ± sd; rms de Δz entre cuadros | −1.53 ± 0.82 µm; 906 nm | −1.55 ± 0.74 µm; 879 nm |
| z − z triangulada clásica (sobre el real) | −678 ± 833 nm, r = −0.10 | −609 ± 843 nm, r = −0.05 |

**Frente al multi** (`resultados_tracking_p3_yeast6_1.md`, mismas detecciones):
- el multi da **35–36 pistas**, y su pista más larga tiene 51–69 puntos, del 61 al 65 % sobre el real clásico;
- el single da **una trayectoria** con 91–92 cuadros, todos a ≤ 3.5 px del real clásico.

**Sensibilidad** (`tracking_single_yeast6_1_descriptivo.csv`, mismas detecciones; ninguna variante se eligió por su parecido con el par clásico):
- **ROI** en el cuadro 0, tomada de la mancha más brillante del cuadro 0 y no del par clásico: idéntica a la inicialización automática.
- **σ_xy = 100 nm y D = 0.2:** casi iguales (92–93 aceptados).
- **Sin espejo:** 20–21 cuadros quedan ambiguos, frente a 7–8 con espejo; el espejo reduce la ambigüedad.
- **D = 0.02:** 16 cuadros quedan sin asignar (paso demasiado chico) y la distancia máxima sube a 8.2 px.

**Lo que muestra:**
- **Sigue una única trayectoria coherente de la partícula real:**
  - 92 de 100 cuadros, sin pasar nunca por el reflejo;
  - el margen frente a la mejor alternativa es grande (~300 nats);
  - las posteriores de las aceptadas son ≥ 0.91;
  - descarta 760 detecciones: las del halo, los anillos y la célula (686), las del reflejo (28–30) y duplicados de la propia partícula (46–47).
- **Los huecos están en las transiciones** (cuadros 19, 24, 42, 90/91–95), donde hay dos candidatos plausibles: el método prefiere no elegir.
- **Desde el cuadro 68 sigue una mancha del núcleo de la PSF real, no su centro de luz:**
  - A45 casi no detecta en el centro clásico (solo 4 de 32 cuadros);
  - el núcleo se fragmenta en 2–3 manchas compactas y A45 detecta una por mancha;
  - el modo single sigue con continuidad la de abajo a la izquierda (desplazamiento ~(−2.5, +1.5) px respecto del centroide clásico de r = 10 px);
  - es la misma partícula: es un **efecto de localización de la red fuera de su dominio**, no de asociación;
  - el modo single no lo corrige, ni debe hacerlo.
  - **Corrección:** una versión anterior de este informe hablaba de «uno de los dos lóbulos». El diagnóstico posterior (`resultados_diagnostico_lobulo_yeast6_1.md`) muestra que la elegida no es ninguno de los dos lóbulos principales del ajuste de 2 gaussianas, sino una tercera mancha.
- **A45 frente a P3:**
  - eligen la misma detección lateral en 78 de 91 cuadros, y otra en 13;
  - P3 deja z idéntica en 61 de esos 78 y la cambia más de 100 nm en 3 (rms 23 nm).

**La z de la red (A45 y P3) sigue siendo inconsistente en Yeast6_1, y no se corrigió:**
- queda casi plana cerca de −1.7 µm, con saltos aislados a ~+2 µm (3–6 cuadros con z > 0);
- el rms de Δz entre cuadros es ~0.9 µm, más de lo que permite un D_z razonable;
- la diferencia con la z triangulada clásica es de −0.6 a −0.7 µm con correlación ≈ 0 (r de −0.05 a −0.10);
- el modo single la acomoda con ε_z ≈ 0.21–0.26 (un 21–26 % de saltos de z «incompatibles»), es decir, asocia casi solo por la posición lateral.

Como en `resultados_tracking_p3_yeast6_1.md`, no se puede decidir con estos datos si la causa es la PSF fuera de dominio, `anillos_hacia_objetivo` o la línea del espejo supuesta. La comparación con la triangulación clásica tampoco es independiente para P3.

## Limitaciones

- **Señuelos persistentes:** el modelo de espurias independientes por cuadro favorece a los objetos lentos y persistentes frente a un emisor rápido. En simulación es la causa principal de los errores con espurias.
- **Conjunto de selección chico:** 8 muestras base por condición. Su precisión (0.88–0.90) sobreestimó la de evaluación (0.71).
- **El D se da a priori:** el verdadero en simulación, el del par clásico (0.08) en Yeast6_1. Con D = 0.02 en Yeast6_1, 16 cuadros quedan sin asignar.
- **Las espurias inyectadas son un modelo:** halo, uniformes y señuelos sin manchas en la imagen ni reflejo, no la física de la imagen de Yeast6_1.
- **Cerca del espejo** (real y reflejo solapados) no se pudo evaluar: solo 22 cuadros.
- **En Yeast6_1 la geometría es aproximada** (β y la línea supuestos; φ del par clásico) y no está validada. La evidencia del espejo solo usa φ.
- **En Yeast6_1, el rasgo «parece reflejo» se activa en el 57 % de los cuadros elegidos de A45** (16 % en P3), probablemente por otra mancha del núcleo fragmentado de la PSF real, del lado opuesto al espejo. No se ajustó nada para evitarlo.

## Pruebas

- **`localizacion/tests/test_tracking_single.py`** (9 tests):
  - Viterbi, logZ y las posteriores son iguales a la enumeración de todos los caminos;
  - una partícula entre espurias (precisión 1, ≥ 95 % de las detecciones del emisor);
  - un hueco ambiguo entre dos espurias simétricas;
  - un cuadro sin la detección real y otro sin detecciones;
  - los rasgos del espejo con la geometría de `geometria_espejo.py` (tres β/φ);
  - no sigue al reflejo con la evidencia del espejo;
  - la ROI elige entre dos partículas igual de buenas;
  - no depende del orden de las filas;
  - la CLI single (≤ 1 posición por cuadro, un `track_id`) y la multi igual a `rastrear_tabla`.
- **Suites completas:**
  - `localizacion/tests/correr_tests.py`: **115/115 OK** (los 106 anteriores + 9);
  - `tracking/tests/test_tracking.py`: 17/17 OK.
- **Regresión del modo multi:** al volver a enlazar las detecciones de Yeast6_1 con el `infer_tracking_p3.py` modificado:
  - `sens_D02`, que ya venía de `--detecciones-de`, sale **idéntico byte a byte** (detecciones, pistas y resumen);
  - en `salida` (la corrida original con las redes), los `track_id` son idénticos y las coordenadas difieren ≤ 5·10⁻¹³ (redondeo float32 → CSV);
  - en modo multi, `tracking.yaml` no cambia de claves.
