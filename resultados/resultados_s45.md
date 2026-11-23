# S45 (Single Particle 3D): piloto de fine-tuning para una sola partícula (2026-11-22)

**Estado (2026-11-22):** piloto **entrenado en Hypatia y evaluado en validación**.
- **Decisión pre-registrada: S45 no se acepta.** Mejora la detección, pero no cumple la condición 3 sobre los errores axiales groseros (el IC de |dz| > 300 nm supera el límite fijado). Detalle en [Resultado del piloto](#resultado-del-piloto-validación-semilla-13).
- El checkpoint se **conserva como modelo experimental**; A45, P2 y P3 no cambian.
- El **test (semilla 14) no se ha corrido** con S45, y tampoco las partes `tracking` y `yeast`.
- Las secciones «Pregunta», «Criterio», «Diseño» y «Comparaciones A, B y C» se dejan tal como se fijaron antes de entrenar.

**Pregunta:** en escenas de **un** emisor real y su reflejo, ¿mejora una CNN especializada (fine-tuning de A45) la localización 3D, reduce los falsos positivos y corrige los errores axiales gruesos frente a A45, frente a A45 con la restricción simple «como mucho una detección» y frente a A45 + P3 fijo?

**Hipótesis (falsable):** S45 aumenta la fracción de imágenes correctas por encima de la restricción de inferencia B, sin perder recall ni empeorar la z. Si no lo hace, el entrenamiento especializado no aporta frente a una regla de inferencia y el piloto se descarta.

## Criterio de decisión (fijado antes de entrenar)

Se evalúa en **validación**: `localizacion/datos/val_s45_single_b45_cerca`, idéntica muestra a muestra a la validación del entrenamiento (`seed_val` = 13). Se usa el `mejor.pt` elegido **solo** por la pérdida de validación.

**S45 aporta si se cumplen las tres condiciones:**
1. **Imágenes correctas:** S45 con como mucho una detección (D1) − B ≥ +0.01, con IC 95 % pareado por imagen > 0.
2. **Recall:** el de D1 no baja más de 0.01 frente a B.
3. **z:** el RMSE z de D no empeora más de 5 nm frente a A, y la fracción |dz| > 300 nm de D no empeora (límite superior del IC ≤ +0.005).

**Si no se cumplen,** el experimento se detiene y se documenta. El test (semilla 14) solo se usa para confirmar un piloto aceptado, una vez y sin ajustar nada más.

## Resultado del piloto (validación, semilla 13)

**Entrenamiento** (`localizacion/corridas/hypatia_s45_single_b45_cerca_s0_20261122-162547/`):
- Hypatia, 20 épocas de ~325 s (1.8 h).
- Llegó al tope de épocas sin parada temprana. El lr bajó a 1·10⁻⁴ en la época 14.
- `mejor.pt` es la **época 19, la última** (pérdida de validación 0.1620, frente a 0.1675 de la época 0). La pérdida aún bajaba despacio, mientras las métricas de detección de validación del log fluctuaban sin tendencia (recall 0.926–0.942, precisión 0.947–0.977, RMSE z 58–63 nm).
- No se entrenó más: el criterio se evalúa sobre este `mejor.pt`, como estaba fijado.

**Métricas** (`figuras/s45/s45_val_s45_*.csv`; 1000 imágenes, 166 sin emisor; postproc de A45 para todos; cilindro de 150 / 300 nm):

| | recall | precisión | **imágenes correctas** | FP / imagen | RMSE lateral | RMSE z | \|dz\| > 300 nm |
|---|---|---|---|---|---|---|---|
| A: A45 | 0.938 | 0.934 | 0.910 | 0.055 | 19.0 nm | 59.5 nm | 1.64 % |
| B: A45 con ≤ 1 detección | 0.930 | 0.970 | 0.938 | 0.024 | 18.6 nm | 58.6 nm | 1.90 % |
| C: A45 + P3 fijo | 0.939 | 0.934 | 0.910 | 0.055 | 18.9 nm | **46.7 nm** | 1.51 % |
| D: S45 | 0.940 | 0.962 | 0.936 | 0.031 | 18.9 nm | 61.1 nm | 1.64 % |
| D1: S45 con ≤ 1 detección | 0.938 | 0.980 | **0.948** | **0.016** | 18.9 nm | 61.1 nm | 1.51 % |
| E: S45 + P3 fijo | 0.942 | 0.962 | 0.938 | 0.031 | 19.0 nm | 48.3 nm | 1.63 % |
| *E1: S45 + P3 fijo con ≤ 1 detección (exploratorio)* | *0.940* | *0.980* | *0.950* | *0.016* | *18.9 nm* | *48.2 nm* | *1.51 %* |

**Criterio** (diferencias pareadas con IC 95 % por bootstrap de imágenes, 2000 réplicas; figura `figuras/p3_notebook/14_s45_criterio_validacion.png`):

| condición | regla | resultado | ¿cumple? |
|---|---|---|---|
| 1. imágenes correctas, D1 − B | ≥ +0.01 y IC > 0 | +0.010 [+0.003, +0.019] | sí, **justo en el límite** (10 imágenes de 1000) |
| 2. recall, D1 − B | ≥ −0.01 | +0.007 [−0.001, +0.017] | sí |
| 3a. RMSE z, D − A | ≤ +5 nm | +1.6 nm [−1.9, +5.1] | sí (por la estimación puntual; el IC roza el umbral) |
| 3b. fracción \|dz\| > 300 nm, D − A | límite superior del IC ≤ +0.005 | −0.00002 [−0.0063, **+0.0062**] | **no** |

![](../figuras/p3_notebook/14_s45_criterio_validacion.png)

**Decisión: S45 no se acepta.** El criterio exigía las tres condiciones, y la 3b no se cumple.

**Qué significa:**
- **S45 sí mejora la detección.**
  - Frente a A45: imágenes correctas +0.026 [+0.014, +0.039], precisión +0.028 [+0.014, +0.041] y FP por imagen −0.024 [−0.036, −0.012], sin perder recall (+0.002 [−0.006, +0.011]).
  - En las 166 imágenes sin emisor da **cero FP** (A45: 5).
  - Con la regla ≤ 1 detección también supera a B (condición 1), pero por poco. La ganancia de D1 sobre B viene de las imágenes vacías (+4), del reflejo débil (+5) y del reflejo sin luz (+1). Con **reflejo visible no hay ninguna** (0.924 en ambos).
- **La condición que falla no muestra un daño:** muestra que la validación no puede descartarlo.
  - La fracción |dz| > 300 nm es la misma en S45 y en A45: 13 de 795 emisores con una detección a ≤ 150 nm lateral.
  - Con tan pocos eventos, el IC pareado (±0.6 puntos) es más ancho que el margen fijado (+0.5 puntos).
  - El criterio pedía descartar un empeoramiento, y estos datos no alcanzan para hacerlo.
- **S45 no mejora la z:** RMSE z 61.1 frente a 59.5 nm. La corrección axial sigue viniendo de P3 (C y E).
- Según el criterio fijado, el **test de la semilla 14 no se usa**: solo confirma un piloto aceptado.

**Exploratorio: E1 = S45 + P3 fijo con como mucho una detección** (`figuras/s45_evaluacion.py e1 --conjunto val` → `figuras/s45/s45_val_e1_*.csv`).
- **Cómo se obtuvo:**
  - de las detecciones ya guardadas de E, con la misma regla `maximo_una` que B y D1;
  - sin correr ninguna red y **sin cambiar ningún parámetro de P3** (`pi_fijo` = 1, σ_s, σ_t y `r_dup` de la semilla 0, calibrados con la unión de A45).
- **Resultados:**
  - **E1 − D1** (lo que P3 añade a S45 con ≤ 1 detección): RMSE z −12.9 nm [−16.4, −9.8], imágenes correctas +0.002 [0.000, +0.005], recall +0.002 [0.000, +0.006], |dz| > 300 nm sin cambio. Es la misma corrección que P3 hace sobre A45 (C − A: −12.8 nm).
  - **E1 − B:** imágenes correctas +0.012 [+0.004, +0.021], recall +0.010 [+0.001, +0.019], RMSE z −10.4 nm [−15.1, −5.7] y |dz| > 300 nm −0.004 [−0.010, +0.001].
  - **E1 − C** (frente al modelo final actual): imágenes correctas +0.040 [+0.027, +0.053] y FP por imagen −0.039, con la misma RMSE z (+1.5 nm [−2.3, +5.6]) y el mismo |dz| > 300 nm (IC [−0.006, +0.006]).
- **Por qué no es una conclusión:**
  - se calculó **después** de ver la validación, que además es el conjunto de la decisión;
  - P3 no se recalibró para S45;
  - una sola semilla.
- Indica que P3 es **compatible** con S45 (S45 conserva la rejilla, y `compatible()` lo comprobó), pero no cambia la decisión sobre S45.

**Qué se conserva y qué no se tocó:**
- **Checkpoint experimental:** `localizacion/corridas/hypatia_s45_single_b45_cerca_s0_20261122-162547/mejor.pt` (sha256 `ce0fa962…402b6bd2`, época 19). No se copia ni se referencia en ningún otro sitio: `infer_p3.CHECKPOINTS` sigue apuntando a A45 y P2, y el modelo final no cambia.
- **A45 s0 intacto:** su `mejor.pt` tiene el mismo sha256 que en `hypatia/s45_inicializacion.sha256` (`9a78af5e…a6fe94c`), y la copia `inicializacion.pt` de la corrida coincide con él.
- **P3 fijo** no tiene checkpoint, y sus parámetros no se cambiaron.
- **No se ha corrido:** el test de la semilla 14 con S45 (`s45 … --conjunto test`), `tracking` ni `yeast`. Las partes `s45`, `tracking` y `yeast` de `s45_evaluacion.py` quedan como estaban.

**Opciones** (las decide el estudiante; ninguna se ha implementado):
- **Cerrar S45 aquí.** Para una partícula, el sistema de referencia sigue siendo A45 (o B) + P3 fijo.
- **Un experimento nuevo, con su propio criterio fijado de antemano.** La condición 3b necesita más eventos de |dz| > 300 nm para resolverse, y con ~1.6 % de eventos, un IC de ±0.25 puntos necesitaría del orden de 5000 imágenes con emisor (escalando el IC actual, ±0.62 puntos con 795 emisores, como 1/√n). Habría que usar un conjunto **nuevo** (no ampliar esta validación después de ver el resultado) y declarar antes si el test de la semilla 14 se mantiene como confirmación.

## Diseño

| | |
|---|---|
| **arquitectura** | La de A45 sin cambios: ResNet dilatada de 394 k parámetros, sin cabezas nuevas. La salida es el mismo volumen (55 planos × 384 × 384) y el mismo postproc (umbral 0.4). **Rechazar** es no superar el umbral: el modelo ya puede dar cero detecciones, y las escenas vacías se lo enseñan |
| **inicialización** | Una copia del checkpoint de A45 s0 (`hypatia_celula45fijo_b45_cerca_s0_20261118-075106/mejor.pt`, sha256 `9a78af5e…a6fe94c`, época 98). `train.py` la copia a la carpeta de la corrida (`inicializacion.pt` + `inicializacion.yaml`) y carga solo los pesos, nunca el optimizador. El original no se toca: verificado por sha256 antes y después |
| **datos** (`localizacion/configs/s45_single.yaml`) | La config exacta de la corrida A45 s0, es decir la misma PSF (esférica 1.5π, `anillos_hacia_objetivo` true, recortes), óptica, cámara, geometría (β = 45° fijo), célula, normalización y canal de distancia. **Solo cambian:** `n_emisores_rango` [1, 1]; `prob_sin_emisor` 0.15 (escenas vacías); `ratio_reflejo_rango` [0, 1] (reflejo visible, débil o sin luz; A45 usaba [0.45, 1]); `seed_train` 12 y `seed_val` 13. El GT solo marca el emisor real. `test_s45.test_config_s45_solo_cambia_lo_declarado` lo comprueba |
| **semillas** | train 12, val 13 y test 14 (`localizacion/datos/test_s45_single_b45_cerca`, 2000 imágenes). Las anteriores eran train 1, val 2, tests 3–6 y tracking / single 7–11: no hay solapamiento con nada usado para elegir modelos o parámetros |
| **entrenamiento** | Una semilla (0); 20 épocas como máximo con parada temprana a las 4 sin mejorar; 20 000 muestras nuevas por época y val fija de 1000; lr 2·10⁻⁴ (A45 terminó en 1.25·10⁻⁴), `paciencia_lr` 2, AMP fp16, batch 8; `metricas_val` (recall / precisión / RMSE en `log.csv`) |
| **código nuevo** (desactivado por defecto; con él apagado todo es bit a bit igual) | `entrenamiento.inicializar_desde` (`train.py`: copia, sha256, carga estricta; exige el mismo modelo, rejilla y entrada, con los valores por defecto de campos posteriores aplicados) y `datos.prob_sin_emisor` (`data/simulacion.py`: su propio flujo, `spawn_key` (idx, 1005), un uniforme solo si > 0) |

## Comparaciones A, B y C (sin entrenar)

`figuras/s45/s45_{val,test}_base_*.csv`. Postproc de A45 para todos; emparejamiento húngaro con un cilindro de 150 / 300 nm.

| | recall | precisión | detecciones / imagen | **imágenes correctas** | FP / imagen | duplicados / 100 | z grosera / 100 | RMSE lateral | RMSE z | \|dz\| > 300 nm |
|---|---|---|---|---|---|---|---|---|---|---|
| **validación** (1000 imágenes, 16 % vacías) | | | | | | | | | | |
| A: A45 | 0.938 | 0.934 | 0.837 | 0.910 | 0.055 | 1.9 | 1.8 | 19.0 nm | 59.5 nm | 1.6 % |
| B: A45 con ≤ 1 detección | 0.931 | 0.970 | 0.800 | **0.938** | 0.024 | 1.5 | 1.5 | 18.6 nm | 58.6 nm | 1.9 % |
| C: A45 + P3 fijo | 0.939 | 0.934 | 0.838 | 0.910 | 0.055 | 1.9 | 1.8 | 18.9 nm | **46.7 nm** | 1.5 % |
| **test** (2000 imágenes, 15 % vacías) | | | | | | | | | | |
| A: A45 | 0.923 | 0.940 | 0.823 | 0.905 | 0.050 | 1.7 | 1.6 | 19.8 nm | 63.3 nm | 1.7 % |
| B: A45 con ≤ 1 detección | 0.921 | 0.968 | 0.798 | **0.927** | 0.026 | 1.4 | 1.3 | 19.8 nm | 63.3 nm | 1.7 % |
| C: A45 + P3 fijo | 0.926 | 0.941 | 0.825 | 0.906 | 0.049 | 1.7 | 1.5 | 19.8 nm | **51.9 nm** | 1.6 % |

**Diferencias pareadas en el test** (IC 95 %, bootstrap de imágenes):
- **B − A:** imágenes correctas **+0.022** [0.016, 0.029] y FP/imagen −0.024 [−0.032, −0.018], con un recall de −0.001 [−0.003, 0.000].
- **C − A:** RMSE z **−11.4 nm** [−13.9, −9.5], recall +0.003 [0.001, 0.006] y fracción |dz| > 300 nm −0.001 [−0.003, 0.000].

**Por estrato (test, A / B / C):**
- **imágenes sin emisor:** el 4.3 % tiene algún FP en los tres métodos; B no lo cambia, porque conserva la mejor detección;
- **reflejo sin luz:** imágenes correctas 0.867 / 0.918 / 0.867;
- **reflejo débil:** 0.887 / 0.920 / 0.887;
- **reflejo visible:** 0.904 / 0.923 / 0.906.
- **P3 baja la z solo con reflejo** (visible 64.9 → 46.8 nm; débil 61.8 → 57.1), y sin luz no cambia (58.2 → 58.3): es lo esperado de una corrección por el reflejo.

**Margen que le queda a S45:**
- el ~8 % de emisores sin detectar;
- el 4.3 % de imágenes vacías con un FP;
- el ~2.5 % de FP que deja B (en parte z groseras: el emisor detectado con |dz| > 300 nm cuenta como FN + FP).

Una regla de inferencia (B) ya da +0.022 de imágenes correctas sin entrenar: es la línea base que S45 tiene que superar.

## Compatibilidad con P3 fijo (revisión del código, antes de suponerla)

`infer_p3.inferir` en modo `fijo`:
1. A45 da el volumen V y sus detecciones;
2. P2 (red congelada, aparte) da candidatos de reflejo, y el detector clásico da manchas;
3. de las dos fuentes se excluyen los candidatos a ≤ 2 px de las detecciones de A45 y se unen;
4. P3 redistribuye cada columna de V en ±3 planos según la evidencia epipolar (geometría β, φ, p0);
5. el postproc de A45 da el resultado final.

**Sustituir A45 por S45 es técnicamente válido solo si S45 conserva la rejilla de salida** (planos z, upsampling, escala), la arquitectura, el postproc, la normalización y el canal de distancia. P3 trabaja sobre los planos z de V, y la unión excluye candidatos con las detecciones de esa red.
- **Cómo se comprueba:** `figuras/s45_evaluacion.py` (`compatible()`) lo comprueba antes de correr «S45 + P3», junto con la PSF del simulador (amplitud, `anillos`, recortes, β, rango z).
- **Qué no cambia:** P2, la geometría y los parámetros de P3 (`pi_fijo` = 1, σ_s, σ_t, `r_dup` de la semilla 0).
- **Salvedad:** esos parámetros se calibraron con la unión de A45 (`p3_precalcular`). Aplicados a S45 son los mismos números, no una recalibración. Si S45 + P3 diera resultados raros, puede ser por eso.

## Verificaciones locales (sin entrenar en serio)

- **Generación de datos:** las escenas sin emisor funcionan (60 muestras: 8 vacías, 2 con el emisor fuera del rango axial; 17 ms por muestra), y la reflectividad sale entre 0.015 y 0.97.
- **Corrida corta en la GPU local** (1 época, 800 muestras, en el scratchpad, no en `corridas/`):
  - la carga estricta de los pesos de A45 funciona;
  - se registran la copia y el sha256;
  - memoria pico de 3.74 GB;
  - el A45 original queda idéntico (sha256 antes y después).
- **Camino completo de la evaluación:** `s45_evaluacion.py s45 / tracking / yeast` corre con ese checkpoint de humo. Sus números no son resultados y no se guardan.
- **Tests:**
  - `localizacion/tests/test_s45.py` (3): `prob_sin_emisor`, que la config solo cambia lo declarado, e `inicializar_desde` (copia, sha256, el original intacto, error con otra rejilla o sin el archivo);
  - la suite completa da **122/122 OK**, incluida la regresión bit a bit de las muestras de `celula.yaml` / `espejo.yaml`.

## Cómo lanzarlo en Hypatia

**Recursos:**
- A45 procesó ~60 muestras/s (330 s por época con 4–12 emisores); las escenas de un emisor se simulan más rápido.
- Estimación: ≤ 6 min por época, unas 2 h como máximo para 20 épocas (menos con la parada temprana).
- Memoria de GPU de ~4 GB (Quadro RTX 6000 de 24 GB); se piden 24 GB de RAM y 8 CPU.

**Archivos que el clúster necesita** y que aún no están en la rama `prueba` (no hay commits):
- `localizacion/train.py`, `localizacion/config.py`, `localizacion/data/simulacion.py`;
- `localizacion/configs/s45_single.yaml`;
- `hypatia/s45.sbatch`, `hypatia/lanzar_s45.sh`, `hypatia/s45_inicializacion.sha256`;
- la corrida A45 s0 debe estar en `localizacion/corridas/hypatia_celula45fijo_b45_cerca_s0_20261118-075106/`. Se entrenó en Hypatia; si no está, se sube con rsync, y el job comprueba su sha256 antes de entrenar.

```bash
# desde el computador local (raiz del repo): subir los archivos nuevos
rsync -avR localizacion/train.py localizacion/config.py localizacion/data/simulacion.py localizacion/configs/s45_single.yaml \
    hypatia/s45.sbatch hypatia/lanzar_s45.sh hypatia/s45_inicializacion.sha256 \
    <usuario>@hypatia.uniandes.edu.co:<ruta>/Tracking_Multiparticula/
# en Hypatia, desde la raiz del repo
bash hypatia/lanzar_s45.sh                                  # piloto: 20 epocas como maximo, 3 h
# al terminar, traer la corrida
rsync -avz <usuario>@hypatia.uniandes.edu.co:<ruta>/Tracking_Multiparticula/localizacion/corridas/hypatia_s45_single_b45_cerca_s0_<fecha-hora> localizacion/corridas/
```

**Después del piloto, localmente y en este orden** (el test solo si la validación cumple el criterio):

```bash
LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6; PY=~/miniforge3/envs/tesis/bin/python
CK=localizacion/corridas/hypatia_s45_single_b45_cerca_s0_<fecha-hora>/mejor.pt
LD_PRELOAD=$LD $PY figuras/s45_evaluacion.py s45 $CK --conjunto val      # DECISION (criterio de arriba)
$PY figuras/s45_evaluacion.py e1 --conjunto val                          # E1 exploratorio (sin GPU, detecciones guardadas)
LD_PRELOAD=$LD $PY figuras/s45_evaluacion.py s45 $CK --conjunto test     # solo si se acepta: confirmacion
LD_PRELOAD=$LD $PY figuras/s45_evaluacion.py tracking $CK                # modo single, mismo algoritmo y parametros
LD_PRELOAD=$LD $PY figuras/s45_evaluacion.py yeast $CK                   # Yeast6_1, exploratorio (sin GT)
```

## Alcance y limitaciones (anticipadas)

- **S45 solo se evalúa con la PSF simulada.** En Yeast6_1 la imagen de la partícula tiene varias manchas compactas que esa PSF no produce para un emisor puntual (`resultados_multideteccion_yeast6_1.md`). Que S45 dé menos detecciones allí **no** significaría que localiza mejor el objeto: puede ser solo que suprime manchas. Lo de Yeast6_1 se reporta como exploratorio y se compara con el centro de luz, no con un GT.
- **El GT entrenado es «el emisor real».** S45 aprende a no detectar el reflejo ni el fondo, pero no aprende nada sobre estructuras de varias fuentes.
- **Una sola semilla:** la diferencia frente a B debe ser clara en validación para justificar una segunda. Se usará una sola semilla salvo que se decida otra cosa después del piloto.
