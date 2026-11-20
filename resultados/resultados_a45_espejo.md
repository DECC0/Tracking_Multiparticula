# Referencia A45: ¿aprende la CNN a usar el reflejo con β = 45° fijo?

**Estado (2026-11-19):** las cuatro corridas terminaron (100 épocas). La evaluación factorial está completa: 10 celdas red × test, evaluadas en local con el mismo protocolo, y el análisis con bootstrap pareado está hecho (sección [Resultados](#resultados-de-la-evaluación-factorial)). **Conclusión: H1 no se sostiene.** Con β = 45° fijo, la CNN no mejora z con la luz del reflejo; lo que aprende de los reflejos es a **no detectarlos** como emisores. Quedan pendientes, por decisión explícita, la fusión D, la CRLB y el diagnóstico S2.

**Pregunta.** La red de referencia A (`hypatia_celula_b45_cerca_20261110-234627`) se entrenó con β sorteado en [40, 50]° y no usa el reflejo para z (`resultados_celula.md`). Con β fijo, ¿la misma CNN, con la misma pérdida, la misma entrada y los mismos datos salvo β, aprende a aprovechar la información axial del reflejo? La fusión explícita de la Etapa 0 (`resultados_fusion_espejo.md`) muestra que esa información existe: −29 nm sobre los emisores con reflejo localizable.

**Hipótesis.**
- **H1:** la red con reflejo (A45) es más precisa en z que una idéntica entrenada sin luz de reflejo (A45_sin), sobre las mismas escenas. Además, esa ventaja depende de que el reflejo esté en la imagen.
- **H0:** no hay diferencia más allá de la variabilidad entre semillas. El cuello de botella sería el aprendizaje de la correspondencia no local, no la falta de información sobre β.

## Configuraciones

| config | diferencias |
|---|---|
| `localizacion/configs/celula_b45fijo.yaml` (A45) | Frente a `celula.yaml`: `espejo_angulo_eje_rango_deg: null` (β = 45 en todas las muestras); `simulador.z_banco_nm: [-7596.266658713868, 3000.0]`, el banco de A (con β fijo se recalcularía a −7243 nm); `entrenamiento.nombre` |
| `localizacion/configs/celula_b45fijo_sin_reflejo.yaml` (A45_sin) | Lo mismo, más `ratio_reflejo_rango: [0, 0]`: el reflejo se simula y queda en el GT, pero sin luz |

- El flujo aleatorio de la geometría sigue sorteando sus 4 uniformes, así que φ y los demás sorteos son los mismos que con β variable.
- `ratio_reflejo` tiene su propio flujo (`spawn_key (idx, 1003)`). Por eso A45 y A45_sin ven **las mismas escenas de entrenamiento y validación** (semillas 1 y 2) y difieren solo en la luz del reflejo.

## Tests

Dos tests, ambos con 2000 imágenes y **semilla 4**, independiente de train (1), val (2) y del test anterior (3):
- `localizacion/datos/test_celula45fijo_b45_cerca`: con reflejo;
- `localizacion/datos/test_celula45fijo_sinrefl_b45_cerca`: las mismas escenas, sin luz de reflejo.

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY localizacion/generar_espejo.py --config localizacion/configs/celula_b45fijo.yaml --anillos-hacia-objetivo --split test --n 2000 --seed 4 \
    --salida localizacion/datos/test_celula45fijo_b45_cerca                 # 108 s
$PY localizacion/generar_espejo.py --config localizacion/configs/celula_b45fijo_sin_reflejo.yaml --anillos-hacia-objetivo --split test --n 2000 --seed 4 \
    --salida localizacion/datos/test_celula45fijo_sinrefl_b45_cerca         # 67 s
$PY figuras/a45_espejo.py verificar_tests                                    # 21 comprobaciones, ~15 s
```

- **Contenido:** 13 108 emisores, 13 051 en el FOV y 12 968 evaluables. 13 066 reflejos en el FOV. Cero reintentos y cero reflejos sin dibujar.
- **Nombres:** son los que busca `hypatia/espejo.sbatch` con `PREFIJO=celula45fijo` y `PREFIJO=celula45fijo_sinrefl`. Si el job los encuentra, no los regenera; si no, los regeneraría con la semilla 3 por defecto. **Hay que copiarlos a Hypatia antes de lanzar.**

## Verificaciones antes de entrenar

Todas pasan (`figuras/a45_espejo/a45_verificacion.csv`, 21 de 21):

| | comprobación | resultado |
|---|---|---|
| C1 | `celula.yaml` → `celula_b45fijo.yaml`: solo cambian β, `z_banco_nm` y el nombre | pasa |
| C2 | `celula_b45fijo` → `..._sin_reflejo`: solo cambian `ratio_reflejo_rango` y el nombre | pasa |
| C3 | config de la corrida A → `celula_b45fijo`: además, solo `workers` (2 en el YAML; el job lo pone en 8 = `CPUS`, como en A) | pasa |
| B1 | campos de PSF y rejilla z de A y de A45, con y sin reflejo: 531 planos de −7600 a 3000 nm, paso 20 nm | pasa, idénticos |
| B2 | `K_psf` usado: A, con y sin = 256 | pasa |
| B3 | stack del banco de A frente al de A45 (531 × 256 × 256) | pasa, **bit a bit** (diferencia máxima 0) |
| T1 | β = 45.0 exacto en las 2000 muestras de cada test | pasa |
| T3 | GT con/sin idéntico en todas las columnas salvo `photons_reflejo` (posiciones, fotones del real, D, `en_fov`, `en_rango_z`, posición y z del reflejo, `snr`) | pasa (13 108 filas, igualdad exacta) |
| T4 | `photons_reflejo`: con = ratio × photons (ratio en [0.45, 1.0]); sin = 0 | pasa |
| T5 | `muestras.csv` idéntico salvo `ratio_reflejo` (fondo, fotones, geometría, célula, reintentos) | pasa |
| I1 | imágenes de los tests = regeneradas desde la config (40 por test) | pasa, bit a bit |
| I2 | fondo y subposiciones del real y del reflejo idénticos con/sin | pasa |
| I3 | imagen sin ruido: con − sin = ratio × (luz del reflejo con ratio 1) | pasa (error relativo ≤ 8.7·10⁻¹⁶): **la única diferencia es la luz del reflejo, proporcional a su ratio** |
| I4 | ruido: la realización del Poisson y de la cámara difiere (98 % de los píxeles con distinto ADU) | informativo |
| E1 | muestras de entrenamiento y validación (20 por split): escenas con/sin idénticas | pasa |

Además, un entrenamiento de humo (1 época, 16 muestras, en el scratchpad) corre con las dos configs. `evaluate.py` lee los tests nuevos, incluido el canal de distancia, y escribe sus tablas. Con una red sin entrenar, sin detecciones, falla al dibujar `metricas.png` con eje log: es un artefacto de la red vacía, no del test.

**Comparabilidad.** Las escenas son las mismas: misma semilla, mismos sorteos y el mismo banco de PSF. Lo único que cambia entre los dos tests es la luz del reflejo, más una realización distinta del ruido. Por eso las diferencias se miden pareadas por emisor, con IC por bootstrap pareado de imágenes.

## Diseño factorial (evaluación)

Cada red se evalúa en los dos tests: M(red, imagen), con red ∈ {A45, A45_sin} e imagen ∈ {con, sin}, para cada semilla.

| efecto | definición | qué mide |
|---|---|---|
| de la imagen, con la red fija | I(red) = M(red, con) − M(red, sin) | cuánto cambia una red cuando aparece la luz del reflejo. Para A45, quitarlo la saca de su distribución; para A45_sin, agregarlo también |
| del entrenamiento, con la imagen fija | E(img) = M(A45, img) − M(A45_sin, img) | cuánto cambia la red por haberse entrenado con reflejo |
| interacción | I(A45) − I(A45_sin) = E(con) − E(sin) | si la ventaja de A45 depende de que el reflejo esté en la imagen |
| diagonal (dentro de distribución) | M(A45, con) − M(A45_sin, sin) = E(con) + I(A45_sin) | el valor de la información del reflejo para una red entrenada con ella, frente a una que nunca la tuvo |

**Métricas.** Las de `evaluate.py`: cilindro de 150/300 nm; recall, precisión, Jaccard, RMSE z y lateral, sesgo; FP sobre reflejos. Se reportan siempre de dos formas, sin elegir los casos favorables:
- **globales:** cada celda con todas sus detecciones;
- **pareadas sobre los mismos emisores:** los detectados en las celdas que se comparan, y además el conjunto común a las cuatro celdas de cada semilla.

Desgloses:
- z, fotones del real y del reflejo, `ratio_reflejo`;
- distancia al espejo y vecinos;
- cobertura y ganancia de la fusión D de la Etapa 0 sobre cada red.

**Uso del reflejo** (criterio principal, todas las condiciones):
1. diagonal < 0 en RMSE z pareado, con IC que excluye 0 y |efecto| > 2× la diferencia entre semillas;
2. I(A45) < 0 (a A45 le sirve el reflejo de la imagen);
3. interacción < 0 (la ventaja es específica del reflejo, no una mejora general por el entrenamiento);
4. Jaccard no inferior (Δ ≥ −0.01).

**Firmas de apoyo** (no son condiciones necesarias):
- **dosis–respuesta:** I(A45) crece con `ratio_reflejo` y con los fotones del reflejo, y es máxima donde la CRLB predice más ganancia (0.5–2 µm del espejo);
- **ganancia residual de D:** la fusión explícita mejora a A45 bastante menos de lo que mejoró a A (−29 nm);
- **eficiencia:** RMSE/CRLB conjunta deja de crecer hacia el espejo.

**Diagnóstico auxiliar S2 (no es una prueba por sí solo).** Desplazar el canal de distancia en inferencia y medir dz/dδ, contrastando con y sin reflejo. Ese canal también informa el prior de la célula, así que un efecto podría no ser triangulación. **No se exige correlación positiva entre los errores de A45 y los de la triangulación:** una red que use el reflejo puede hacerlo con su propia localización.

**Rechazo de H1:**
- la diagonal y la interacción quedan dentro del margen (±3 nm o la diferencia entre semillas, el mayor);
- I(A45) ≈ 0;
- la ganancia de D sobre A45 ≈ la que tuvo sobre A.

**Dos fuentes de incertidumbre, que se reportan por separado.**
- **Imágenes del test:** IC 95 % por bootstrap pareado de imágenes, con cada red fija. Mide cuánto cambiaría la cifra con otras 2000 escenas, no si el entrenamiento es estable.
- **Entre entrenamientos:** cada efecto se calcula por semilla (s0 con s0, s1 con s1) y se reporta para las dos, junto con su diferencia. Con dos semillas por condición, esa diferencia es la única estimación de la variabilidad de entrenamiento (un grado de libertad). Un IC de bootstrap estrecho no se interpreta como estabilidad entre semillas.

**Intermedio:** si E(sin) ≈ E(con) < 0, A45 es mejor pero no gracias al reflejo (por ejemplo, regularización). Si hay firmas pero el efecto es mucho menor que el de D, el uso es parcial.

## Semillas y costo

| | corridas | GPU-h en Hypatia | qué queda sin estimar |
|---|---|---|---|
| **propuesta: 2 semillas por condición** | A45 s0, s1; A45_sin s0, s1 | ~36.5 (4 × 9.1 h; ~9.5 h de reloj si van en paralelo) | con 2 semillas, la varianza entre semillas es una estimación tosca (un grado de libertad por condición) |
| alternativa: 3 corridas | A45 s0, s1; A45_sin s0 | ~27.5 | la variabilidad de A45_sin. La diagonal, E y la interacción suponen la misma varianza entre semillas en las dos condiciones, y no se puede saber si la única A45_sin salió buena o mala |

- 9.1 h por corrida es lo medido en A: 326 s por época × 100 épocas, con `CPUS=8`.
- Por corrida: `TIEMPO=0-14:00:00`, `MEMORIA` 24 G, `CPUS=8`.
- Local, después: 8 evaluaciones (4 redes × 2 tests) más A en los dos tests, la Etapa 0 sobre A45, la CRLB del test nuevo y el análisis. Del orden de 1–1.5 h (RTX 3060).

**Lanzamiento** (aprobado), desde la raíz del repo en Hypatia:
1. Las dos configs deben estar en la rama clonada allí (`prueba`).
2. Copiar antes los dos tests a `localizacion/datos/`.
3. Lanzar:

```bash
CONFIG=localizacion/configs/celula_b45fijo.yaml PREFIJO=celula45fijo EPOCAS=100 TIEMPO=0-14:00:00 CPUS=8 SEMILLA=0 bash hypatia/lanzar_espejo.sh cerca
CONFIG=localizacion/configs/celula_b45fijo.yaml PREFIJO=celula45fijo EPOCAS=100 TIEMPO=0-14:00:00 CPUS=8 SEMILLA=1 bash hypatia/lanzar_espejo.sh cerca
CONFIG=localizacion/configs/celula_b45fijo_sin_reflejo.yaml PREFIJO=celula45fijo_sinrefl EPOCAS=100 TIEMPO=0-14:00:00 CPUS=8 SEMILLA=0 bash hypatia/lanzar_espejo.sh cerca
CONFIG=localizacion/configs/celula_b45fijo_sin_reflejo.yaml PREFIJO=celula45fijo_sinrefl EPOCAS=100 TIEMPO=0-14:00:00 CPUS=8 SEMILLA=1 bash hypatia/lanzar_espejo.sh cerca
```

Antes de los cuatro `sbatch`, en Hypatia: `sha256sum -c figuras/a45_espejo/a45_tests_sha256.txt` (los 10 archivos de los dos tests deben dar `OK`; si alguno falla, no se lanza, porque el job regeneraría el test con la semilla 3 si falta `imagenes.npy`).

Corridas que se crean: `hypatia_celula45fijo_b45_cerca_s{0,1}` y `hypatia_celula45fijo_sinrefl_b45_cerca_s{0,1}`. Con `SEMILLA=0`, la inicialización y el orden de los datos son los de A, cuya semilla era 0. Cada job evalúa su `mejor.pt` solo en su test. La evaluación cruzada (factorial) se hace en local, después de traer las corridas.

## Verificaciones antes de lanzar

`$PY figuras/a45_espejo.py verificar_lanzamiento` (`figuras/a45_espejo/a45_verificacion_lanzamiento.csv`, 10 de 10 pasan). Reproduce los `--set` que agrega `hypatia/espejo.sbatch` (anillos cerca, `epocas=100`, `workers=8`, nombre, semilla; `EXTRA_SET` vacío):

> **Nota posterior (2026-11-19, lanzamiento de P2):** la línea del test en `hypatia/espejo.sbatch` pasó de `TEST=$DATOS/test_${PREFIJO}_b45_${ANILLOS}` a `TEST=${TEST:-$DATOS/test_${PREFIJO}_b45_${ANILLOS}}`, y se agregaron `EXIGIR_TEST` y `TEST_SHA256`. Sin esas variables, el comportamiento es el mismo. Pero L0 busca el texto exacto de la línea anterior, así que, si hoy se volviera a correr `verificar_lanzamiento`, L0 fallaría por una diferencia solo textual. La tabla de abajo es la del lanzamiento de A45 (2026-11-18), hecho con el script anterior, y sigue siendo válida. Este cambio no altera ningún resultado ni conclusión de esta etapa. Las comprobaciones del lanzamiento de P2 están en `figuras/p2_verificacion.py`.

| | comprobación | resultado |
|---|---|---|
| L0 | `espejo.sbatch` arma el nombre, la ruta del test y los overrides como se supone | pasa |
| L1 | misma condición, semilla 0 → 1: solo cambian `entrenamiento.semilla` y el nombre | pasa (con y sin) |
| L2 | misma semilla, A45 → A45_sin: solo cambian `ratio_reflejo_rango` y el nombre | pasa (s0 y s1) |
| L3 | corrida A → A45 s0 efectiva: solo β, `z_banco_nm` y el nombre (ahora también `workers` y `epocas` coinciden) | pasa |
| L4 | (`semilla`, `seed_train`, `seed_val`) = (s, 1, 2) en las cuatro: la semilla cambia solo la inicialización y el orden de los lotes (`train.py`), no los datos | pasa |
| L5 | nombres únicos; el glob `${NOMBRE}_*` con que el job busca su corrida no cruza las otras; ninguna corrida previa con esos nombres. `utils.carpeta_nueva` agrega fecha-hora y un sufijo si la carpeta existe, así que no se sobrescribe nada | pasa |
| L6 | el job busca `localizacion/datos/test_celula45fijo_b45_cerca` y `..._sinrefl_b45_cerca`, que existen con `imagenes.npy`, semilla 4 y n = 2000 | pasa |

Manifiesto sha256 de los tests: `figuras/a45_espejo/a45_tests_sha256.txt`.

## Limitaciones previstas

- Solo la variante cerca, en simulación, con β exactamente 45° tanto en entrenamiento como en evaluación. No dice nada de la robustez a un β real distinto de 45°.
- La red A sigue siendo de β variable. Compararla con A45 confunde β con la semilla, así que es contexto, no un endpoint.
- Con 2 semillas por condición, el margen de equivalencia es aproximado.

## Registro de lanzamiento

- Commit con las configs, el script de verificación y este documento: `b4adff4beb5109b562b630de472c6c47beee5a5f`, en la rama `prueba` (avance rápido desde `40a9608`). Se construyó sobre `origin/espejo` (`062d6ea`), cuyo código es idéntico al de la rama de trabajo `experimento/physics-informed`; `main` y `espejo` no cambiaron.
- Tests en Hypatia: el `sha256sum -c` no quedó registrado aquí. Sin embargo, las cuatro evaluaciones automáticas del job tienen un `gt_eval.csv` idéntico, bit a bit, al GT de los tests locales de semilla 4 (comprobación H, abajo). Por lo tanto, el job usó estos tests y no regeneró ninguno con la semilla 3.
- Ids de SLURM: no registrados.

| corrida | carpeta (`localizacion/corridas/`) | épocas | `mejor.pt` (época, val_total) | lr final |
|---|---|---|---|---|
| A45 s0 | `hypatia_celula45fijo_b45_cerca_s0_20261118-075106` | 100 | 98, 0.28951 | 1.25e-4 |
| A45 s1 | `hypatia_celula45fijo_b45_cerca_s1_20261118-075106` | 100 | 97, 0.28748 | 1.25e-4 |
| A45_sin s0 | `hypatia_celula45fijo_sinrefl_b45_cerca_s0_20261118-170454` | 100 | 99 (la última), 0.26943 | **2.5e-4** |
| A45_sin s1 | `hypatia_celula45fijo_sinrefl_b45_cerca_s1_20261118-170511` | 100 | 99 (la última), 0.27242 | 1e-5 (mínimo) |

**Desviaciones del protocolo y fallos de ejecución.**
1. **A45_sin s0 probablemente no convergió del todo.** Su lr bajó solo dos veces y terminó en 2.5e-4, lejos del mínimo de 1e-5. Además, val_total cayó de 0.2781 a 0.2694 en las dos últimas épocas ([`fig_a45_curvas`](../figuras/a45_espejo/fig_a45_curvas.png)). No se reanudó ni se tocaron sus pesos. Se usa su `mejor.pt`, que es la época 99, como manda el criterio de selección por validación.
   - Esa red podría mejorar con más entrenamiento, y eso agranda la diferencia entre las semillas de A45_sin.
   - Si mejorara, la diagonal de s0 se volvería más positiva, es decir, aún más en contra de H1. Por eso no puede explicar el resultado (ver Interpretación).
2. **Selección del checkpoint.** En las cuatro corridas, `mejor.pt` es el mínimo de val_total del `log.csv`. En A45 difiere de `ultimo.pt` en menos de 2·10⁻⁴ de val_total. En A45_sin es el mismo checkpoint.
3. **La val_total no sirve para comparar A45 con A45_sin.** Cada una se mide sobre imágenes distintas (con y sin luz de reflejo), aunque las escenas y el target sean los mismos. Por eso no se usa como resultado.

## Resultados de la evaluación factorial

### Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/a45_espejo.py verificar_evaluacion   # 26 comprobaciones, ~2 s
$PY figuras/a45_espejo.py evaluar                # 10 x evaluate.py, ~25 min en la RTX 3060 (55-225 s por celda)
$PY figuras/a45_espejo.py consistencia           # auditoria del emparejamiento y diagonales locales frente a Hypatia
$PY figuras/a45_espejo.py analisis --n-boot 2000 # ~15 s
```

- **Celdas.** Son 10: A45 s0, A45 s1, A45_sin s0, A45_sin s1 y A, cada una en los dos tests.
- **Evaluación.** `localizacion/evaluate.py` sin cambios, con `mejor.pt`, la RTX 3060 local, fp16, `postproc` del checkpoint (umbral 0.4, confianza `masa`) y cilindro de 150/300 nm.
- **Salidas.** Cada celda escribe en `<corrida>/evaluacion_local_<test>/`, con su `evaluate.log`. Las evaluaciones de Hypatia (`<corrida>/evaluacion_<test>/`) quedan intactas.
- **Pesos.** El sha256 de los cinco `mejor.pt` es igual antes y después de evaluar (`a45_checkpoints_sha256.txt`).

**Verificación previa** (`a45_verificacion_evaluacion.csv`: 26 de 26 pasan):
- **Tests (V1–V4).** El GT de los dos tests tiene las mismas 13 108 filas, con claves (`video_id`, `frame`, `particle_id`) únicas. Es idéntico salvo `photons_reflejo`: 2000 imágenes de un cuadro, 12 968 emisores evaluables. Además, `muestras.csv` (incluida la geometría del canal de distancia) y `config_simulador.json` son idénticos.
- **Checkpoints (K1–K4).** Convención z `hacia_objetivo`. La config de cada checkpoint es igual al `config.yaml` de su corrida, y su época es la de menor val_total. Entre redes solo difieren:
  - A45 frente a A45_sin: `ratio_reflejo_rango`;
  - s0 frente a s1: `entrenamiento.semilla`;
  - A frente a A45: β y `z_banco_nm`.

  Todas difieren también en el nombre.
- **Protocolo (P).** Es igual para las cinco redes:
  - cámara y PSF tomadas del test, con 98.48 nm/px y el mismo rango z;
  - rejilla de voxeles (s = 4, 55 planos de −2700 a 2700 nm);
  - post-procesado y normalización `robusta`;
  - canal de distancia al espejo.
- **Hypatia (H).** Las cuatro evaluaciones automáticas usaron estos tests (GT bit a bit), `mejor.pt`, 150/300 nm, fp16 y el mismo post-procesado.
- **Dos ajustes de la comprobación, no de los datos:**
  - pandas lee los floats del CSV con su parser por defecto, que puede diferir en 1 ulp del texto. El `gt_eval.csv` guarda esos valores, así que se compara leyéndolo *round-trip*.
  - El checkpoint de A no tiene `checkpoint_cada` ni `metricas_val`, que son opciones de `train.py` posteriores a A, apagadas y sin efecto sobre la red. Se tratan como su valor por defecto.

**Auditoría del emparejamiento** (`a45_auditoria_emparejamiento.csv`; 10 de 10). Se comprueba sobre los CSV de `evaluate.py`, en cada celda:
- **Reconstrucción.** Cada emisor detectado, con su posición GT más el error (dx, dy, dz), reconstruye una predicción emparejada del mismo `(video_id, frame)`. La diferencia máxima es 1.4·10⁻¹⁴ px.
- **Correspondencia.** Es uno a uno y cubre todas las predicciones emparejadas.
- **Cilindro.** Todos los pares están dentro del cilindro.
- **tp.** Coincide con la condición de evaluable.

Los emisores se alinean entre celdas por merge sobre (`video_id`, `frame`, `particle_id`) con `validate="1:1"`, nunca por índice de fila.

**Consistencia con Hypatia** (`a45_consistencia_hypatia.csv`; 4 de 4 dentro de la tolerancia fijada antes de mirar: |Δ| ≤ 0.003 en recall, precisión y Jaccard, ≤ 0.5 nm en RMSE z, ≤ 0.2 nm lateral, y concordancia de `detectado` ≥ 99 %):
- **Global.** |ΔRMSE z| ≤ 0.044 nm, |ΔJaccard| ≤ 1.3·10⁻⁴ y concordancia de `detectado` ≥ 99.99 %, con a lo sumo 1 emisor distinto por celda.
- **Por emisor.** La mediana de |Δdz| es 0.01 nm. Entre 5 y 10 de unos 10 300 emisores difieren en más de 1 nm (máximo 71 nm): con fp16 en otra GPU, el máximo cae ocasionalmente en otro plano. Esto no afecta al análisis.

**Análisis** (`analisis`):
- **Bootstrap.** Se remuestrean imágenes (`video_id`), con B = 2000 y semilla 20261119. Los pesos son los mismos para las 10 celdas y las dos semillas, así que todas las diferencias son pareadas por escena.
- **Variabilidad entre imágenes.** El IC 95 % de cada efecto, calculado con cada red fija.
- **Variabilidad entre entrenamientos.** Se reporta aparte: cada efecto se calcula por semilla (s0 con s0, s1 con s1), con la diferencia s0 − s1 y el promedio de ambas. El IC del promedio cubre solo la variabilidad entre imágenes.
- **RMSE en tres versiones:**
  - **global:** cada celda con sus propias detecciones;
  - **común del par:** emisores detectados por las dos celdas comparadas;
  - **común a 4:** detectados por las 4 celdas A45/A45_sin de la semilla, unos 9 500 de 12 968. Se usa para la interacción.

### Tabla 1: las 10 celdas

Métricas de `evaluate.py`; IC 95 % por bootstrap de imágenes.
- **FP (sobre reflejo):** FP a ≤ 150 nm laterales de un reflejo.
- **común 4 y común 10:** RMSE z sobre los emisores detectados por las 4 celdas de la semilla (9533 en s0 y 9490 en s1) y por las 10 celdas (8652).

| red | s | test | recall | precisión | Jaccard | FP (sobre reflejo) | RMSE z global [nm] | RMSE z común 4 | RMSE z común 10 | RMSE lat [nm] | sesgo z [nm] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A45 | 0 | con | 0.7968 | 0.9553 | 0.7681 [0.7586, 0.7771] | 484 (29) | 73.8 [72.0, 75.7] | 66.6 | 63.4 | 21.25 | +1.69 |
| A45 | 0 | sin | 0.8025 | 0.9630 | 0.7785 [0.7690, 0.7876] | 400 (2) | 73.3 [71.5, 75.2] | 65.4 | 61.6 | 20.95 | +0.42 |
| A45 | 1 | con | 0.7973 | 0.9519 | 0.7664 [0.7571, 0.7756] | 522 (29) | 74.3 [72.5, 76.2] | 67.1 | 64.3 | 21.42 | +1.36 |
| A45 | 1 | sin | 0.8000 | 0.9610 | 0.7749 [0.7653, 0.7840] | 421 (1) | 72.4 [70.7, 74.2] | 65.4 | 62.6 | 21.19 | −0.64 |
| A45_sin | 0 | con | 0.7815 | **0.7256** | **0.6032** [0.5959, 0.6103] | **3832 (3259)** | 74.2 [72.3, 76.0] | 67.7 | 64.5 | 21.27 | +0.34 |
| A45_sin | 0 | sin | 0.7992 | 0.9639 | 0.7760 [0.7669, 0.7852] | 388 (1) | 73.0 [71.4, 74.8] | 65.2 | 61.9 | 21.07 | −0.78 |
| A45_sin | 1 | con | 0.7798 | **0.7344** | **0.6083** [0.6008, 0.6155] | **3657 (3105)** | 74.2 [72.4, 76.0] | 67.8 | 65.1 | 21.31 | +0.94 |
| A45_sin | 1 | sin | 0.7983 | 0.9565 | 0.7703 [0.7609, 0.7796] | 471 (3) | 72.3 [70.6, 74.2] | 64.2 | 61.2 | 21.21 | −0.79 |
| A (β 40–50°, contexto) | 0 | con | 0.7507 | 0.9515 | 0.7230 [0.7135, 0.7318] | 496 (25) | 79.4 [77.5, 81.2] | — | 69.0 | 21.35 | +3.12 |
| A (β 40–50°, contexto) | 0 | sin | 0.7481 | 0.9608 | 0.7259 [0.7165, 0.7354] | 396 (2) | 76.2 [74.5, 77.9] | — | 67.3 | 20.71 | +1.09 |

Las diagonales (A45 en con, A45_sin en sin) reproducen las de Hypatia (§ Consistencia). La figura [`fig_a45_celdas`](../figuras/a45_espejo/fig_a45_celdas.png) muestra las celdas como gráfico de interacción.

### Tabla 2: efectos factoriales sobre el RMSE z pareado [nm]

Negativo = mejora. Pareado sobre los emisores detectados por las celdas comparadas; la interacción, sobre el conjunto común a las 4 celdas de la semilla. IC 95 % por bootstrap pareado de imágenes.

| efecto | definición | s0 | s1 | promedio de semillas | s0 − s1 |
|---|---|---|---|---|---|
| I(A45) | M(A45, con) − M(A45, sin) | +1.02 [−0.94, +2.81] | +1.60 [−0.18, +3.40] | +1.31 [−0.37, +2.98] | −0.58 [−2.01, +0.77] |
| I(A45_sin) | M(A45_sin, con) − M(A45_sin, sin) | +2.42 [+0.70, +4.14] | +3.51 [+1.76, +5.29] | +2.97 [+1.32, +4.56] | −1.09 [−2.43, +0.15] |
| E(con) | M(A45, con) − M(A45_sin, con) | −1.07 [−2.03, −0.18] | −0.68 [−1.54, +0.17] | −0.88 [−1.56, −0.22] | −0.39 [−1.57, +0.76] |
| E(sin) | M(A45, sin) − M(A45_sin, sin) | +0.02 [−0.80, +0.85] | +0.67 [−0.14, +1.44] | +0.35 [−0.24, +0.94] | −0.65 [−1.78, +0.51] |
| interacción | I(A45) − I(A45_sin) | −1.36 [−2.43, −0.27] | −1.87 [−2.91, −0.83] | −1.62 [−2.42, −0.80] | +0.52 [−0.94, +1.92] |
| **diagonal** | M(A45, con) − M(A45_sin, sin) | +1.43 [−0.46, +3.15] | **+2.93 [+1.15, +4.65]** | **+2.18 [+0.57, +3.77]** | −1.50 [−2.89, −0.08] |

### Tabla 3: efectos sobre la detección y las demás métricas (globales)

Por semilla, s0 / s1, con el IC 95 % en `a45_efectos.csv`.

| efecto | Jaccard | precisión | recall | RMSE z global [nm] | RMSE lat común 4 [nm] | sesgo z global [nm] |
|---|---|---|---|---|---|---|
| I(A45) | −0.010 / −0.009 | −0.008 / −0.009 | −0.006 / −0.003 | +0.5 / +1.9 | +0.27 / +0.24 | +1.3 / +2.0 |
| I(A45_sin) | **−0.173 / −0.162** | **−0.238 / −0.222** | −0.018 / −0.018 | +1.2 / +1.9 | +0.61 / +0.74 | +1.1 / +1.7 |
| E(con) | **+0.165 / +0.158** | **+0.230 / +0.218** | +0.015 / +0.017 | −0.4 / +0.1 | −0.43 / −0.34 | +1.3 / +0.4 |
| E(sin) | +0.003 / +0.005 | −0.001 / +0.005 | +0.003 / +0.002 | +0.3 / +0.1 | −0.09 / +0.15 | +1.2 / +0.1 |
| interacción | +0.162 / +0.154 | +0.231 / +0.213 | +0.012 / +0.016 | −0.6 / −0.0 | −0.34 / −0.49 | +0.1 / +0.3 |
| diagonal | −0.008 / −0.004 | −0.009 / −0.005 | −0.002 / −0.001 | +0.8 / +2.0 | +0.18 / +0.39 | +2.5 / +2.1 |

En RMSE z, el global y el pareado coinciden en signo. El global es más ruidoso porque cada celda promedia sobre emisores distintos.

### Tabla 4: variabilidad entre semillas de una misma celda (s0 − s1)

| celda | RMSE z global [nm] | RMSE z pareado [nm] (n) | Jaccard | FP |
|---|---|---|---|---|
| A45, con | −0.51 [−1.73, +0.67] | −0.30 [−1.12, +0.53] (10 144) | +0.002 [−0.002, +0.006] | −38 [−76, 0] |
| A45, sin | +0.86 [−0.25, +2.05] | +0.39 [−0.45, +1.31] (10 194) | +0.004 [−0.000, +0.007] | −21 [−58, +16] |
| A45_sin, con | −0.00 [−1.18, +1.17] | −0.55 [−1.34, +0.22] (9 911) | −0.005 [−0.009, −0.001] | +175 [+97, +254] |
| A45_sin, sin | +0.74 [−0.31, +1.86] | +0.66 [−0.15, +1.43] (10 147) | +0.006 [+0.002, +0.010] | −83 [−120, −47] |

- **RMSE z.** Ninguna diferencia entre semillas de una misma celda se distingue del ruido de las imágenes (todas ≤ 0.9 nm).
- **Efecto diagonal.** Sí difiere entre semillas: +1.4 frente a +2.9 nm, con s0 − s1 = −1.5 [−2.9, −0.1] nm. Con dos semillas por condición, la variabilidad de entrenamiento resulta del mismo orden que los efectos (1–3 nm).
- **Precisión de A45_sin.** Difiere entre semillas (FP: +175 en con, −83 en sin). Esto es compatible con la convergencia incompleta de s0.

### Criterios del diseño (`a45_criterios.csv`)

Variabilidad entre semillas: 1.50 nm. Es la mayor de |s0 − s1| de las celdas A45-con y A45_sin-sin (pareadas) y de |diagonal(s0) − diagonal(s1)|. Margen: max(3 nm, 1.50) = 3 nm.

| criterio de "uso del reflejo" | resultado | cumple |
|---|---|---|
| 1. diagonal < 0 (IC excluye 0) y \|efecto\| > 2× variabilidad entre semillas | **+**1.43 / **+**2.93 nm: signo contrario | **no** |
| 2. I(A45) < 0 | +1.02 / +1.60 nm, IC incluyen 0 | **no** |
| 3. interacción < 0 | −1.36 / −1.87 nm, IC excluyen 0 | sí (pero ver Interpretación: no es una ganancia de A45) |
| 4. Jaccard no inferior en la diagonal (Δ ≥ −0.01) | −0.008 / −0.004 | sí |

| criterio de rechazo de H1 | resultado |
|---|---|
| diagonal dentro de ±3 nm | estimación +2.18 nm, dentro; el IC [+0.57, +3.77] cruza el margen por el lado **desfavorable** a H1 |
| interacción dentro de ±3 nm | −1.62 [−2.42, −0.80] nm, IC dentro del margen |
| I(A45) ≈ 0 | +1.31 [−0.37, +2.98] nm, IC dentro de ±3 nm |
| ganancia de D sobre A45 ≈ la que tuvo sobre A | **pendiente** (la fusión D no se corrió) |

> **Control posterior (2026-11-19):** la fusión D sobre A45 se evaluó en [`resultados_fusion_espejo_a45.md`](resultados_fusion_espejo_a45.md). Este documento no se modificó salvo por esta referencia.

### Desgloses (`a45_por_rango.csv`, [`fig_a45_por_rango`](../figuras/a45_espejo/fig_a45_por_rango.png))

RMSE z sobre el conjunto común a 4, por rango:
- **`ratio_reflejo` (0.45–1).** I(A45) está entre 0 y +2.5 nm en los cuatro rangos, sin tendencia. No hay dosis–respuesta.
- **Fotones del reflejo.** I(A45) es de +1 a +3 nm desde ~900 fotones. En el primer rango (450–900) es negativo (−11 a −16 nm), pero con IC enormes [−41, +15] y pocos emisores, y lo mismo le pasa a A45_sin. No es una firma de uso.
- **Distancia al espejo:**
  - **< 0.5 µm:** el reflejo empeora a las dos redes, A45 en +6/+8.5 nm (IC incluye 0) y A45_sin en +27/+23 nm. Aquí está casi toda la interacción (−21/−15 nm).
  - **0.5–1 µm:** +5.5/+6.1 nm frente a +8.9/+9.8.
  - **1–2 µm**, donde la CRLB predice la mayor ganancia: I(A45) = +1.2/+0.3 nm, IC incluye 0. No hay ganancia.
- **Reflejo ajeno a < 8 px.** El reflejo de otro emisor empeora z en ambas redes, A45 en +5 a +11 nm y A45_sin en +15 a +23 nm. En recall: −0.07 en A45, −0.09 en A45_sin.
- **z, fotones del real y vecinos reales.** No hay un patrón que cambie la conclusión. I(A45) es negativo solo en el rango de menos fotones del real (−9/−10 nm, con IC que incluyen 0), igual que I(A45_sin): es ruido común a las dos redes, no un efecto del entrenamiento.

### Reflejos detectados como emisores

Fracción de los reflejos en el FOV que tienen un FP encima, según el z′ del reflejo:

| z′ del reflejo [nm] | n | A45 s0 / s1 | A45_sin s0 / s1 | A |
|---|---|---|---|---|
| < −5000 | 1569 | 0.001 / 0.002 | 0.073 / 0.049 | 0.001 |
| −5000 a −3500 | 4861 | 0.002 / 0.002 | 0.091 / 0.072 | 0.002 |
| −3500 a −2500 | 3709 | 0.003 / 0.001 | 0.191 / 0.187 | 0.002 |
| −2500 a 0 (dentro del rango axial de la red) | 2927 | 0.003 / 0.004 | **0.712 / 0.710** | 0.002 |

- **A45_sin**, que nunca vio luz de reflejo, toma como emisor real el 71 % de los reflejos cuyo z′ cae dentro de su rango axial.
- **A45 y A** rechazan casi todos (0.2–0.4 %).

Este número sale de `gt_eval.csv`, columna `reflejo_con_fp`, de las evaluaciones locales; no hay CSV aparte.

### Referencia A (β variable, contexto, no endpoint)

Mismos tests y escenas (`a45_referencia_A.csv`). RMSE z pareado:

| comparación | test con | test sin |
|---|---|---|
| A45 − A | −6.5 / −5.8 nm (s0 / s1) | −6.1 / −5.6 nm |
| A45_sin − A | −5.2 / −5.3 nm | −6.0 / −6.6 nm |

- **Jaccard.** A45 − A es +0.04 a +0.05 en los dos tests.
- **I(A)** = +1.9 [+0.2, +3.5] nm pareado: la luz del reflejo también empeora a A.

## Interpretación

**Respuesta a la pregunta principal.** Con β = 45° fijo, la CNN convencional **no aprende a usar el reflejo para mejorar z**:
- **Diagonal.** Dentro de su propia distribución, A45 localiza en z **peor** que una red idéntica que nunca vio luz de reflejo: +2.2 [+0.6, +3.8] nm en el promedio de semillas, +1.4 en s0 (no significativo) y +2.9 en s1 (significativo).
- **I(A45).** Quitarle la luz del reflejo a A45 no la empeora: tiende a mejorarla en 1.3 nm, con un IC dentro de ±3 nm.
- **Criterios.** Los criterios 1 y 2 del diseño fallan. La ganancia de −29 nm que logra la fusión explícita de la Etapa 0 queda fuera del alcance de estas redes.

**La interacción negativa no es una ganancia.** El criterio 3 se cumple (−1.6 nm), pero sale de I(A45_sin) = +3.0 nm frente a I(A45) = +1.3 nm. La luz del reflejo **perjudica menos** a A45 que a A45_sin; a ninguna de las dos la beneficia. Los desgloses lo confirman:
- la interacción se concentra donde el reflejo se superpone al real (d < 0.5–1 µm) o hay reflejos ajenos cerca;
- en ningún rango I(A45) es negativo con un IC que excluya 0.

Lo que A45 aprendió es a **descontar** la luz del reflejo como un fondo estructurado, de forma parcial, no a extraer de ella información axial.

**Lo que sí aprendió del reflejo: no detectarlo.** El efecto grande del entrenamiento con reflejo está en la detección, no en z: E(con) = +0.16 en Jaccard y +0.22 en precisión. Esto **no prueba** que la red haya aprendido la ecuación del espejo. Hay dos claves posibles para rechazar un reflejo con z′ dentro de rango:
- **local:** la forma de la PSF del reflejo, con la pupila recortada (`recorte_pupila_reflejo`), que es complementaria del recorte del real;
- **no local:** el emparejamiento con su real.

Estos datos no las distinguen. Separarlas requeriría un test dedicado (por ejemplo, reflejos sin su real), que no se ha propuesto ni corrido.

**El β fijo ayuda, pero no por el reflejo.** A45 y A45_sin son 5–6.5 nm mejores en z que A sobre los mismos emisores, y unos +0.05 en Jaccard. Como A45_sin, sin luz de reflejo, mejora tanto como A45, la ventaja de fijar β no se atribuye al reflejo. Una explicación posible, que es una **hipótesis no probada**: con β fijo, la geometría de la célula tangente al espejo y el canal de distancia determinan un prior de z más estrecho. La comparación con A confunde además la corrida de entrenamiento: es contexto, no un efecto.

**Variabilidad.** La interacción y I(A45_sin) son estables entre semillas; s0 − s1 incluye 0. La diagonal no lo es (−1.5 [−2.9, −0.1] nm). Con dos semillas, la variabilidad de entrenamiento es del mismo orden que los efectos de 1–3 nm. Por eso no se le da peso a ninguna diferencia de RMSE z menor que unos 2 nm entre redes. La conclusión principal no depende de eso: la diagonal tiene el signo opuesto a H1 en ambas semillas.

**Convergencia de A45_sin s0.** No cambia la conclusión. Si siguiera mejorando, M(A45_sin, sin, s0) bajaría, y la diagonal de s0 (+1.4 nm) crecería, alejándose aún más de H1. La semilla convergida (s1) es la que da la diagonal más desfavorable (+2.9 nm).

**Qué no dicen estos resultados.**
- Son simulación: variante cerca, β exactamente 45° en entrenamiento y test, el mismo modelo de PSF y de reflejo (espejo ideal infinito, recorte de pupila). No es validación experimental.
- No descartan que **otra** arquitectura, otra pérdida o una restricción geométrica explícita aproveche el reflejo. Solo muestran que **esta** CNN, con esta pérdida, no lo hace por sí sola aunque β sea fijo.
- H0 queda en pie: la información existe, como muestra la Etapa 0, pero la CNN convencional no la usa. Lo que bloquea su uso no es la incertidumbre en β.
- Faltan, por decisión explícita, la ganancia de la fusión D sobre A45 (último criterio de rechazo), la eficiencia RMSE/CRLB y el diagnóstico S2.

## Archivos

| archivo | contenido |
|---|---|
| `figuras/a45_espejo.py` | `verificar_evaluacion`, `evaluar`, `consistencia`, `analisis` (además de `verificar_tests` y `verificar_lanzamiento`) |
| `figuras/a45_espejo/a45_verificacion_evaluacion.csv`, `a45_checkpoints.csv`, `a45_checkpoints_sha256.txt` | verificación previa, época y val de cada `mejor.pt`, manifiesto |
| `figuras/a45_espejo/a45_auditoria_emparejamiento.csv`, `a45_consistencia_hypatia.csv`, `a45_tiempos_evaluacion.csv` | auditoría, consistencia con Hypatia, tiempos |
| `figuras/a45_espejo/a45_celdas.csv` | las 10 celdas: métricas globales con IC y RMSE sobre los conjuntos comunes |
| `figuras/a45_espejo/a45_efectos.csv` | todos los efectos × métrica × versión (global, común del par, común a 4) × semilla (0, 1, promedio, s0 − s1), con IC y n |
| `figuras/a45_espejo/a45_semillas.csv`, `a45_referencia_A.csv`, `a45_criterios.csv`, `a45_por_rango.csv`, `a45_analisis_meta.json` | semillas, referencia A, criterios, desgloses y parámetros del bootstrap |
| `figuras/a45_espejo/fig_a45_{celdas,efectos,por_rango,curvas}.{png,pdf}` | figuras |
| `localizacion/datos/a45_espejo/a45_emisores.csv.gz` (gitignored) | crudo por emisor: claves, variables y detectado/dx/dy/dz de las 10 celdas |
| `localizacion/corridas/<corrida>/evaluacion_local_<test>/` (gitignored) | salidas completas de `evaluate.py` de cada celda, con su `evaluate.log` |
