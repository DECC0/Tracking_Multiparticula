# Tracking 3D con el modelo final (P3 fijo) frente a A45 (2026-11-20)

**Pregunta:** ¿mejora la corrección axial *physics-informed* (P3 fijo) el tracking 3D de varias partículas, con el mismo enlace temporal y los mismos parámetros que A45? ¿La mejora está en la **localización** de los puntos de las trayectorias o en la **asociación** temporal?

**Datos:** solo simulación.
- Videos auténticos del simulador (no imágenes independientes encadenadas) con la configuración de A45 (`celula_b45fijo`, variante cerca).
- 50 cuadros a 10 Hz, con difusión browniana 3D dentro de la célula (superficie reflectante).
- Espejo a 45° y sus reflejos; de 4 a 12 partículas por célula.
- D = 0.02 y 0.2 µm²/s, es decir, pasos rms por eje de 63 y 200 nm.

**Sin reentrenar** y sin modificar A45, P2, P3, checkpoints ni resultados anteriores.

## Alcance de la conclusión

- **Demostrado (en simulación):** P3 fijo mejora la **precisión axial** de las trayectorias, con el mismo enlace y los mismos parámetros que A45:
  - el RMSE de z a lo largo de las pistas baja de 68.2 a 48.9 nm (−19.2 nm, IC 95 % [−21.8, −16.6]);
  - α ISBI sube 0.041 [0.033, 0.049];
  - el control con oráculo de identidad muestra que toda esa ganancia es de localización.
- **No demostrado:** **ninguna mejora significativa en la asociación temporal.** Los IC de las diferencias pareadas P3 − A45 incluyen el 0 en:
  - cambios de identidad por pista: −0.016 [−0.062, 0.026];
  - fragmentación por pista: −0.054 [−0.117, 0.008];
  - partículas seguidas: 0.000 [−0.021, 0.020];
  - cambios de identidad en encuentros separados en z: −0.17 [−0.59, 0.18] por cada 100 cuadros.
  
  Con estos datos no se puede afirmar que P3 reduzca los cambios de identidad ni la fragmentación.
- **El tracker se configuró con el D verdadero de cada secuencia** (ver «Uso del D verdadero»). Esto no favorece a ninguno de los dos modelos, porque es el mismo para ambos. Pero es información que en datos reales no se tiene y hay que resolver antes de aplicar el método a microscopía experimental.

## Código

| archivo | qué hace |
|---|---|
| `localizacion/tracking_3d.py` | tracker 3D en línea, sin GT (ver abajo) |
| `localizacion/infer_tracking_p3.py` | de punta a punta: secuencia (TIFF multipágina, carpeta de TIFF de una página en orden natural, `.npy` (T, H, W) / (N, T, H, W) o carpeta con `secuencias.npy`) + geometría del espejo → `infer_p3.inferir` cuadro a cuadro (P3 fijo y/o A45, sin cambios) → tracker. `--detecciones-de` vuelve a enlazar sin correr las redes. Una carpeta con `imagenes.npy` (imágenes independientes) se rechaza |
| `localizacion/metricas_tracking.py` | evaluación con GT, solo después del enlace |
| `localizacion/tests/test_tracking_3d.py` | 13 tests (en `correr_tests.py`) |
| `localizacion/generar_secuencias_tracking.py` | las secuencias temporales de selección, evaluación y la demo (TIFF + `config.json`), deterministas |
| `figuras/tracking_p3.py` | el experimento: `datos` (= el script anterior), `localizar`, `seleccion`, `analisis`, `manifiesto` |
| `figuras/tracking_p3/manifiesto_reproducibilidad.yaml` | rutas, tamaños y SHA256 de los datos, detecciones y checkpoints (no versionados) y del código y las tablas; semillas, entorno y comandos |
| `notebooks/visualizacion_modelo_physics_informed.ipynb`, sección 12 | figuras y visor temporal |

**Reutilizado sin cambios:**
- `tracking/enlace.py`: `asignacion_lap`, `CostoNormalizado` y `filtrar_cortas`;
- `tracking/metricas.py`: ISBI, identidades;
- `localizacion/metricas.emparejar`;
- `infer_p3.inferir`, `cargar_sistema` y `validar_geometria`, e `infer.camara_de`.

### Algoritmo (`tracking_3d.rastrear`)

1. **Predicción** de cada pista: la última posición (browniano) o la última posición más la velocidad del ajuste lineal de las últimas `n_velocidad` detecciones.
2. **Costo:** el χ² del residuo por eje en nm,
   χ² = Σ_e r_e² / (2σ_e² + g·paso²),
   con g los cuadros desde la última detección. Es `CostoNormalizado` con c_loc = 2. z pesa por su propio σ, sin reescalar.
3. **Compuertas:** χ² < r_χ² y, opcionalmente, una velocidad máxima lateral y axial (`max_desp_xy_nm`, `max_desp_z_nm`, en nm por cuadro).
4. **Asignación húngara aumentada de Jaqaman:**
   - una detección va a lo sumo a una pista;
   - nacimientos y pistas no detectadas cuestan r_χ²;
   - fuera de compuerta no se enlaza: en un cruce incompatible la pista se corta en vez de forzarse.
5. **Cascada por antigüedad:** primero se asignan las pistas vistas en el cuadro anterior y luego las perdidas. Así una pista perdida, cuya varianza es mayor, no le roba la detección a una recién vista.
6. **Huecos y terminación:** un hueco de hasta `max_gap` cuadros se cierra; con uno más largo la pista termina.
7. **Filtros:** `largo_min` (pistas cortas → `track_id` = −1) y `conf_min`.

**Propiedades:**
- Cada secuencia se enlaza por separado, con ids únicos en la tabla.
- El resultado no depende del orden de las filas.
- Con `max_gap` = 0 y browniano es exactamente el enlace cuadro a cuadro de `tracking/enlace.enlazar` (test).

**Limitación:** P3 y A45 no dan incertidumbre por detección, así que σ es global por eje.

**Sin GT en la inferencia** (verificado el 2026-11-20):
- **Estático:** `tracking_3d.py` e `infer_tracking_p3.py` no contienen ninguna referencia a `ground_truth`, `particle_id`, `en_fov`, `en_rango_z` ni a `metricas_tracking`.
- **Dinámico:** la demo se corrió con un *audit hook* de Python que registra cada archivo abierto, en una carpeta que solo tiene el TIFF y su `config.json`. No se abrió ningún `ground_truth*`, y `tracks_p3.csv` salió idéntico byte a byte al guardado.
- **Qué lee el enlace:** solo `frame, x_px, y_px, z_nm, conf` de las detecciones. El GT entra únicamente en `metricas_tracking.py` (después del enlace) y en los controles «oráculo» y «GT + tracker» de la evaluación.

### Salidas de `infer_tracking_p3.py`

En la carpeta `--salida`:

| archivo | contenido |
|---|---|
| `tracks_<m>.csv` | `track_id, frame, time_s, x_um, y_um, z_um, conf, modelo`, más `secuencia, det_id, x_px, y_px, z_nm` |
| `detecciones_<m>.csv` | **todas** las detecciones originales, con su `track_id` (−1 = no enlazada). Sirven para separar fallos de localización de fallos de enlace |
| `tracks_resumen_<m>.csv` | una fila por pista |
| `tracking.yaml` | parámetros del enlace; checkpoints con sha256; parámetros de P3; geometría, cámara y dt por secuencia; commit de git; comando; avisos |

- `m` es `p3` (columna `modelo = p3_fijo`) o `a45`.
- **Unidades:** x_um = x_px · pixel_nm / 1000, con el píxel (i, j) centrado en (x = j, y = i); z_um = z_nm / 1000, con +z hacia el objetivo; time_s = frame · dt.
- **dt:** se toma de `--dt-s`, si no del config del simulador, si no del `finterval` del TIFF ImageJ.

## Diseño del experimento

**Conjuntos:**
- **Selección:** semilla 7, 10 muestras base × 2 D = 20 secuencias.
- **Evaluación:** semilla 8, 25 × 2 = 50 secuencias, 386 trayectorias y 19 300 puntos GT.
- Las semillas son distintas de las de train (1), val (2) y los tests (3–6).
- Cada muestra base (célula, geometría, fotones, fondo y posiciones iniciales) se simula con los dos D. Respecto de la config de entrenamiento solo cambian `n_frames`, `D_rango_um2_s` y `n_emisores_rango`.

**Localización:** par A45 / P2 de la semilla 0, en GPU. Son 3500 cuadros por modelo, unos 11 min para los dos conjuntos.

**Parámetros del enlace** (iguales para A45 y P3), elegidos en selección **antes** de mirar la evaluación:
- **σ:** el RMS de los errores de los TP de **los dos modelos juntos**, (15.4, 15.7, 72.0) nm. Por separado: A45 (15.4, 15.7, 79.9) y P3 (15.5, 15.7, 63.1).
- **Paso:** √(2DΔt) con el D de cada secuencia, supuesto conocido como en `tracking_base.py`.
- **Rejilla:** movimiento {browniano, velocidad constante} × `max_gap` {0, 2, 5, 10} × `largo_min` {1, 5, 8} × r_χ {3.37, 4.59}.
- **Criterio:** β ISBI medio sobre los 2 modelos × 2 D.
- **Elegido:** browniano, `max_gap` = 10, `largo_min` = 8, r_χ = 4.59, con β = 0.549. Coincide con lo que se eligió para B1 en `resultados_tracking_3d.md`: huecos ≤ 10, pistas ≥ 8.

**Evaluación** (una sola corrida). Emparejamiento por cuadro con un cilindro de 150 / 300 nm. Las métricas ISBI usan ε = 150 nm en (x, y, z · 0.5), como `tracking_base`. Definiciones:
- **GT evaluable:** `en_fov & en_rango_z`. Las detecciones de emisores no evaluables se ignoran.
- **Partícula seguida:** pista GT de ≥ 10 cuadros, sin cambios de identidad y cubierta en ≥ 80 % de sus cuadros por una sola pista estimada.
- **RMSE en las pistas:** de los TP cuya pista es la mayoritaria de su partícula.
- **Encuentros:** otra partícula a < 400 nm lateral; se separan los de |Δz| < 500 nm de los separados en z. Cada cambio de identidad se atribuye a un encuentro si la partícula estuvo en uno en los cuadros que rodean el cambio.

**Cinco fuentes, con el mismo enlace:**

| fuente | detecciones | identidades | qué aísla |
|---|---|---|---|
| A45, P3 | las del modelo | el tracker | el sistema completo |
| A45 + oráculo, P3 + oráculo | las mismas | la identidad GT de su emparejamiento | solo la localización |
| GT + tracker | posiciones GT exactas | el tracker | los errores propios del enlace |

**Lectura:** la diferencia P3 − A45 **con oráculo** es la mejora de localización. Lo que queda de la diferencia con tracker es la mejora de **asociación**.

**IC:** 95 %, bootstrap pareado de secuencias (2000 réplicas).

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
$PY localizacion/generar_secuencias_tracking.py --procesos 12      # ~1.5 min -> localizacion/datos/tracking_p3/ (= tracking_p3.py datos)
LD_PRELOAD=$LD $PY figuras/tracking_p3.py localizar --procesos 12   # ~11 min GPU
$PY figuras/tracking_p3.py seleccion analisis manifiesto     # ~1 min -> figuras/tracking_p3/
# demo de punta a punta (~7 s en GPU):
LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py localizacion/datos/tracking_p3/demo/secuencia_demo.tif \
    --modelos p3 a45 --D-um2-s 0.2 --sigma-loc-nm 15.449543872919822 15.713179415394443 71.98851187751418 \
    --movimiento browniano --max-gap 10 --largo-min 8 --r-chi 4.59 --procesos 8 \
    --salida localizacion/datos/tracking_p3/demo/salida
```

### Uso del D verdadero

**Qué hace:** el paso esperado del enlace es paso = √(2DΔt), y se calculó con el **D verdadero de cada secuencia** (0.02 o 0.2 µm²/s), que es metadata del simulador (`muestras.csv`), como en `tracking_base.py`. Ese paso fija:
- el ancho de la compuerta;
- el término de difusión g·paso² en el costo de los huecos.

**Lo que no hace:** no es una posición ni una identidad GT, y es el mismo para A45 y P3, así que no sesga la comparación entre los dos.

**Por qué es un problema:** sí es información que un experimento real no tiene, y en la práctica el resultado depende de ella:
- con un paso subestimado, las pistas se cortan;
- con uno sobreestimado, hay más ambigüedad en los encuentros.

**Para datos reales hay que resolverlo** (no se probó aquí):
- fijar D a priori;
- o estimarlo con un primer enlace conservador y el MSD de sus pistas, como el D autocalibrado de `tracking_yeast6_1.py`;
- o usar una compuerta que cubra el rango de D plausible.

Además, el tracker usa un solo paso por secuencia: no modela poblaciones con D distintos en el mismo video.

## Resultados (evaluación: 50 secuencias, todas)

![](../figuras/tracking_p3/fig_tracking_p3_metricas.png)

| métrica | A45 | P3 fijo | A45 + oráculo | P3 + oráculo | GT + tracker |
|---|---|---|---|---|---|
| recall / precisión | 0.787 / 0.964 | 0.791 / 0.966 | igual | igual | 1 / 1 |
| RMSE x, y de los TP (nm) | 14.3, 14.6 | 14.2, 14.6 | | | 0 |
| RMSE z de los TP (nm) | 71.2 | **51.8** | | | 0 |
| RMSE z en las pistas (nm) | 68.2 | **48.9** | 70.1 | 50.1 | 0 |
| RMSE 3D en las pistas (nm) | 70.8 | **52.7** | 73.0 | 53.9 | 0 |
| α ISBI | 0.586 | **0.627** | 0.623 | 0.664 | 0.964 |
| JSC (puntos) | 0.687 | 0.699 | 0.778 | 0.782 | 0.933 |
| JSC de pistas | 0.898 | 0.905 | 0.886 | 0.883 | 1 |
| cambios de identidad por pista | 0.430 | 0.415 | 0 | 0 | 0.285 |
| fragmentación por pista | 1.84 | 1.78 | 1.95 | 1.86 | 0 |
| partículas seguidas | 0.553 | 0.553 | 0.712 | 0.717 | 0.849 |
| cobertura | 0.729 | 0.738 | 0.779 | 0.783 | 0.965 |
| cambios de id / 100 cuadros en encuentro (\|Δz\| < 500 nm) | 11.6 | 11.8 | 0 | 0 | 10.6 |
| ídem, encuentro separado en z | 0.92 | 0.75 | 0 | 0 | 0.14 |
| ídem, sin encuentro | 0.15 | 0.13 | 0 | 0 | 0 |

**Diferencias pareadas P3 − A45** (IC 95 %):

| métrica | con tracker | con oráculo (localización) | asociación (diferencia) |
|---|---|---|---|
| RMSE z en las pistas (nm) | **−19.2 [−21.8, −16.6]** | −20.1 | +0.8 [−2.4, 4.4] |
| RMSE 3D en las pistas (nm) | **−18.2 [−20.5, −15.7]** | −19.1 | +0.9 [−2.2, 4.3] |
| α ISBI | **+0.041 [0.033, 0.049]** | +0.041 | −0.000 [−0.009, 0.009] |
| β ISBI | **+0.042 [0.033, 0.053]** | +0.041 | +0.001 [−0.009, 0.013] |
| JSC | +0.013 [−0.001, 0.028] | +0.004 | +0.009 [−0.005, 0.024] |
| cambios de identidad por pista | −0.016 [−0.062, 0.026] | 0 | −0.016 [−0.062, 0.026] |
| fragmentación por pista | −0.054 [−0.117, 0.008] | −0.088 | +0.034 [−0.047, 0.119] |
| partículas seguidas | 0.000 [−0.021, 0.020] | +0.005 | −0.005 [−0.029, 0.017] |
| cobertura | +0.009 [0.000, 0.018] | +0.004 | +0.005 [−0.004, 0.015] |
| cambios de id / 100 cuadros, encuentro cercano en z | +0.20 [−0.95, 1.27] | 0 | ídem |
| cambios de id / 100 cuadros, encuentro separado en z | −0.17 [−0.59, 0.18] | 0 | ídem |

**Por D** (`figuras/tracking_p3/tracking_p3_metricas.csv`, `tracking_p3_diferencias.csv`):

| D (µm²/s) | RMSE z en las pistas, A45 → P3 (nm) | α, A45 → P3 | partículas seguidas, A45 = P3 | GT + tracker, seguidas | cambios de id por pista, A45 / P3 / GT + tracker |
|---|---|---|---|---|---|
| 0.02 | 67.7 → 47.7 (−20.0 [−23.9, −16.3]) | 0.607 → 0.654 (+0.047 [0.038, 0.057]) | 0.672 | 1.0 | 0.10 / 0.09 / 0 |
| 0.2 | 68.6 → 50.2 (−18.4 [−21.7, −15.1]) | 0.565 → 0.599 (+0.035 [0.023, 0.047]) | 0.435 | 0.70 | 0.76 / 0.74 / 0.57 |

**Sensibilidad** (cada modelo con su propio σ, `tracking_p3_sensibilidad_sigma.csv`): A45 da α 0.587, 0.44 cambios de identidad por pista y 0.556 seguidas; P3 da 0.627, 0.40 y 0.561. Las conclusiones no cambian.

## Conclusiones

1. **La mejora de P3 en el tracking es de localización, no de asociación.**
   - Con el mismo enlace, las trayectorias de P3 tienen un RMSE de z unos 19 nm menor (68 → 49 nm, −28 %) y un RMSE 3D 18 nm menor; α ISBI sube 0.041.
   - Con el oráculo de identidad la diferencia es la misma (α +0.041).
   - La componente de asociación es ≈ 0 en todas las métricas, con todos sus IC conteniendo el 0.
2. **No cambia qué se enlaza.** Los cambios de identidad, la fragmentación y la fracción de partículas seguidas (0.553 en los dos) son iguales dentro de los IC. Con σ_lat ≈ 15 nm, la asociación ya la resuelven x, y y el paso. Bajar σ_z de 80 a 63 nm casi no cambia ninguna compuerta.
3. **Los errores de asociación los dominan otros dos factores, no la localización:**
   - **Detecciones perdidas** (recall 0.79): fragmentación ≈ 1.8 por pista, igual con el oráculo. Las partículas seguidas pasan de 0.55 con el tracker a 0.71 con el oráculo.
   - **Encuentros cercanos a D alto:** a D = 0.2, ~20 cambios de identidad por cada 100 cuadros en encuentro con |Δz| < 500 nm, **también con el GT exacto** (19.96 frente a 19.96 con A45). Con pasos de 200 nm entre partículas a < 400 nm, el enlace browniano no puede decidir.
4. **Encuentros separados en z:** es donde se esperaba que P3 ayudara. Los cambios de identidad bajan de 0.92 a 0.75 por cada 100 cuadros, pero el IC incluye el 0 ([−0.59, 0.18]); con este tamaño de muestra no se puede afirmar. El GT exacto da 0.14: el margen está en la localización, pero la de P3 (52 nm) aún no lo aprovecha de forma medible.
5. **Para mejorar el tracking como tal** habría que actuar sobre el recall (umbral, cierre de huecos) o sobre el modelo de movimiento en los encuentros. La precisión axial no es la palanca. Ninguna de esas variantes se probó aquí.

## Verificación

**Reproducción** (2026-11-20, sin tocar los archivos guardados; todo en una carpeta temporal):
- `generar_secuencias_tracking.py` volvió a generar los 12 archivos de datos (secuencias, GT, `muestras.csv` y configuraciones de selección y evaluación, y TIFF, `config.json`, GT y `origen.yaml` de la demo) **idénticos byte a byte**, mismos SHA256 del manifiesto.
- La demo de punta a punta sobre el TIFF regenerado dio detecciones y pistas de P3 y A45 idénticas byte a byte a las guardadas.
- `seleccion analisis` sobre las detecciones guardadas dio todas las tablas y la figura idénticas.
- No se repitió la localización completa de los 70 videos (~11 min de GPU). El determinismo de `infer_p3.inferir` en GPU ya estaba verificado bit a bit (`resultados/modelo_final_p3.md`), y aquí lo confirma la demo, cuyas detecciones son las mismas que las de la secuencia 33 en la evaluación.

- **Tests:**
  - `localizacion/tests/correr_tests.py`: 106/106 (las 93 anteriores y 13 nuevas, `test_tracking_3d`);
  - `tracking/tests/test_tracking.py`: 17/17.
- **Casos cubiertos:**
  - una partícula con movimiento conocido, y la predicción de velocidad constante exacta;
  - varias partículas separadas;
  - cruce en X: browniano intercambia identidades y velocidad constante no; separadas 800 nm en z, el browniano ya no se confunde, salvo con σ_z enorme;
  - compuertas χ² y de velocidad máxima;
  - detección ausente con `max_gap`, y cascada;
  - entradas y salidas: una pista termina y vuelve con otro id;
  - secuencias y cuadros sin detecciones, y `conf_min`;
  - unidades: tamaño de píxel, equivalencia z / lateral según σ, paso desde D;
  - geometría por secuencia y validación;
  - secuencias independientes no mezclan ids;
  - reproducibilidad, también permutando las filas;
  - equivalencia con `enlace.enlazar` en un caso denso con 39 pistas;
  - lectura de TIFF, carpetas, `.npy` y `config.json`;
  - métricas con identidades conocidas.
- **Demo de punta a punta** (`localizacion/datos/tracking_p3/demo/`):
  - entrada: `secuencia_demo.tif` (la secuencia de evaluación 33: 12 partículas, D = 0.2), con su `config.json` (geometría, cámara, dt);
  - comando: `LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py localizacion/datos/tracking_p3/demo/secuencia_demo.tif --modelos p3 a45 --D-um2-s 0.2 --sigma-loc-nm 15.4495 15.7132 71.9885 --movimiento browniano --max-gap 10 --largo-min 8 --r-chi 4.59 --procesos 8 --salida localizacion/datos/tracking_p3/demo/salida` (~7 s en GPU);
  - salida: 442 detecciones y 9 pistas con cada modelo, en `tracks_p3.csv` y `tracks_a45.csv`;
  - el notebook comprueba que esas detecciones son idénticas a las de la evaluación, y que volver a enlazarlas con `tracking_3d` reproduce los `track_id`.

## Limitaciones

- **Solo simulación**, con la geometría del espejo conocida y β = 45° (como A45). Ninguna cifra es una validación experimental.
- **Apariciones y desapariciones:** los emisores, confinados en la célula, casi no salen del FOV ni del rango axial (0.9 % de los puntos; 20 de 386 trayectorias salen del rango z en algún cuadro). Las apariciones y desapariciones vienen sobre todo de detecciones perdidas. No hay parpadeo, fotoblanqueo ni entradas por el borde del FOV; la entrada y salida del FOV solo está probada en los tests.
- **Paso del enlace con el D verdadero** de cada secuencia: hay que resolverlo para datos reales (sección «Uso del D verdadero»).
- **σ global por eje**, sin incertidumbre por detección.
- **Un solo par A45 / P2** (semilla 0), dos valores de D y 50 cuadros por secuencia.
- **Movimiento:** solo difusión browniana; no hay movimiento dirigido. El modo de velocidad constante no se eligió en la selección.
