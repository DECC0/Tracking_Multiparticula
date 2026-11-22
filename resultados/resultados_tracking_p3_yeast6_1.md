# Comprobación externa del tracking 3D en Yeast6_1 (A45 y P3 fijo) (2026-11-20)

**Alcance: comprobación cualitativa y descriptiva. Yeast6_1 no tiene GT,** así que aquí no hay ninguna medida de exactitud ni de mejora. Se aplica a datos experimentales el mismo pipeline de `resultados_tracking_p3.md`: `infer_tracking_p3.py`, con `infer_p3.inferir` sin cambios y el enlace de `tracking_3d.py`, con el mismo tracker y los mismos parámetros para A45 y P3 fijo.

**Distinto de `resultados_tracking_yeast6_1.md`:** aquel usaba la red v2 s1 y su propio pipeline real ↔ reflejo. De ese análisis solo se reutilizan, sin modificarlos:
- la ventana de 96 px;
- la geometría (φ y la línea del espejo);
- el par clásico (real y reflejo), con su z triangulada a β = 45°.

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
$PY figuras/tracking_p3_yeast6_1.py preparar [--tif RUTA]      # TIFF de la ventana + config.json -> localizacion/datos/yeast6_1_p3/
LD_PRELOAD=$LD $PY figuras/tracking_p3_yeast6_1.py localizar   # infer_tracking_p3.py (~13 s en GPU) y re-enlaces de sensibilidad
$PY figuras/tracking_p3_yeast6_1.py analisis                   # -> figuras/tracking_p3_yeast6_1/ y figuras/tracking_interactivo/yeast6_1_*.html
```

## Datos y qué parte del pipeline se aplicó

| | |
|---|---|
| **datos** | `/home/decar/Datos Alex/Yeast6_1_MMStack_Pos0.ome.tif` (fuera del repo; su SHA256 está en `localizacion/datos/yeast6_1_p3/origen.yaml`). Micro-Manager, 100 cuadros a 10 Hz (exposición de 100 ms), dos canales de polarización espejados, **una partícula** con su reflejo. Es una secuencia temporal real |
| **GT** | **No hay.** La referencia es el par clásico (detección clásica y z triangulada con β = 45°): es otra estimación, no GT |
| **ventana** | Canal derecho (x ≥ 840), 96 × 96 px desde (303, 399). Es la ventana de `tracking_yeast6_1.py`, comprobada contra su `media_ventana.npy` |
| **cámara** | Medida (`resultados_psf_real.md`): 0.45 e⁻/ADU, offset 97.75 ADU, ruido de lectura 2.9 ADU |
| **geometría** | β = 45°, el de A45 (en los datos se midió 38–45°); φ = −169.9°, del par clásico; línea del espejo en el borde de la franja, en (79.1, 53.3) px de la ventana. **La línea es un supuesto:** `resultados_calibracion_pupila.md` la mueve 1.52 µm |
| **aplicado** | **El pipeline completo de inferencia** (A45 → P2 + detector clásico → P3 fijo) **y el tracker.** Todos los insumos físicos existen, así que no hubo que recortar el pipeline |
| **enlace** | Los parámetros elegidos en simulación: browniano, `max_gap` 10, `largo_min` 8, r_χ 4.59, σ = (15.4, 15.7, 72.0) nm. Para D se tomó 0.08 µm²/s, el D₃D del par clásico (`resultados_tracking_yeast6_1.md`), es decir paso = 126 nm. **Sensibilidad** (solo se vuelve a enlazar): D = 0.02 y 0.2, y σ_xy = 100 nm |
| **sin GT en la inferencia** | La inferencia solo lee el TIFF y su `config.json`. El par clásico entra únicamente en `analisis` |

**Fuera del dominio de entrenamiento** (`resultados_psf_real.md`):
- la PSF real tiene un núcleo de dos lóbulos que depende de la polarización y que el modelo no tiene;
- hay ~35 000–68 000 fotones, frente a un rango de entrenamiento de 1 000–30 000;
- el fondo es de 2.3 e⁻/px, frente a 5–40 en entrenamiento.

## Resultados (configuración principal; `figuras/tracking_p3_yeast6_1/`)

![](../figuras/tracking_p3_yeast6_1/fig_tracking_p3_yeast6_1.png)

| | A45 + tracking | P3 fijo + tracking |
|---|---|---|
| detecciones por cuadro (una partícula) | 8.5 | 8.5 |
| fracción a ≤ 3 px del real clásico / del reflejo clásico / en otro lugar | 14 % / 3 % / 82 % | 15 % / 4 % / 81 % |
| cuadros con alguna detección sobre el real | 91 % | 91 % |
| pistas (≥ 8 detecciones) | 35 | 36 |
| largo medio / mediano / máximo (puntos) | 19.4 / 15 / 69 | 18.9 / 16.5 / 51 |
| duración media de las pistas | 4.7 s | 4.6 s |
| pista principal (la más larga): cobertura de los 100 cuadros | 69 % | 51 % |
| ídem: puntos sobre el real clásico | 65 % | 61 % |
| ídem: rms de Δz / de la segunda diferencia de z | 185 / 325 nm | 190 / 337 nm |
| ídem: saltos en z / en xy (> 3σ robusta) | 2 / 3 | 0 / 2 |
| ídem: D por MSD, 3D / lateral / z (µm²/s) | 0.072 / 0.100 / 0.015 | 0.074 / 0.104 / 0.015 |
| z − z del par clásico, solo en los puntos sobre el real | −823 ± 323 nm (n = 45), r = −0.44 | −626 ± 213 nm (n = 31), r = −0.47 |

**P3 frente a A45, detección por detección** (mismo cuadro y misma posición lateral; no depende del enlace):
- **En todas las detecciones:** 815 pares (el 96 % de las de A45). En 720 (88 %) P3 deja z exactamente igual; el rms de Δz es 24 nm y 13 cambian más de 100 nm.
- **Sobre el real clásico:** 106 pares. 81 quedan iguales, el rms de Δz es 33 nm y 4 cambian más de 100 nm. De esos 4, 3 quedan más cerca de la z triangulada clásica (en las pistas principales, 5 de 5).

**Sensibilidad del enlace** (`tracking_p3_yeast6_1_descriptivo.csv`). Con D = 0.02, 0.08 o 0.2 µm²/s y σ_xy de 15 o 100 nm:
- salen de 28 a 38 pistas;
- la pista principal tiene de 39 a 78 puntos, y del 33 al 68 % sobre el real;
- su D_z va de −0.007 a 0.175 µm²/s.

## Interpretación (prudente)

**Lo que sí muestra:**
- **El pipeline completo corre en datos experimentales** sin GT ni tablas precalculadas: una secuencia TIFF con su `config.json` da pistas 3D con identificadores persistentes y metadatos reproducibles.
- **El tracker sigue la partícula real** en la mayor parte del video, en una pista larga (51–69 cuadros), además de los fragmentos.
- **A45, y por lo tanto P3, está fuera de su dominio en estos datos.** El 82 % de las detecciones no está ni sobre el real ni sobre el reflejo, sino en el halo y los anillos de la PSF real y en la autofluorescencia de la célula. Por eso aparecen 35 pistas para una sola partícula. Es coherente con las diferencias de PSF, fotones y fondo frente a la simulación.
- **P3 casi no cambia z en estos datos:** el 88 % de las detecciones queda idéntico y sobre el real el rms de Δz es 33 nm. Sus pocos cambios grandes suelen acercar z a la triangulación clásica (3 de 4 sobre el real).

**Lo que no muestra:**
- **Ninguna mejora de exactitud de P3 ni del tracking:** no hay GT.
- **La cercanía de P3 a la triangulación clásica no es una validación independiente.** P3 y la triangulación usan la misma información, la posición del reflejo y la geometría supuesta. Además, la línea del espejo es un supuesto que desplaza la z triangulada en una cantidad comparable a las diferencias observadas.
- **La z absoluta no es fiable:** la z de la red sobre el real queda 0.6–0.8 µm por debajo de la triangulada y **anticorrelacionada** con ella (r ≈ −0.45). Con estos datos no se puede decidir si es la PSF fuera de dominio, el signo del lado de los anillos (`anillos_hacia_objetivo`, aún sin confirmar), la línea del espejo supuesta o una combinación.
- **El D por MSD no es interpretable:** depende de los parámetros del enlace (D_z de −0.007 a 0.175 µm²/s), porque la pista principal mezcla el real con detecciones espurias.

**Qué haría falta para una evaluación cuantitativa:**
- un bead z-stack con el mismo montaje, para calibrar la PSF, `anillos_hacia_objetivo`, β y la línea (`resultados_calibracion_espejo.md`);
- datos con referencia conocida;
- y probablemente una red adaptada a la PSF real (por ejemplo, la supresión de anillos que usaba `tracking_yeast6_1.py`). Nada de eso se hizo aquí.
