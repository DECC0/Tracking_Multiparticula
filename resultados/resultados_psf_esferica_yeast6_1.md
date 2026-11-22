# ¿Explica el modelo esférico del simulador la PSF de Yeast6_1? (2026-11-22)

> **Nota (2026-11-22):** `resultados_multideteccion_yeast6_1.md` revisa la interpretación de este informe. Yeast6_1 es una adquisición de microscopio, no una simulación. Con la misma configuración exacta (PSF de A45, cámara y geometría de Yeast6_1, y también sobre su fondo real), A45 da una sola detección por emisor. La multiplicidad viene de la **imagen de la partícula**. Que eso sea una propiedad de la PSF óptica (y no del objeto, p. ej. varias fuentes o un dipolo orientado) **no está establecido**. Donde aquí se dice «PSF real» o «limitación del modelo óptico», léase «imagen de la partícula no reproducida por el modelo de emisor puntual con la PSF esférica».

**Pregunta:** ¿puede el **mismo** modelo de pupila esférica del simulador (`simulador_nuevo`), con parámetros físicos adecuados, reproducir el núcleo de la PSF experimental de Yeast6_1? Interesan en particular los cuadros 60–80, donde A45 detecta 2–3 «emisores» sobre una sola partícula (`resultados_diagnostico_lobulo_yeast6_1.md`). Si no puede, ¿el problema es de parámetros, de convenciones o de una limitación del modelo óptico?

**Alcance:**
- solo implementaciones y resultados existentes (`sim.PSFRecortada`, `sim.Config`, `resultados_calibracion_pupila.md`, `resultados_suma_canales.md`, `resultados_psf_real.md`);
- ni una PSF nueva, ni un entrenamiento, ni una calibración nueva; P3 no se toca;
- Yeast6_1 no tiene GT.

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/psf_esferica_yeast6_1.py      # ~5 min, CPU -> figuras/psf_esferica_yeast6_1/
```

## Respuesta

**Es una limitación del modelo óptico, no de parámetros ni de convenciones.** La estructura del núcleo de Yeast6_1 (núcleo alargado hasta el cuadro ~66; 2–3 manchas compactas fuera del centro desde el 68) es **no axisimétrica**:
- **Datos:** entre el 13 y el 23 % de la señal, corregido por ruido.
- **Modelo del simulador:** a lo sumo el 4.4 %, en cualquier z y con cualquiera de los cuatro juegos de parámetros probados. Su única fuente de asimetría es el recorte de la pupila por el espejo.

Ninguna amplitud esférica, ninguna z y ninguna de las dos convenciones de `anillos_hacia_objetivo` lo cambia: con recorte o sin él, la fase esférica es axisimétrica. Los parámetros importan para los anillos (radio y lado del foco), pero no pueden crear manchas fuera del centro.

**Lo que ya decían los resultados anteriores, con otros métodos:**
- **Calibración** (`resultados_calibracion_pupila.md`): ningún ajuste de esta pupila baja de ~40 % de residuo relativo, ni siquiera con astigmatismo y coma.
- **Suma de canales** (`resultados_suma_canales.md`): incluso la suma de los dos canales de polarización tiene un núcleo asimétrico y anillos excéntricos, con un residuo ≥ 35 %.
- **Origen** (`resultados_psf_real.md`): los lóbulos dependen de la polarización (en el reflejo giran ~90° entre canales). Eso no lo produce una aberración del camino común (esférica, astigmatismo o coma iguales para los dos canales).

**Corrección de afirmaciones mías anteriores:**
- **El juego de A45:** `resultados_diagnostico_lobulo_yeast6_1.md` y el docstring de `figuras/diagnostico_lobulo_yeast6_1.py` decían que A45 se entrenó con `anillos_hacia_objetivo = False`. **Es `True`** (variante cerca), con el recorte de pupila del real y del reflejo activado. La comparación de la figura `fig_lobulo_psf.png` mostraba las dos convenciones pero sin el recorte. Aquí se rehace con el modelo exacto de A45.
- **La «PSF nueva»:** allí se decía que reproducir la PSF fragmentada «sería una variante nueva de PSF». Lo correcto es que el modelo existente, con sus parámetros, no la produce (abajo). Qué término físico faltaría es una pregunta abierta, no una conclusión.

## 1. Parámetros esféricos con los que se entrenó A45

Del `config.yaml` de `hypatia_celula45fijo_b45_cerca_s0` y los valores por defecto de `simulador_nuevo.Config`:

| parámetro | valor |
|---|---|
| máscara | `esferica` (fase a40·Z4⁰, normalizada a valor máximo 1 en el disco) |
| `amp_esferica` | 4.7124 rad = **1.5π** (fijo; `psf_amp_esferica_rango: null`) |
| `anillos_hacia_objetivo` | **True** (variante cerca): q = **+z**, signo_q = +1, máscara de recorte tomada en −f |
| NA, n, λ | 1.1, 1.333, 530 nm |
| píxel | 98.48 nm (6.5 µm / 66×) |
| `blur_extra_px`, `integrar_pixel` | 0.6 px, True |
| `recorte_pupila_real` / `recorte_pupila_reflejo` | True / True (pasa el 95.4 % de la pupila a β = 45°) |
| β | 45° fijo |
| rango de z de la red | ±2.5 µm (banco de −7.6 a +3.0 µm para los reflejos) |

En este análisis la orientación del espejo es la de la ventana de Yeast6_1 (φ = −169.9°).

## 2. Calibración de pupila existente

Resumen de `resultados_calibracion_pupila.md`: un ajuste de máxima verosimilitud, por cuadro y con la geometría del espejo, del real y del reflejo juntos en los cuadros pares (los impares validan).

| juego | a40 | variante | β | z del real | log L frente al mejor | nota |
|---|---|---|---|---|---|---|
| A45 (entrenamiento) | −4.71 | cerca | 45° | — | — | no es un mínimo del ajuste |
| `cal_cerca`, sección 7 (mínimo 9) | −4.11 | cerca | 50° (borde) | +1.4 µm | −21 776 | el mejor de cerca; reflectividad 0.85 sin pedirla |
| `cal_cerca2` (mínimos 11–14) | −6.42 | cerca | 47.9° | −1.2 µm | −31 127 | 11 de 18 arranques |
| `cal_lejos` (mínimo 0) | +3.59 | lejos | 50° (borde) | +6.1 µm | 0 | gana sin restricciones, pero con un reflejo del 9 % de los fotones del real (fuera de la fotometría) |

**Conclusiones de la calibración:**
- con los cinco Zernike ningún ajuste baja de ~40 % de residuo relativo;
- el signo (`anillos_hacia_objetivo`) no queda decidido por Yeast6_1 solo; con la reflectividad en el rango fotométrico, gana cerca;
- se recomendó no agregar astigmatismo ni coma todavía.

## 3. Cómo cambian los anillos y los máximos con z y con a40

![](../figuras/psf_esferica_yeast6_1/fig_galeria_psf.png)

PSF del real con recorte, exactamente como la dibuja `generar_video`, de z = −2.5 a +2.5 µm.

- **A45 (a40 = −4.71, cerca):**
  - de −2.5 a −2.0 µm, un núcleo ancho y anillos débiles;
  - de −1.5 a −0.5 µm, un anillo brillante a 4–5 px que concentra mucha energía;
  - de 0 a +2 µm, un núcleo compacto con anillos tenues;
  - a +2.5 µm, el anillo se rompe en arcos arriba y abajo. Es la única asimetría visible, y la produce el recorte.
- **cal_cerca (−4.11):** el mismo patrón corrido ~0.5 µm.
- **cal_cerca2 (−6.42):** anillos más numerosos y estrechos en casi todo el rango.
- **cal_lejos (+3.59):** aproximadamente el espejo en z de cerca (núcleo ancho a z > 0, anillo brillante cerca de z = 0).

**En todos los casos hay un único máximo central y anillos concéntricos.** Cambiar a40 o z mueve el radio, el brillo y el lado del foco de los anillos, pero nunca produce varias manchas compactas fuera del centro.

## 4. Convención de z y `anillos_hacia_objetivo` (verificada en el código)

`convencion.csv`; `PSFRecortada` recorta 40 × 40 con el centro en el píxel 20.

| z | sin recorte: True(z) − False(−z) | con recorte: True(z) − False(−z) | ídem, con la imagen invertida r → −r |
|---|---|---|---|
| −1.5 µm | 0 | 4.4 % del pico | 0.3 % |
| −0.5 µm | 0 | 3.4 % | 0.9 % |
| +0.8 µm | 0 | 15.6 % | 0.7 % |
| +2.0 µm | 0 | 6.0 % | 0.8 % |

- **Sin recorte**, cambiar la convención es exactamente z → −z: la PSF esférica es axisimétrica.
- **Con recorte**, además se invierte la imagen, como documenta `mascara_recorte`: la máscara se toma en −f. La diferencia residual (< 1 % del pico) es la discretización de la máscara.
- **La convención está implementada de forma consistente.** Su única consecuencia visible es en qué lado del foco aparece el anillo brillante y de qué lado cae la sombra débil del recorte. Ninguna de las dos convenciones genera manchas múltiples.
- **El signo físico sigue abierto:** el bead z-stack lo decidirá (CLAUDE.md, `resultados_calibracion_espejo.md`).

## 5. Ajuste por cuadro frente a la mejor PSF axisimétrica posible

![](../figuras/psf_esferica_yeast6_1/fig_ajustes_60_80.png)

**Método.** Por cuadro, en un disco de 10 px alrededor del real del par clásico:
- **Ajuste:** N·psf(z; x, y) + fondo, con N, el fondo, x e y libres, por mínimos cuadrados ponderados. Se hace en una rejilla de z (−3 a +3 µm, cada 100 nm) para cada juego de parámetros.
- **Residuo relativo:** R = |d − m| / |d − fondo|.
- **Cota independiente del modelo:** el residuo de la **media azimutal del propio cuadro** (con el centro optimizado), que es la mejor PSF axisimétrica posible. Ninguna pupila esférica sin recorte, con cualquier a40, z o convención, puede bajar de ella.
- **Fracción no axisimétrica de la señal:** (|d − media azimutal|² − ruido esperado) / |d − fondo|².

**Validación del estimador** (`validacion_asimetria.csv`), con imágenes simuladas con ruido (Poisson + lectura) del modelo de A45, con los fotones y el fondo típicos de los cuadros 60–80 (N = 15 400, fondo de 6.9 e⁻/px):
- da de 0.003 a 0.035, con percentil 90 ≤ 0.041;
- sin ruido, de 0.005 a 0.022;
- la corrección por ruido funciona, con un sesgo de ≤ 0.015.

![](../figuras/psf_esferica_yeast6_1/fig_residuo_z_asimetria.png)

`resumen.csv`, medianas por tramo:

| cuadros | 0–59 | 60–67 | 68–80 | 81–99 |
|---|---|---|---|---|
| **fracción no axisimétrica del dato** (corregida por ruido) | 0.18 | 0.13 | **0.23** | 0.17 |
| ídem, máximo del modelo en todas las z (4 juegos, sin ruido) | 0.044 | 0.044 | 0.044 | 0.044 |
| R de la mejor PSF axisimétrica posible (cota) | 0.47 | 0.44 | 0.55 | 0.52 |
| R con el modelo A45 (mejor z) | 0.50 | 0.47 | 0.51 | 0.48 |
| R con cal_cerca | 0.49 | 0.46 | 0.53 | 0.51 |
| R con cal_cerca2 | 0.50 | 0.48 | 0.54 | 0.51 |
| R con cal_lejos | 0.45 | 0.44 | 0.54 | 0.49 |
| z del mejor ajuste: A45 / cal_cerca / cal_cerca2 / cal_lejos | +2.3 / +1.6 / +2.3 / −1.7 µm | +2.5 / +1.5 / +2.4 / −1.7 | +2.3 / +2.3 / −1.1 / −1.2 | +2.3 / +2.3 / −1.1 / −1.2 |
| z triangulada clásica (β = 45°, línea supuesta; no es GT) | −1.04 µm | −0.93 | −0.55 | −0.56 |

**Lectura:**
- **Los cuatro juegos llegan a la cota axisimétrica, pero no bajan de ella:** sus diferencias de R son de ±0.05. Mejores parámetros esféricos no pueden mejorar mucho el ajuste, porque lo que queda (R ≈ 0.45–0.55) es la parte no axisimétrica del dato.
- **En los cuadros 68–80 la asimetría es máxima** (0.23, cinco veces lo que puede dar el modelo): son los cuadros de las manchas múltiples. En el montaje, los mejores ajustes son un núcleo central con anillos, mientras el dato tiene dos o tres manchas.
- **La z que mejor ajusta la forma no está bien determinada:**
  - salta entre niveles discretos (+2.8, +1.6, +0.3 y −1.7 µm) según qué anillo del modelo coincide con la estructura del dato;
  - a veces cae en el borde de la rejilla (−3 o +3 µm);
  - no se correlaciona con la z triangulada (r = 0.08, 0.00, −0.32 y 0.39 para los cuatro juegos).
  
  Con esta forma de PSF, el modelo esférico no puede dar una z por cuadro confiable.
- **Con el modelo con el que se entrenó** (juego A45), la forma de estos cuadros se ajusta mejor con z ≈ +2.3 a +2.7 µm, en el borde del rango de la red. A45 da en cambio ≈ −1.7 µm. **La z de la red en Yeast6_1 no es la de su propio modelo de entrenamiento**: es una extrapolación fuera de dominio, coherente con la inconsistencia de z reportada en `resultados_tracking_single.md`.

## 6. Diagnóstico

| hipótesis | veredicto | por qué |
|---|---|---|
| **parámetros físicos** (a40, β, z) | **no explican la estructura** | cambian los anillos y el lado del foco, pero ningún valor produce manchas fuera del centro; los cuatro juegos (entrenamiento y calibrados) quedan en la cota axisimétrica. Sí explican diferencias de escala de los anillos: la calibración prefiere a40 ≈ −4.1 a la de entrenamiento (−4.71) en cerca |
| **convenciones** (z, `anillos_hacia_objetivo`, recorte) | **implementadas de forma consistente; el signo físico sigue abierto** | cambiar la convención es z → −z (más la inversión de la imagen con recorte), con diferencias ≤ 1 %; no crea ni quita manchas. Qué signo es el físico no lo decide Yeast6_1 (la calibración depende de la reflectividad) |
| **limitación del modelo óptico** | **sí** | 13–23 % de señal no axisimétrica frente a ≤ 4.4 % posible. Con los cinco Zernike la calibración tampoco baja de ~40 %, y en el reflejo los lóbulos giran ~90° entre canales de polarización: ningún término de fase escalar del camino común lo produce |

**Qué falta en el modelo:** con estos datos solo se puede decir qué **no** es: ni la esférica, ni β, ni z, ni el signo, ni (según la calibración) astigmatismo o coma comunes. La dependencia con la polarización apunta a efectos **vectoriales o de dipolo** (orientación del emisor, PSF vectorial a NA 1.1 con un analizador de polarización por canal), que la pupila escalar del simulador no representa. Es una hipótesis, no una conclusión.

## 7. Prueba discriminante propuesta (no ejecutada)

**Bead z-stack del mismo montaje, en los dos canales** (ya propuesto en `resultados_calibracion_espejo.md`). Las bolitas fluorescentes emiten con dipolos de orientación aleatoria, así que su PSF promedia la orientación.

**Resultados posibles:**
- **Si la PSF del bead es axisimétrica y la reproduce el modelo esférico** (con a40, signo y β calibrados en z conocida): la óptica está bien modelada, y las manchas múltiples de Yeast6_1 vienen del emisor (orientación fija o lenta del dipolo, polarización). Habría que tratarlas como una propiedad de la muestra (p. ej. sumando canales, o con un modelo de dipolo, con aprobación), no recalibrando la esférica.
- **Si el bead también se fragmenta:** es una aberración óptica no axisimétrica (posiblemente dependiente de la polarización). Habría que medir la pupila con más términos.
- **En los dos casos,** el stack fija el signo de `anillos_hacia_objetivo`, la amplitud y β con z conocida, que hoy Yeast6_1 no puede fijar.

**Mientras tanto** (de `resultados_diagnostico_lobulo_yeast6_1.md`):
- la asociación del modo single es usable;
- la posición lateral de la red en Yeast6_1 tiene un error sistemático por la fragmentación;
- la z de la red no es utilizable;
- la z triangulada vale solo como z relativa y provisional.

## Archivos

`figuras/psf_esferica_yeast6_1.py` → `figuras/psf_esferica_yeast6_1/`:
- `fig_galeria_psf.png`, `fig_ajustes_60_80.png`, `fig_residuo_z_asimetria.png`;
- `ajuste_por_cuadro.csv`, `resumen.csv`, `asimetria_modelo.csv`, `validacion_asimetria.csv`, `convencion.csv`.
