# ¿Por qué A45 da varias detecciones alrededor de la única partícula de Yeast6_1? (2026-11-22)

**Pregunta:** con la misma PSF esférica del proyecto, ¿por qué A45 da 2–4 detecciones alrededor de una sola partícula en los cuadros 60–80 de Yeast6_1? ¿Aparecen antes o después del postproc? ¿Pasan también con imágenes generadas con la misma configuración exacta? ¿Se corrigen sin cambiar la PSF?

**Alcance:** solo inferencia. Sin entrenar, sin tocar la PSF, P3, los checkpoints ni resultados anteriores. Yeast6_1 no tiene GT.

```bash
LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 ~/miniforge3/envs/tesis/bin/python figuras/diagnostico_multideteccion_yeast6_1.py   # ~4 min GPU
```

## 1. Procedencia de Yeast6_1

| | Yeast6_1 | datos de entrenamiento de A45 |
|---|---|---|
| origen | **Adquisición de microscopio**, `/home/decar/Datos Alex/Yeast6_1_MMStack_Pos0.ome.tif` (SHA256 en `localizacion/datos/yeast6_1_p3/origen.yaml`): Micro-Manager 2.0.1, cámara Hamamatsu C11440-22C (ORCA-Flash4.0), usuario «SPIM», 2026-02-04, 100 cuadros de 900 × 1696 px a 100 ms, ROI 204-536-1696-900 | `simulador_nuevo.generar_video`, con `configs/celula_b45fijo.yaml` |
| relación con el simulador | **Ninguna en la generación.** Ninguna implementación de nuestra PSF produjo estas imágenes. El `config.json` junto a la ventana lo escribió `tracking_p3_yeast6_1.py preparar`, copiando la config de datos de A45 con la cámara medida y la geometría supuesta: es un descriptor para la inferencia, no el generador | — |
| PSF | La de la óptica real. El simulador modela su diseño (máscara esférica), pero nada garantiza que el objeto sea una fuente puntual isótropa | escalar esférica, a40 = 1.5π, `anillos_hacia_objetivo` True, recorte de pupila del real y del reflejo |
| canales | Dos canales de polarización en las dos mitades del chip; se usa el derecho (x ≥ 840), ventana de 96 px | un canal, sin polarización |
| cámara | Medida: 0.45 e⁻/ADU, offset 97.75, ruido de lectura 2.9 ADU | 0.46, 99, 3.26 ADU |
| geometría | β = 45 (el de A45; medido 38–45°), φ = −169.9° (del par clásico), línea del espejo **supuesta** en el borde de la franja | β = 45 fijo; línea y célula por muestra |
| normalización | La misma (`robusta`: (e⁻ − mediana) / 1.4826 MAD), más el canal de distancia a la línea supuesta | la misma |
| fotones / fondo | ~15 000 (ajuste, cuadros 60–80), 35 000–68 000 (cuadros 0–29); fondo de 2.3 e⁻/px lejos y 7–17 junto a la célula | 1 000–30 000; 5–40 e⁻/px |

## 2. Diagnóstico de la localización (cuadros 60–80)

![](../figuras/diagnostico_multideteccion_yeast6_1/fig_volumen_60_80.png)

**a) Las detecciones extra ya están en la salida de la red, antes del postproc.**
- En 18 de 21 cuadros hay 2–4 detecciones a ≤ 6 px de la partícula: 3 cuadros con 1, 8 con 2, 5 con 3 y 5 con 4.
- Entre pares de detecciones vecinas (53 pares), la separación mediana es de 4.9 px, y |Δz| tiene una mediana de 336 nm, con algunos pares > 2 µm.
- El volumen V de A45 cae a **0** entre ellas: la mediana del cociente valle / pico menor es 0.
- Son manchas separadas de la red, cada una sobre una mancha compacta de la imagen, no una mancha partida por la supresión de máximos.

**b) Con la misma configuración exacta, A45 da una detección por emisor** (`gemelo_detecciones.csv`).
- **Montaje:**
  - un emisor y su reflejo renderizados como `generar_video` (`Espejo.reflejar`, `PSFRecortada.colocar` con el recorte del real y del reflejo, fondo uniforme, `aplicar_camara`);
  - la config de datos de A45, con la cámara y la geometría de la ventana de Yeast6_1, en la posición de la partícula (24, 44) px;
  - 5 000 / 15 000 / 40 000 fotones × fondo de 2.3 / 7 / 15 e⁻/px × z de −2 a +2 µm × las dos convenciones de `anillos_hacia_objetivo`, con 10 realizaciones (900 imágenes).
- **Resultado:** la media es de **1.00 detecciones a ≤ 6 px del emisor en todas las celdas**. Más de una aparece en el 0–2 % de las imágenes y ninguna en el 0 %, sin detecciones sobre el reflejo.
- **Con la convención de A45**, la z se recupera (−1986, −997, 4, 997 y 2008 nm para −2, −1, 0, +1 y +2 µm).
- **Con la otra convención**, sigue habiendo **una** detección, pero con la z **reflejada** (+2010 nm para −2 µm).

**c) El fondo, el ruido y la cámara reales tampoco la producen** (`hibrido_detecciones.csv`).
- **Montaje:** un emisor del modelo de A45 (15 000 fotones), sumado en fotones con ruido de Poisson a los cuadros 60–80 **reales**, en 3 puntos de la célula a 12–16 px de la partícula.
- **Resultado:** **1.00 detecciones en el 100 %** de los 189 casos (3 puntos × 3 z × 21 cuadros), con la z recuperada a ≤ 20 nm.

**d) Lo que no la corrige** (`yeast_sensibilidad.csv`, detecciones a ≤ 6 px de la partícula real):

| cambio (sin tocar la PSF) | detecciones por cuadro | cuadros con > 1 |
|---|---|---|
| referencia (radio de supresión 3 voxeles = 0.75 px) | 2.57 | 86 % |
| radio de supresión 8 / 12 voxeles (2 / 3 px) | 2.52 / 2.48 | 86 % / 86 % |
| línea del espejo corrida −15 / +15 px (canal de distancia) | 2.14 / 2.76 | 81 % / 95 % |
| recorte de 64 / 128 px (cambia la mediana y el MAD) | 2.71 / 2.29 | 95 % / 71 % |

**e) La entrada normalizada está en rango:** el pico normalizado de la partícula es de 24 (σ robusta = 4 e⁻), frente a 15–112 en el gemelo.

**Conclusión del diagnóstico:**
- La configuración de entrada no causa la multiplicidad: postproc, normalización, canal de distancia, recorte, cámara, fondo real, fotones fuera del rango de entrenamiento y convención de z quedan descartados uno por uno.
- **Lo único que distingue a Yeast6_1 del gemelo es la imagen de la partícula misma:** varias manchas compactas a ~5 px, que A45 interpreta como varios emisores. Con la PSF esférica del proyecto, un emisor puntual isótropo nunca produce esa imagen (`resultados_psf_esferica_yeast6_1.md`: fracción no axisimétrica de 0.13–0.23 frente a ≤ 0.044).
- **Qué la produce no se puede decidir con estos datos.** Hay dos explicaciones compatibles:
  1. **El objeto no es un único emisor puntual isótropo:** un agregado o una estructura con varias fuentes a ~400–500 nm, o un dipolo con orientación definida. En ese caso la PSF puede ser la del proyecto y **A45 se comporta como fue entrenada**: ve varias fuentes compactas.
  2. **La óptica real se aparta de la implementación** en algo no axisimétrico.
- La rotación de los lóbulos del **reflejo** entre los dos canales de polarización (`resultados_psf_real.md`) pesa a favor de un efecto de polarización / dipolo (del objeto o de la óptica) más que de varios objetos. No es concluyente.

## 3. Qué afirmaciones anteriores eran interpretaciones no establecidas

| informe | afirmación | qué se sabe |
|---|---|---|
| `resultados_diagnostico_lobulo_yeast6_1.md` | «la PSF real se fragmenta», «es un patrón propio del canal derecho, no un segundo emisor», causa: diferencia de PSF | **Medido:** la imagen de la partícula se fragmenta y A45 da manchas separadas. **No establecido:** que sea una propiedad de la PSF y no del objeto |
| `resultados_psf_esferica_yeast6_1.md` | «es una limitación del modelo óptico» | **Medido:** el modelo de imagen (un emisor puntual isótropo con la PSF esférica) no reproduce esta imagen. Atribuirlo a la óptica supone que el objeto es una fuente puntual, lo que no está demostrado |
| `resultados_tracking_p3_yeast6_1.md`, `resultados_tracking_single.md` y mi respuesta anterior | A45 «fuera de dominio» por PSF, fotones y fondo | **Fotones y fondo quedan descartados como causa de la multiplicidad** (gemelo con 40 000 fotones y 2.3 e⁻/px: 1.00 detecciones). Lo de la «PSF fuera de dominio» queda reemplazado por: la **imagen** de la partícula no es la de un emisor puntual del modelo |
| ídem | la z de la red es «extrapolación fuera de dominio» | **Abierto.** El gemelo muestra que con la otra convención de `anillos_hacia_objetivo` A45 devuelve la z reflejada (−z). Mientras el signo físico no se fije, la z de la red en datos reales no es interpretable, y además la estructura de la imagen la afecta |

## 4. ¿Tiene sentido entrenar una variante de A45 (single / multi)?

**No por ahora.**
- **A45 ya hace lo correcto con todo lo que el simulador puede generar,** con una o varias partículas:
  - exactamente una detección por emisor aislado (gemelo, 900 imágenes; híbrido sobre fondo real, 189 casos);
  - en las simulaciones de una partícula, recall 0.91–0.93 y precisión 0.93 por cuadro, con ~0.2 duplicados por 100 cuadros (`resultados_tracking_single.md`);
  - con varias partículas, el multi evaluado en `resultados_tracking_p3.md`.
- **Más escenas single con la misma PSF no cambian lo que la red ve en Yeast6_1:** el problema es una imagen que el generador no produce.
- **Si el objeto tiene varias fuentes, separarlas es la conducta para la que A45 se entrenó.** Lo que falta es decidir, al nivel del tracking, que se sigue un **objeto**. Eso no requiere entrenar.

**Lo que se puede hacer sin cambiar la PSF ni entrenar** (no implementado; requiere aprobación):
- **Modo «objeto» en el tracking single:** agrupar las detecciones a ≤ R (p. ej. 6–8 px) de la posición elegida y reportar su centroide ponderado por la confianza, o el centroide de la imagen sembrado ahí. La asociación del single ya sigue al objeto; esto define la posición del objeto en vez de la de una de sus manchas.
- **Prueba que decide entre las dos explicaciones:** bead z-stack (emisores puntuales isótropos) en el mismo montaje y canal.
  - Si A45 da una detección por bead, la óptica está bien modelada y la estructura de Yeast6_1 es del objeto.
  - Si da varias, la óptica se aparta de la implementación.
  - Además fija el signo de `anillos_hacia_objetivo`, del que depende el signo de la z de la red.

## Archivos

`figuras/diagnostico_multideteccion_yeast6_1.py` → `figuras/diagnostico_multideteccion_yeast6_1/`:
- `fig_volumen_60_80.png`, `fig_gemelo.png`;
- `yeast_detecciones_60_80.csv`, `yeast_pares_valle.csv`, `gemelo_detecciones.csv`, `gemelo_entrada.csv`, `yeast_entrada.csv`, `hibrido_detecciones.csv`, `yeast_sensibilidad.csv`.
