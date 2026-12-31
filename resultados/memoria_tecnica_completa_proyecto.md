# Memoria técnica completa del proyecto de grado

**Localización 3D y seguimiento de partículas fluorescentes con PSF de aberración esférica y espejo inclinado a 45°: simulador físico, red de localización (A45), detección de reflejos (P2), corrección *physics-informed* (P3) y tracking 3D**

*Versión del 2026-11-24, revisada tras la revisión metodológica (`resultados/revision_metodologica_final.md`). Rama `experimento/physics-informed`. Documento de trabajo para los capítulos de metodología, implementación, resultados, discusión y conclusiones de la tesis.*

---

## Cómo leer esta memoria

**Fuentes.**

- **Base:** el código del repositorio, las configuraciones, los `config.yaml` de cada corrida (incluidos en sus checkpoints), los informes de `resultados/`, las tablas de `figuras/`, los notebooks y el historial de git.
- **Cifras:** las que no vienen de un informe se leyeron del código o de una tabla guardada, y se indica cuál. Las **únicas cifras nuevas** son las de los dos controles de la revisión metodológica (control A, P3 fijo sin luz de reflejo; control B, los mismos emisores), calculadas solo con inferencia y predicciones guardadas (`figuras/revision_controles.py`, `figuras/revision/`). Llevan la etiqueta **[rev]**.
- **Comprobación:** el notebook `notebooks/visualizacion_modelo_physics_informed.ipynb` contrasta automáticamente con las tablas las cifras principales (sección 18 del notebook: 87 de 87 verificaciones OK, incluidas las 6 de los controles de la revisión, sección 17).

**Etiquetas de cada resultado:**

| etiqueta | significado |
|---|---|
| **[conf]** | confirmatorio: un conjunto de evaluación independiente con protocolo fijado antes de mirar el resultado |
| **[expl]** | exploratorio: hecho después de una evaluación o sobre sus mismos datos; describe, no confirma |
| **[val]** | sobre el conjunto de **validación** que se usó para elegir hiperparámetros o checkpoints (λ y época de P3.0, épocas de A45 / P2): es un resultado de desarrollo, **no** una confirmación independiente |
| **[desc]** | descriptivo, sobre datos experimentales sin ground truth (Yeast6_1) |
| **[rev]** | análisis complementario de la revisión metodológica, posterior a las evaluaciones; no reemplaza ninguna métrica original |

**Convenciones** (README, «Convención de z»; `geometria_espejo.py`):

- **Ejes:** $+z$ apunta **hacia el objetivo** y $z = 0$ es el plano focal.
- **Ángulo del espejo:** $\beta$ se mide desde el **eje óptico**.
- **Píxel:** el píxel (fila $i$, columna $j$) está centrado en $(x = j, y = i)$; el FOV es $[-0.5, W - 0.5) \times [-0.5, H - 0.5)$; 98.485 nm/px.
- **Métricas:** «TP» son los emisores emparejados por la asignación húngara dentro de un cilindro de 150 nm lateral × 300 nm axial (`localizacion/metricas.py`). Los IC son del 95 % por bootstrap pareado: de imágenes en los tests, de secuencias en el tracking.
- **El «RMSE z de los TP» está condicionado por el emparejamiento:** un emisor solo es TP si $|dz| \le 300$ nm, así que esa métrica **excluye por construcción** los errores axiales grandes y **no es** el RMSE global sin restricción. Los errores grandes se reportan aparte («errores gruesos», $|dz| > 300$ nm, con la asociación de dos pasos, que sí los admite). Con esa asociación, el RMSE z sin restricción de A45 en los tests 5 / 6 es de ~210–260 nm, dominado por el ~2 % de errores gruesos (control B, E.4).

**Notación** (para evitar las ambigüedades de versiones anteriores):

| símbolo | significado | no confundir con |
|---|---|---|
| $\rho$ | radio normalizado de la pupila, $\rho = \lvert\mathbf f\rvert\lambda/\mathrm{NA} \in [0, 1]$ | — |
| $\eta$ | reflectividad del espejo (`ratio_reflejo`): fotones del reflejo = $\eta N$ | (antes también se escribía $\rho$) |
| $\operatorname{corr}(e_A, e_{\text{tri}})$ | correlación entre los errores de la red y de la triangulación | (antes $\rho \approx 0$) |
| $D_{\text{dif}}$ | coeficiente de difusión [µm²/s] | **fusión D** (el sistema «A45 + unión + D», un nombre propio) y la **condición D de S45** (S45 sola) |
| $N_{\text{FFT}}$ = 256 | lado de la rejilla de frecuencias de la pupila | el aumento del microscopio (66×, nominal), que no lleva símbolo |
| $T(\mathbf f)$ | transmisión de la pupila por el recorte del espejo, $[\mathbf w\cdot\hat n > 0]$ | — |
| $K_{\text{PSF}}$ = 256 px | lado del recorte de la PSF en el simulador | $K_{P3}$ = 3 planos, el **semiancho** de la ventana axial de P3 (±300 nm) |

## Índice

- A. Historia completa del proyecto
- B. Fundamentos físicos
- C. Implementación del simulador
- D. Los modelos: A45, P2, fusión geométrica, P3 y S45
- E. Experimentos y resultados
- F. Tracking de partículas
- G. Análisis de los errores axiales
- H. Yeast6_1
- I. Desarrollo computacional y reproducibilidad
- J. Discusión científica
- K. Conclusiones y trabajo futuro
- L. Trazabilidad: fuentes, conjuntos y contradicciones resueltas
- Apéndice: glosario

---

## A. Historia completa del proyecto

La cronología sale del historial de git (122 commits, del 2026-09-08 al 2026-11-22) y de las fechas de los informes. Cada etapa sigue el mismo esquema: **problema → idea → alternativas → implementación → experimento → resultado → problemas → decisión**.

```mermaid
timeline
    title Desarrollo del proyecto (2026)
    sep : planteamiento : sim_imagenesPSF con PSF esférica
    oct : fotones y cámara Orca : simulador_nuevo (tests) : primera red de localización : Hypatia
    nov 04-10 : simulador_psf modular : espejo : convención z nueva : célula : recorte de pupila
    nov 12-17 : red A (célula) y diagnósticos : datos reales Yeast6_1 : simulador v2 : tracking base y 3D
    nov 18-20 : A45 (β fijo) : fusión D : P2 : P3.0 y P3 fijo : modelo final : tracking multi
    nov 22 : tracking single : Yeast6_1 diagnósticos : single-object : piloto S45 : errores axiales : congelación
```

### A.1 Planteamiento (septiembre de 2026)

- **Problema.** Seguir en 3D partículas en levaduras con un montaje de un solo plano: una máscara de fase esférica y un espejo junto a la muestra (montaje de una tesis previa del grupo, citado en el docstring del simulador).
- **Idea.** Para desarrollar y validar algoritmos sin un ground truth experimental, construir un **simulador físico** que conozca la posición verdadera de cada emisor.
- **Implementado.** `sim_imagenesPSF.py` (commit `e3246f3`, 2026-09-21), con la PSF esférica por defecto (`709014c`) y checks con figuras.
- **Decisión.** El simulador es el banco de pruebas de todo el proyecto.

### A.2 Simulador óptico (2026-09-21 a 2026-11-04)

**Problema.** Que las imágenes simuladas tuvieran fotones, fondo y ruido realistas y fueran reproducibles.

**Implementado:**

- **calibración de fotones y cámara** (2026-10-06): fotones log-uniformes en [1000, 30 000] y diagnóstico de SNR pico (`ebb8de5`); cámara Orca Flash 4.0, con 0.46 e⁻/ADU, 99 ADU y 3.26 ADU (`f355cdc`);
- **`simulador_nuevo/`** (2026-10-16, `d2a65be`): una reescritura guiada por tests (62 entonces, 114 hoy), con:
  - PSF integrada sobre el área del píxel;
  - desenfoque de movimiento opcional;
  - flujos aleatorios independientes por video y por componente (`SeedSequence(seed, spawn_key=(video_id, i))`): una muestra se puede regenerar sola, y cambiar el ruido no cambia las trayectorias;
  - `Config` validada y serializable;
- **CRLB 3D** (2026-10-27, `d52cf47`);
- **refactorización del simulador original** (2026-11-04) en el paquete `simulador_psf/`, con una **regresión bit a bit** contra `tests/referencia/`.

**Alternativas.** La máscara *corkscrew* (un lóbulo que rota con $z$) existía en los simuladores antiguos (`legado/`). Se eliminó de `simulador_psf` porque el montaje usa la esférica, y sobrevive solo en `legado/`.

**Decisión.** `simulador_nuevo` alimenta a las redes; `simulador_psf` queda como simulador primario de los checks.

### A.3 Primera red de localización (2026-10-26/27)

- **Problema:** detectar y localizar en 3D un número desconocido de emisores por cuadro.
- **Implementado:** `localizacion/` (`a4af546`), una CNN tipo DeepSTORM3D en PyTorch, y los scripts de Hypatia (`c42cdfd`).
- **Problema encontrado:** con 20 000 imágenes fijas, la red **sobreajustaba desde la época 8–9**.
- **Corrección:** `datos.renovar_por_epoca` (`6a27907`): cada época usa 20 000 imágenes nuevas. También se probaron mezclas de emisores tenues y brillantes (`mezcla.yaml`) y una normalización fija.
- **Decisión:** renovar los datos y usar la normalización robusta quedaron como estándar.

### A.4 Incorporación del espejo (2026-11-05 a 2026-11-10)

- **Problema:** modelar el espejo del montaje y su reflejo.
- **Implementado:** el módulo de espejo en `simulador_psf` (`3f44782`) y en `simulador_nuevo`, con la geometría compartida en `geometria_espejo.py` (`faa19f5`); la localización con geometría aleatoria por muestra y un **canal de distancia al espejo** (`c883fc4`); y la configuración `espejo.yaml`.
- **Problemas y correcciones:**
  1. **El ángulo.** Primero se usó α = 34.4° desde el plano focal (55.6° desde el eje), y luego 34.0° / 56°. Los datos reales (comentario de la adquisición: «around 45 degree angle», y el acople medido en $\hat m$) llevaron a **β = 45°** (`resultados_datos_reales.md`).
  2. **La convención de signos** (`signo_z`, `signo_inclinacion`) era ambigua. El **2026-11-10** (`54c7cb6`) se adoptó la convención actual: $+z$ hacia el objetivo, β desde el eje óptico y una sola incógnita física, `anillos_hacia_objetivo`. Las corridas anteriores (`hypatia_espejo_sz±1`) **no se convierten**: `cargar_checkpoint` las rechaza. Sus informes (`resultados_crlb_espejo.md`, `resultados_temporal_espejo.md`) quedan en la convención vieja.
  3. **La célula** (`93342fb`): emisores dentro de una esfera de 4–6 µm tangente al espejo, con reflexión especular en la superficie.
  4. **El recorte de pupila** del reflejo (`a864e5e`) y del real (`be8c7f2`), y $\eta \in [0.45, 1]$ calibrado con la fotometría de Yeast6_1 (`resultados_recorte_pupila.md`).
- **Decisión:** la variante «cerca» (`anillos_hacia_objetivo = True`) es la corrida principal, porque los datos reales la favorecen (con «lejos» el reflejo sería un anillo de ~8 µm), pendiente de un z-stack de perlas.

### A.5 Red A con célula y sus diagnósticos (2026-11-10 a 2026-11-13)

- **Problema:** ¿una CNN entrenada con espejo aprovecha el reflejo?
- **Implementado:** la corrida A, `hypatia_celula_b45_cerca_20261110-234627`: célula, β sorteado en [40°, 50°], 96 px, $z$ ±2500 nm, $dz$ = 100 nm. Ese $dz$ se eligió tras un piloto en el que 100 nm no empeoraba frente a 50 nm.
- **Experimentos y resultados** (`resultados_celula.md`, test de semilla 3, **[conf]**):
  - **control sin reflejo:** el mismo test con $\eta = 0$ da ΔRMSE z = +0.7 nm [−0.8, +2.3]. **La red no usa el reflejo para $z$**;
  - **CRLB por emisor:** 78 nm con el real solo y 35 nm con real + reflejo (ganancia 2.2×, y 4.4× a $d$ < 1 µm). La red está 3.2 veces por encima de la cota conjunta;
  - **agujeros de la red:** no predice $z$ < −1982 nm (variante cerca) ni entre +300 y +600 nm. La información de Fisher en $z$ es suave, así que **los agujeros son de la red**;
  - **cuantización** (`resultados_cuantizacion.md`): el piso de error (~20–35 nm con muchos fotones) **no** viene de la rejilla de 100 nm, y ningún estimador subplano mejora al centro de masa;
  - **convergencia** (`resultados_convergencia.md`): variante cerca casi convergida y sin sobreajuste.
- **Decisión:** la información del reflejo existe (CRLB) pero la red no la usa. Hay que integrarla explícitamente o fijar β para facilitar el aprendizaje (A.7).

### A.6 Exploraciones laterales (2026-11-12 a 2026-11-17)

**Datos reales y PSF** (`resultados_datos_reales.md`, `resultados_psf_real.md`, `resultados_suma_canales.md`, `resultados_calibracion_pupila.md`) **[desc]**:

- la geometría y la fotometría de Yeast6_1;
- el núcleo del real tiene dos lóbulos que dependen de la polarización;
- ajuste de la pupila esférica (+ astigmatismo y coma): **ningún ajuste baja de ~40 % de residuo relativo**;
- se recomendó no agregar astigmatismo ni coma todavía.

**Simulador v2** (`resultados_simulador_v2.md`, `resultados_celula_v2.md`):

- incluye la cámara medida, el fondo log-uniforme, la autofluorescencia de la célula, $z$ ±3000 nm, y una PSF aleatorizada por muestra (esférica de 4 a 6.5 rad, astigmatismo y coma);
- la red v2 se volvió robusta a la PSF, pero **empeoró en el test v1**: recall 0.757 → 0.69, RMSE z 78 → 100 nm, y el piso de $z$ con muchos fotones subió de 39–45 a 66–67 nm;
- **no se adoptó como referencia**: por decisión del estudiante (`CLAUDE.md`), la PSF de referencia es la esférica fija, y v2 queda solo para reproducibilidad.

**Tracking base y 3D** (`resultados_tracking_base.md`, `resultados_tracking_3d.md`, con la red v2):

- un enlace LAP con costo normalizado por eje, huecos ≤ 10 y pistas ≥ 8, elegido en la mitad de selección;
- la $z$ triangulada con el reflejo: 54 nm frente a 127 nm de la red en los puntos bien emparejados, **pero el 7 % mal emparejado la arruina** (405 frente a 176 nm sobre todos);
- con un control por la red (descartar $|z_{\text{tri}} - z_{\text{red}}| > 3\sigma$): 103 frente a 126 nm.

**Línea base clásica** (`resultados_linea_base_clasica.md`): la red supera al detector clásico en todos los regímenes (test v2: recall 0.72 frente a 0.50, precisión 0.96 frente a 0.45).

**Tracking en Yeast6_1** (`resultados_tracking_yeast6_1.md`) **[desc]**: el pipeline con triangulación reproduce la $z$ del par clásico a 81 nm RMS, con β = 45° supuesto.

### A.7 A45: β = 45° fijo (2026-11-18/19)

- **Pregunta:** con β fijo (el montaje), ¿aprende la CNN a usar el reflejo para $z$?
- **Hipótesis H1:** A45, con reflejo, es más precisa en $z$ que una red idéntica entrenada sin luz de reflejo (A45_sin), y esa ventaja depende de que el reflejo esté en la imagen.
- **Diseño:** factorial de 2 redes × 2 tests (con reflejo / sin luz de reflejo, las mismas escenas, semilla 4) × 2 semillas de entrenamiento, más la red A como contexto. Bootstrap pareado.
- **Resultado** (`resultados_a45_espejo.md`) **[conf]**: **H1 se rechaza**.
  - **diagonal** M(A45, con) − M(A45_sin, sin) = +2.18 [+0.57, +3.77] nm, con el signo contrario;
  - **I(A45)** = +1.31 [−0.37, +2.98] nm;
  - **lo que la red aprende del reflejo es a no detectarlo:** Jaccard +0.165 / +0.158 y precisión +0.23 frente a A45_sin, que toma como emisor el 71 % de los reflejos con $z'$ en su rango;
  - **β fijo mejora $z$ en 5–6.5 nm frente a A,** pero también sin luz de reflejo. Se atribuye a un prior geométrico más estrecho, una hipótesis no probada.
- **Decisión:** A45 (s0 y s1) es la red base y se **congela**. La información del reflejo hay que integrarla explícitamente.

### A.8 Fusión geométrica: Etapa 0 (2026-11-19/20)

- **Pregunta:** ¿son complementarias la $z$ de la PSF y la $z$ geométrica del reflejo?
- **Implementado:** `figuras/fusion_espejo.py`. Detector clásico de reflejos, emparejamiento epipolar con compuertas y fusión por varianza inversa (D); controles con correspondencia GT y oráculo; control sin reflejo; sensibilidad a la calibración.
- **Resultado** (`resultados_fusion_espejo.md`, red A, test 3) **[conf]**:
  - errores independientes ($\operatorname{corr}(e_A, e_{\text{tri}}) \approx 0$);
  - sobre la cobertura de D (53 %), RMSE z 62.2 → 33.3 nm;
  - la PSF aporta sobre todo el **emparejamiento**: los incorrectos bajan de 5.9 % a 1.4 %;
  - sensibilidad: 116 nm por grado de β y 100 nm por píxel de recta.
- **Sobre A45** (`resultados_fusion_espejo_a45.md`): la ganancia sigue, −22 nm sobre los mismos emisores. A45 no usa el reflejo, como confirmó A.7.
- **Decisión:** buscar una integración mejor que la decisión dura de D, sin perder la detección de A45.

### A.9 P2: cabeza de reflejos (2026-11-19)

- **Problema:** el detector clásico de reflejos tiene precisión 0.83 y recall de los visibles 0.73.
- **Paso 0** (`resultados_physics_informed_paso0.md`): se fijó la visibilidad (SNR ≥ 3.46) en el conjunto de entrenamiento, antes de ver el test. Un **oráculo epipolar en el dominio del volumen** mostró que el mecanismo de P3 podía reproducir la ganancia de D.
- **Implementado:** la cabeza de reflejos sobre A45 (`celula_b45fijo_p2.yaml`), entrenada desde cero con las mismas imágenes.
- **Resultado** (`resultados_p2_vs_a45.md`) **[conf]**:
  - **detección de reflejos:** precisión 0.995 / 0.997 y recall de los visibles 0.929 / 0.919;
  - **costo en los reales:** −3.3 / −2.6 puntos de recall frente a A45.
- **Variantes evaluadas:**

| variante | resultado | informe |
|---|---|---|
| P2 + D | pierde la detección de P2 | `resultados_p2_fusion_hibrida.md` |
| híbrido A45 + P2ref + D | conserva la detección de A45 y mejora las asociaciones correctas, pero no el RMSE global | ídem |
| **A45 + {P2 ∪ clásico} + D** | cobertura 67 %; RMSE z 60.3 / 61.7 nm frente a 65.7 / 66.5 de A45 + D; **primera mejora axial global significativa de la fusión explícita** | `resultados_p2_union_detectores.md` |

- **Decisión:** A45 para los reales, y la **unión** P2 ∪ clásico como candidatos de reflejo.

### A.10 P3: diseño, entrenamiento y evaluación (2026-11-20)

- **Idea** (`resultados/diseno_p3_physics_informed.md`): redistribuir la masa axial de cada columna del volumen de A45 según la evidencia epipolar de los candidatos, solo localmente y conservando la masa, para no crear ni destruir detecciones.
- **Cambio respecto del diseño:** la normalización y la conservación se hacen **por columna** alrededor del máximo $k_A$. Con ventanas deslizantes, una evidencia fuera del soporte desplazaba la masa (`resultados/estado_p3.md`).
- **Alternativas:** P3.0 con compuerta y pesos aprendidos (150 parámetros), con λ elegido en validación (0.1 frente a 1.0).
- **Resultado** (`resultados_p3.md`): en los tests 5 y 6 **[conf]** (y en el test 4, ya usado en etapas anteriores), P3.0 da −4.4 a −6.2 nm frente a A45 + unión + D y de −16 a −19 nm frente a A45. Control sin reflejo ≈ A45. λ y la época se eligieron en la validación (semilla 2).

### A.11 P3 aprendido frente a P3 fijo (2026-11-20)

- **Pregunta:** ¿cuánto aporta el aprendizaje?
- **Ablación** (`ablacion_p3_fijo_vs_aprendido.md`) **[val]**: se hizo sobre la **misma validación (semilla 2) con la que se eligieron λ y la época de P3.0**, así que es un resultado de desarrollo, no una confirmación independiente: P3.0 − P3 fijo = −0.03 [−0.35, +0.27] / −0.22 [−0.47, −0.02] nm. La compuerta aprendida es ≥ 0.995 donde hay evidencia: **π ≡ 1**.
- **Evaluación de P3 fijo** en los tests 5 y 6 (`resultados_p3_fijo.md`) **[conf]**: es la evidencia **independiente**. P3 fijo − P3.0 de −0.26 a +0.17 nm (todos los IC incluyen el 0) y de −4.8 a −6.5 nm frente a la fusión D.
- **Decisión** (2026-11-20, `modelo_final_p3.md`): **P3 fijo (π = 1) queda congelado como modelo final**, sin checkpoint propio. P3.0 queda como comparación experimental.

### A.12 Integración de la inferencia (2026-11-20)

- **Implementado:** `localizacion/infer_p3.py`, de punta a punta: imágenes ADU + geometría → CSV $(x, y, z, \text{conf})$ + YAML de procedencia con el sha256 de los checkpoints.
- **Verificación:**
  - idéntico bit a bit a las evaluaciones guardadas en GPU;
  - CPU frente a GPU: 102 de 102 detecciones emparejadas, $|\Delta z|$ con p99 de 0.14 nm;
  - entradas inválidas: `ValueError` en los 9 casos probados.

### A.13 Tracking multipartícula (2026-11-20)

- **Implementado:** `localizacion/tracking_3d.py`, `infer_tracking_p3.py`, `metricas_tracking.py` y `generar_secuencias_tracking.py`.
- **Experimento:** selección con la semilla 7 y evaluación con la semilla 8 (una sola corrida); controles de oráculo y GT + tracker.
- **Resultado** **[conf]**: la $z$ de las pistas mejora (68.2 → 48.9 nm); la asociación no cambia de forma significativa.

### A.14 Tracking single (2026-11-22)

- **Problema:** en Yeast6_1, el tracker multi daba ~35 pistas para una sola partícula, por ~8.5 detecciones por cuadro.
- **Implementado:** el modo single (`tracking_single.py`).
- **Problema encontrado en la selección:** el EM sin reinicios a veces seguía un **señuelo** persistente.
- **Corrección, antes de la evaluación:** 4 reinicios.
- **Resultado** **[conf]**: **solo** con las detecciones naturales (sin espurias añadidas) alcanza una cobertura comparable al oráculo (0.929 frente a 0.930). Con espurias inyectadas la precisión de identidad es **0.71**, lejos del criterio fijado de antemano (≥ 0.95): **el criterio no se cumple**.

### A.15 Estudio de Yeast6_1 (2026-11-20 a 2026-11-22) **[desc]**

- **Pipeline completo** (`resultados_tracking_p3_yeast6_1.md`), seguido del modo single.
- **El modo single sigue un fragmento del núcleo desde el cuadro 68** (`resultados_diagnostico_lobulo_yeast6_1.md`).
- **El modelo esférico no reproduce la estructura no axisimétrica** (`resultados_psf_esferica_yeast6_1.md`).
- **Multidetección** (`resultados_multideteccion_yeast6_1.md`): gemelo e híbrido dan 1.00 detecciones por emisor del modelo.
- **Corrección de interpretaciones anteriores:** lo que se había llamado «PSF real distinta» pasa a ser «imagen de la partícula no reproducida por el modelo de emisor puntual», porque las dos explicaciones no se distinguen.

### A.16 Single-object (2026-11-22)

- **Problema:** seguir una estructura que produce varias detecciones, sin confundir su centro con una de ellas.
- **Implementado:** `tracking_objeto.py`, que reutiliza la asociación de single y el centroide clásico existente.
- **Resultado** **[conf]** con la semilla 11: en grupos conocidos de 2–3 emisores recupera el centro de luz (cobertura 0.91, RMSE 41 nm), pero el centroide clásico con una **ROI manual** cubre más (0.98, 46.5 nm); en emisores puntuales single es mejor (0.94, 23 nm). Ver F.4.

### A.17 Piloto S45 en Hypatia (2026-11-22)

- **Pregunta:** ¿un fine-tuning de A45 con escenas de una partícula mejora la detección y la $z$?
- **Diseño:** criterio pre-registrado, decisión en validación (semilla 13), test 14 reservado.
- **Resultado** **[conf]**: mejora la detección, pero **no cumple la condición 3b**.
- **Decisión:** **no se acepta**; el checkpoint se conserva como experimental y el test no se usa con S45.

### A.18 Diagnóstico de los errores axiales (2026-11-22) **[expl]**

- **Pregunta:** ¿de dónde vienen los errores axiales grandes del modo single?
- **Resultado:** casi todos son de emisores débiles; hay dos limitaciones algorítmicas menores (el borde inferior del rango y la ventana de P3) y la asociación casi nunca falla.

### A.19 Congelación del sistema final (2026-11-22)

**Decisión del estudiante:** se conservan **A45 + candidatos (P2 ∪ clásico) + P3 fijo** y los tres modos de tracking. No se implementan mejoras nuevas.

---

## B. Fundamentos físicos

### B.1 Formación de imágenes en microscopía de fluorescencia

Un fluoróforo excitado emite fotones de forma incoherente. El objetivo (NA = 1.1, inmersión en agua, $n$ = 1.333) recoge la fracción que cae dentro de su cono de aceptación, y la lente de tubo forma la imagen en la cámara con un aumento **nominal** de 66×. Así, un píxel de 6.5 µm corresponde a 6500/66 = **98.485 nm** en la muestra. El 66× es el valor de diseño que usan todos los simuladores desde el primero (`legado/sim_imagenes.py`); **en el repositorio no hay una medida** del tamaño de píxel con una rejilla o un micrómetro. Para Yeast6_1 se usan los mismos 98.48 nm/px porque los metadatos (0.4 µm/px) son incompatibles con el montaje, pero esa elección tampoco es una calibración (L.3).

Por la incoherencia, la intensidad de varios emisores se suma:
$$I(\mathbf r) = \sum_e N_e\, h(\mathbf r - \mathbf r_e^{\perp};\, z_e) + b(\mathbf r).$$

### B.2 La PSF de un emisor puntual y la función pupila

En el modelo escalar, el campo en el plano de la pupila de un emisor en el eje óptico a profundidad $q$ respecto del foco es
$$U(\mathbf f) = P_0(\rho)\,A(\rho)\,e^{i\,\Phi(\rho)}\,e^{i k q\cos\theta(\rho)},\qquad \rho = \frac{|\mathbf f|\lambda}{\mathrm{NA}},\quad \sin\theta = \frac{\mathrm{NA}\,\rho}{n},\quad k = \frac{2\pi n}{\lambda}.$$

| término | significado |
|---|---|
| $P_0 = \mathrm{circ}(\rho\le 1)$ | apertura |
| $A$ | apodización; vale 1 en el simulador, sin el factor aplanático |
| $\Phi$ | máscara de fase |
| $k q\cos\theta$ | propagación exacta de la onda plana de dirección $\theta$ hasta el plano focal |

La intensidad en la cámara es $h \propto |\mathcal F^{-1}\{U\}|^2$. Un desplazamiento lateral $\Delta\mathbf r$ multiplica la pupila por $e^{-2\pi i\,\mathbf f\cdot\Delta\mathbf r}$. El simulador hace los desplazamientos subpíxel así, sin interpolar la imagen.

**Implementación** (`simulador_nuevo/simulador.py`, `_rejilla_pupila`, `_psf_de_rejilla`):

- **rejilla:** de $N_{\text{FFT}}$ = 256 frecuencias con paso $1/(N_{\text{FFT}}\Delta)$, donde $\Delta$ es el píxel; el radio de la pupila son ~52 puntos de la rejilla;
- **filtros:** después de $|\cdot|^2$ se aplican en Fourier la OTF de un blur gaussiano de $\sigma_b$ = 0.6 px (tamaño del emisor y aberraciones no modeladas) y la del píxel cuadrado, $\mathrm{sinc}(f_x\Delta)\mathrm{sinc}(f_y\Delta)$ (integración de la intensidad sobre el área del píxel);
- **normalización:** se recorta a valores ≥ 0 y se normaliza la suma a 1 sobre la rejilla $N_{\text{FFT}} \times N_{\text{FFT}}$.

### B.3 Aberración esférica y codificación axial

**La máscara** (Ec. 4.1.1 del trabajo citado en el docstring del simulador) es el polinomio de Zernike $Z_4^0$ normalizado a valor máximo $a$:
$$\Phi(\rho) = a\,(6\rho^4 - 6\rho^2 + 1),\qquad a = 1.5\pi = 4.712\ \text{rad}.$$

**Cómo codifica $z$.**

- La fase de desenfoque $kq\cos\theta$, sin su valor en $\rho = 0$, es $kq(\cos\theta - 1)$: aproximadamente cuadrática en $\rho$ (con NA alta, con términos de orden superior). A 1 µm vale −6.9 rad en el borde de la pupila.
- La esférica es cuártica. De un lado del foco las dos fases se compensan parcialmente y el núcleo queda compacto; del otro se suman, y la PSF desarrolla anillos que se expanden con $|q|$.
- El resultado es una **profundidad de campo extendida**: la intensidad pico y la energía encerrada varían relativamente poco en ±1–2 µm (Figura 1.1 del notebook, ±750 nm del documento del simulador; Figura 1.4c en el rango de A45), en vez de desvanecerse en ~DOF = $n\lambda/\mathrm{NA}^2$ = 584 nm.

**Coordenada de desenfoque y convención.** El simulador usa $q = s_q\,z$ con $s_q = +1$ si `anillos_hacia_objetivo = True` y $-1$ si es `False`.

- **Por qué es una incógnita.** La fase esférica no fija de qué lado del foco aparecen los anillos: depende del signo físico de la aberración del montaje. Es la **única incógnita física** del modelo.
- **A45, P2 y S45** usan `True` (variante «cerca»): los anillos crecen hacia $+z$ y el lado $z < 0$ es el compacto.
- **Cómo se decidiría:** un z-stack de perlas (`resultados_calibracion_espejo.md`).
- **Qué pasa si es el otro signo:** el gemelo de `resultados_multideteccion_yeast6_1.md` muestra que A45 devuelve $-z$.

### B.4 Dependencia de la PSF con la profundidad

(Figuras 1.3–1.5 del notebook, calculadas con `sim.PSFRecortada` y la configuración de A45.)

- **Lado compacto ($z$ < 0):** el pico es máximo cerca de $z \approx -2$ µm.
- **Lado de los anillos ($z$ > 0):** a +2.5 µm el pico es 3.6 veces menor.
- **No monotonía:** entre −1 y +1.8 µm el pico oscila entre ~0.55 y ~0.75 de su máximo y la energía encerrada en $r \le 2$ px entre ~0.4 y ~0.55. Una sola medida escalar no determina $z$; la información está en la forma completa.
- **Información de Fisher:** suave y simétrica entre variantes, $\mathrm{PSF}_{\text{cerca}}(z) = \mathrm{PSF}_{\text{lejos}}(-z)$; la CRLB en $z$ va de 17 a 40 nm a $10^4$ fotones (`resultados_celula.md`, sección 3).

### B.5 Modelo de detección de fotones

En cada píxel $(i, j)$, el número de fotoelectrones es Poisson con media
$$\mu_{ij} = \sum_e \Big[N_e\,\bar h_{ij}(\mathbf r_e) + \eta N_e\,\bar h_{ij}(\mathbf r'_e)\Big] + b_{ij},$$

con $\eta$ la reflectividad del espejo (`ratio_reflejo`).

- $\bar h_{ij}$ es la PSF integrada en el píxel;
- con desenfoque de movimiento, es el promedio de las subposiciones de la exposición; está apagado en A45, con $n_{\text{subpasos}}$ = 1;
- la eficiencia cuántica está absorbida en $N_e$, porque los «fotones» del simulador son fotoelectrones.

**Fotones por emisor:** log-uniforme en [1000, 30 000], fijo por partícula dentro de un video. En el entrenamiento de A45, cada imagen usa un subrango con cociente máx/mín 5 (`fotones_dispersion`), salvo el 50 % de las imágenes, que usan el rango completo (`prob_rango_completo`).

**Fondo:** base uniforme en [5, 40] fotones/px, más (en el 80 % de las imágenes) una gaussiana ancha de pico sorteado en el mismo rango, con el centro en el 30–70 % del FOV y anchos del 30–80 %.

### B.6 Ruido de cámara

$$\mathrm{ADU}_{ij} = \mathrm{clip}\big(\mathrm{round}(n_{ij}/g + \varepsilon_{ij} + o),\,0,\,65535\big),\qquad n_{ij}\sim\mathrm{Poisson}(\mu_{ij}),\ \varepsilon_{ij}\sim\mathcal N(0, \sigma_r^2),$$

con la Orca Flash 4.0: $g$ = 0.46 e⁻/ADU (los electrones se **dividen** por $g$), $\sigma_r$ = 3.26 ADU (= 1.5 e⁻) y $o$ = 99 ADU. La cámara de Yeast6_1, medida, da 0.45 e⁻/ADU, 97.75 ADU y 2.18–2.9 ADU (`resultados_psf_real.md`).

La red recibe $e = (\mathrm{ADU} - o)g$ normalizado por $(e - \mathrm{med})/\max(1.4826\,\mathrm{MAD}, 1)$.

### B.7 Geometría exacta del espejo

(`geometria_espejo.py`, `GeometriaEspejo`.)

**Definiciones.** Plano del espejo que forma un ángulo $\beta \in (-90^\circ, 90^\circ)$ con el eje óptico; el montaje está a 45°, y $\beta > 0$ significa el espejo detrás de la muestra vista desde el objetivo.

$$\hat m = (\cos\varphi, \sin\varphi, 0),\quad \hat t = (-\sin\varphi, \cos\varphi, 0),\quad \hat n = \cos\beta\,\hat m + \sin\beta\,\hat z,$$

- $\hat m$: dirección lateral de la recta del espejo hacia la muestra;
- $\hat t$: dirección de la recta;
- $\hat n$: normal hacia la muestra.

$\mathbf p_0$ es un punto de la recta del espejo en el plano de referencia $z_{\text{ref}}$ = 0 (el plano focal). La distancia con signo al plano es $d = (\mathbf p - \mathbf p_0)\cdot\hat n$, positiva del lado de la muestra.

**Reflexión especular:**
$$\mathbf p' = \mathbf p - 2d\,\hat n = \mathbf p_0 + R(\mathbf p - \mathbf p_0),\qquad R = I - 2\hat n\hat n^{\top}.$$
El desplazamiento es lateral $-2d\cos\beta\,\hat m$ y axial $-2d\sin\beta$: con $\beta > 0$, **el reflejo siempre está más lejos del objetivo**.

### B.8 Transformaciones de coordenadas

Con $s = (\mathbf p - \mathbf p_0)\cdot\hat m$, $t = (\mathbf p - \mathbf p_0)\cdot\hat t$ y $z$:
$$d = s\cos\beta + z\sin\beta,\qquad s' = -s\cos 2\beta - z\sin 2\beta,\qquad t' = t,\qquad z' = z\cos 2\beta - s\sin 2\beta .$$

**A 45°:** $s' = -z$, $t' = t$, $z' = -s$. La separación en la imagen a lo largo de $\hat m$ es
$$L = s - s' = 2\cos\beta\,(s\cos\beta + z\sin\beta) \overset{45^\circ}{=} s + z .$$

**Píxeles y nm.** Las conversiones son $x_{\text{nm}} = x_{\text{px}}\Delta$ y $(s, t) = R_\varphi^{\top}[(x, y) - (x_0, y_0)]\Delta$ (`models/p3.coordenadas_espejo`).

**Verificación.** El GT de los tests cumple estas ecuaciones con un error máximo de $1.2\cdot10^{-11}$ nm (notebook, sección 2), y la tabla de la Figura 2.4 lo comprueba con el simulador.

**En Micro-Manager / ImageJ:** $\varphi = -$(ángulo de ImageJ) y un desfase de −0.5 px (docstring de la `Config` de `simulador_psf`).

### B.9 Formación de la imagen reflejada

- El reflejo es la **imagen virtual** del emisor: los rayos que el emisor manda hacia el espejo ($\mathbf w\cdot\hat n < 0$) se reflejan y llegan al objetivo como si salieran de $\mathbf p'$.
- Su PSF usa la **misma pupila esférica**, evaluada en su profundidad $z'$, con la transmisión de recorte $T(\mathbf f) = [\mathbf w\cdot\hat n > 0]$ (B.10) y $\eta$ veces los fotones del real.
- A 45°, $z' = -s$: el desenfoque del reflejo depende solo de la distancia lateral del emisor a la recta. Con $s > 0$, el reflejo está del lado compacto en la variante cerca.
- En el simulador el reflejo **no consume números aleatorios**: es una función determinista de la posición del real. Con el espejo apagado, todo es bit a bit igual.
- El espejo actúa además como **pared reflectante** para el movimiento browniano, integrado subpaso a subpaso.

### B.10 Recorte de pupila

(`mascara_recorte`, `PSFRecortada`.)

- **El modelo.** El espejo es un portaobjetos espejado de varios mm, infinito a escala de µm. Un rayo de dirección $\mathbf w = (\sin\theta\cos\psi, \sin\theta\sin\psi, \cos\theta)$, que parece salir del reflejo, existe solo si cruza el plano del espejo hacia la muestra: $\mathbf w\cdot\hat n > 0$. El real pierde exactamente los rayos complementarios.
- **En la rejilla:** $\mathbf w_{xy} = -s_q(\lambda/n)\mathbf f$; el signo invierte $\mathbf f$ cuando $q = +z$, para recortar el mismo lado físico.
- **Cuánto recorta:** a β = 45° pasa el **95.30 %** de la energía de la pupila (calculado en el notebook; la fracción perdida es 4.7 %, como en la YAML). A 40° y 50° se pierde el 8.2 % y el 1.8 % (`resultados_recorte_pupila.md`), y desde $\beta \ge \arcsin(\mathrm{NA}/n)$ = 55.6° no se recorta nada.
- **Sin renormalizar:** la PSF recortada suma la fracción que pasa, de modo que $\eta$ representa la reflectividad.
- **Efectos medidos:** el corrimiento del centroide del reflejo con la máscara esférica es casi todo halo; el sesgo de la $z$ triangulada en «cerca» es ≤ 9 nm; la CRLB conjunta empeora un 0–14 %.

### B.11 Relaciones epipolares y triangulación

**Recta epipolar.** Dado un emisor en $(s, t)$, su reflejo está en la recta $\{t' = t\}$ y del lado del espejo, $s' < s$. Para una hipótesis $z_k$ el reflejo cae en $s'_k = -s\cos 2\beta - z_k\sin 2\beta$.

**Triangulación.** Con el reflejo identificado,
$$z_{\text{tri}} = -\frac{s' + s\cos 2\beta}{\sin 2\beta},\qquad \sigma_{z,\text{tri}}^2 = \frac{\sigma_{s'}^2 + \cos^2 2\beta\,\sigma_s^2}{\sin^2 2\beta}\ \overset{45^\circ}{=}\ \sigma_{s'}^2 .$$
$|\partial s'/\partial z| = |\sin 2\beta|$ es máxima a 45°.

### B.12 Fuentes de incertidumbre y ambigüedad axial

| fuente | efecto | magnitud | fuente del dato |
|---|---|---|---|
| información de la PSF del real | precisión axial limitada; con pocos fotones, profundidades a ≥ 300 nm menos separadas | CRLB 78 nm (real) / 35 nm (+ reflejo) por emisor; en los errores grandes, la mejor alternativa a ≥ 300 nm tiene Δχ² mediano de 6.8 (error pareado ideal ~10 %, G.4) | `resultados_celula.md`; `resultados_errores_axiales_single.md` **[expl]** |
| ruido de Poisson con pocos fotones | huecos y errores grandes | < 2500 fotones: 28.8 % de huecos y 8.2 % de errores grandes en single | `resultados_errores_axiales_single.md` **[expl]** |
| correspondencia real–reflejo | $z$ equivocada si el candidato no es el propio reflejo | 5.9 % de pares incorrectos sin compuerta en $z$ | `resultados_fusion_espejo.md` |
| visibilidad del reflejo | sin evidencia | cobertura del 27 % a 4–6 µm del espejo | ídem |
| calibración | errores sistemáticos | β: 116 nm/°; recta: 100 nm/px; φ: 21 nm RMS/° | ídem |
| sesgo del centroide del reflejo | sesgo de $z$ | −5 a −20 nm | ídem |
| signo de `anillos_hacia_objetivo` | $z \to -z$ si se equivoca | total | `resultados_multideteccion_yeast6_1.md` |

---

## C. Implementación del simulador

### C.1 Flujo de una muestra: de la posición 3D a la imagen 2D

```mermaid
flowchart TD
    A["Config por muestra<br/>(localizacion/data/simulacion.config_muestra)<br/>geometría β, φ, p0 · célula · η · subrango de fotones · fondo"] --> B["rngs_video(seed, video_id)<br/>flujos independientes: muestra, trayectorias,<br/>fotones, fondo, cámara"]
    B --> C["n emisores ~ U{1..12}"]
    C --> D["posiciones iniciales uniformes en la célula<br/>(3 uniformes por emisor)"]
    D --> E["browniano subpaso a subpaso<br/>reflexión especular en la célula (y el espejo)"]
    E --> F["GT = posición media en la exposición<br/>reflejo p' = p - 2 d n (sin rng)"]
    B --> G["fotones N ~ log-U · fondo b(x, y)"]
    F --> H["μ = Σ N·PSFrecortada(real) + ηN·PSFrecortada(reflejo) + b"]
    G --> H
    H --> I["Poisson → /g → + N(0, σr²) → + offset → round → uint16"]
    I --> J["imagen (ADU) + ground_truth (x, y, z, fotones, en_fov, en_rango_z,<br/>x/y/z del reflejo, reflejo_en_fov, ...)"]
```

### C.2 Emisores, posiciones y profundidades

- **Número:** uniforme entero en `n_emisores_rango` = [1, 12] en A45; [1, 1] en S45, con un 15 % de escenas vacías.
- **Célula** (`geometria_celula.py`):
  - esfera de diámetro uniforme en [4, 6] µm por muestra, **tangente al espejo**, con el centro a la altura del foco (`altura_celula_nm` = 0, pendiente de confirmar);
  - el punto de contacto con el espejo cae en el centro del FOV ±10 px (`celula_contacto_centrado`), y eso fija $\mathbf p_0$;
  - posiciones iniciales uniformes en el volumen, a partir de 3 uniformes por emisor.
- **Profundidad:** la célula llega a ±3 µm, pero el rango axial de la red es ±2500 nm. Los emisores fuera de él tienen `en_rango_z = False` y no son objetivo ni cuentan como falsos negativos.
- **Movimiento:** browniano 3D con $D_{\text{dif}}$ uniforme en `D_rango_um2_s` (secuencias de tracking: $D_{\text{dif}}$ = 0.02 y 0.2 µm²/s). Paso por eje $\sqrt{2D_{\text{dif}}\,d\tau}\,\mathcal N(0, 1)$ y reflexión especular en la superficie de la célula en cada subpaso.

### C.3 Intensidad y PSF del real y del reflejo

**Fotones:** sección B.5.

**PSF:** con el recorte activo y la pupila parcial, `generar_video` dibuja **cada subposición** del real y del reflejo con `PSFRecortada.colocar`. Es una FFT de la pupila por subposición, exacta en $z$ y en el desplazamiento subpíxel. El banco de PSF (`BancoPSF`) tiene **531 planos cada 20 nm, de −7600 a +3000 nm**: la config pide `z_banco_nm` = [−7596.27, 3000] y `simulador.rejilla_z` lo extiende a la rejilla de 20 nm que contiene los planos de ±2500 nm (255 + 251 + 25 planos; verificado con el código). Aquí solo fija el tamaño del recorte $K_{\text{PSF}}$ (256 px).

### C.4 Proyección geométrica e integración de intensidad

El reflejo de cada subposición es `Espejo.reflejar` (B.7). Las dos PSF se suman en la misma imagen de fotones esperados, integradas en el píxel por la OTF sinc.

### C.5 Fondo

Sección B.5. El fondo es fijo por video. La autofluorescencia de la célula solo existe en el simulador v2 y está apagada en A45.

### C.6 Ruido

Sección B.6. Es nuevo en cada cuadro, con el flujo `camara`.

### C.7 Normalización

La de la entrada de la red (B.6). El simulador no normaliza: guarda las imágenes en ADU como `uint16`.

### C.8 Ground truth

`_tabla_gt`: una fila por (video, cuadro, partícula), con:

- `x_px`, `y_px`, `z_nm` (la posición media durante la exposición), `photons`, `D_um2_s`, `en_fov`;
- con espejo, `x/y/z_reflejo`, `photons_reflejo` (= $\eta N$, sin la pérdida por recorte), `reflejo_en_fov` y `reflejo_en_banco`;
- con célula, `en_rango_z`.

Los conjuntos pregenerados (`pregenerar.py`, `generar_espejo.py`) agregan `muestras.csv`, con la geometría, $\eta$ y la célula de cada imagen, y `snr` por emisor.

### C.9 Imágenes y videos

| entrada | qué produce |
|---|---|
| `generar_video` | un video $(T, H, W)$ |
| `generar_dataset` | `video_XXX.tif` + `ground_truth.csv` + `config.json` |
| `localizacion/data/simulacion.generar_muestra` | la muestra `idx` de un conjunto: un video de 1 cuadro con `video_id = idx` y la semilla del conjunto |
| `localizacion/generar_secuencias_tracking.py` | las secuencias **auténticas**, simuladas como video, no imágenes independientes encadenadas |

### C.10 Configuraciones y semillas

**Flujos aleatorios propios** (`spawn_key`), cada uno independiente de los demás:

| flujo | `spawn_key` |
|---|---|
| randomización extra | (idx, 1000) |
| geometría | (idx, 1001, intento) |
| célula | (idx, 1002, intento) |
| ratio | (idx, 1003) |
| PSF v2 | (idx, 1004) |
| escena vacía | (idx, 1005) |

Así A45 y A45_sin ven **las mismas escenas** y difieren solo en la luz del reflejo.

**Semillas de los conjuntos:** sección E.0.

### C.11 Pruebas de regresión y validaciones

| suite | qué cubre |
|---|---|
| `simulador_nuevo/tests/` | 114 tests: PSF, colocación, cámara, difusión, espejo, recorte, célula, v2, diagnósticos, más la regresión bit a bit con el espejo apagado (`referencia_regresion.json`) |
| `tests/regresion.py` | `simulador_psf` frente a `tests/referencia/`, bit a bit, incluido el texto impreso |
| `tests/test_espejo.py` | 25 tests de la geometría compartida |
| `tests/test_convencion_z.py` | el cambio de convención: con el espejo apagado, bit a bit con $z$ negada frente a `02d8be8` |
| `localizacion/tests/` | 122 tests, con la regresión bit a bit de las muestras de `celula.yaml` / `espejo.yaml` |
| `*/checks/` | validaciones con figuras |

---

## D. Los modelos

```mermaid
flowchart LR
    IMG["imagen ADU<br/>+ geometría β, φ, p0"] --> N["normalización robusta<br/>+ canal de distancia"]
    N --> A45["A45 (CNN)<br/>393 668 parámetros"]
    N --> P2["P2 (CNN + cabeza)<br/>402 933 parámetros"]
    IMG --> CL["detector clásico<br/>DoG + gaussiana"]
    A45 --> V["volumen V<br/>55 × 384 × 384"]
    A45 --> DA["detecciones A45"]
    P2 --> Q["mapa de reflejos"] --> RP["reflejos P2 (conf ≥ 0.4)"]
    CL --> RC["manchas (snr ≥ 4.5)"]
    RP --> U["exclusión 2 px de A45<br/>+ unión desduplicada"]
    RC --> U
    DA --> U
    V --> P3["P3 fijo (π = 1)<br/>evidencia epipolar<br/>redistribución ±3 planos"]
    U --> P3
    P3 --> VP["V′"] --> PP["postproceso<br/>máximos 3D + centro de masa"] --> OUT["(x, y, z, conf)"]
```

### D.1 A45

**Arquitectura exacta** (`localizacion/models/deepstorm3d.py`; parámetros contados sobre el checkpoint, notebook sección 4.1):

| bloque | operación | salida | parámetros |
|---|---|---|---|
| entrada | conv 3×3 (2 → 64) + BatchNorm + LeakyReLU(0.2) | 64 × 96 × 96 | 1 280 |
| encoder | 6 × [conv 3×3 dilatada (64 + 2 → 64), $d$ = 1, 2, 4, 8, 16, 32, sin sesgo] + BN + LeakyReLU; la entrada se concatena en cada capa y la salida se suma a la anterior | 64 × 96 × 96 | 228 864 |
| decoder | 2 × [bilineal ×2 (align_corners = False) + conv 3×3 (64 → 64) + BN + LeakyReLU] | 64 × 384 × 384 | 73 984 |
| cabeza_entrada | conv 3×3 (64 → 55) + BN + LeakyReLU | 55 × 384 × 384 | 31 790 |
| cabeza | 2 × [conv 3×3 (55 → 55) + BN + LeakyReLU], residual | 55 × 384 × 384 | 54 670 |
| final | conv 1×1 (55 → 55) con sesgo; hardtanh en [0, 100] | 55 × 384 × 384 | 3 080 |
| **total** | | | **393 668** |

- **Campo receptivo:** $1 + 2(1 + \sum d) = 129$ px (12.7 µm), mayor que la separación real–reflejo.
- **Sin pooling:** la imagen ya es gruesa frente a la PSF (98 nm/px).

**Entradas y salidas.**

- **Entrada:** $2 \times 96 \times 96$: la imagen normalizada y la distancia con signo a la recta del espejo dividida por 96 px. La red es totalmente convolucional, así que acepta otros $H$, $W$ (Yeast6_1: una ventana de 96 px).
- **Salida:** $V \in [0, 100]^{55\times 384\times 384}$, con planos $z_k = -2700 + 100k$ nm y vóxel lateral de 24.62 nm.

**Volumen de localización.** $V$ aproxima la convolución de la distribución de emisores con una gaussiana 3D de σ = 1 vóxel (24.6 nm × 24.6 nm × 100 nm) y pico 100. Cada columna lateral es una distribución sobre las hipótesis de $z$.

**Pérdida:** $\mathcal L = \mathrm{MSE}(V, T) + 1 - \mathrm{Dice}_s(V/100, T/100)$, con suavizado 1, por imagen (`models/perdidas.py`). El target $T$ está en la sección 4.1 del notebook (`data/target.py`).

**Entrenamiento:**

- AdamW (lr $10^{-3}$, wd $10^{-4}$); ReduceLROnPlateau (factor 0.5, paciencia 3, lr mínimo $10^{-5}$); batch 8; AMP fp16; sin recorte de gradiente;
- 100 épocas de 20 000 imágenes **nuevas** (semilla 1, índices 0–1 999 999);
- validación con 1000 imágenes fijas (semilla 2);
- semillas de entrenamiento 0 y 1, en Hypatia (corridas `hypatia_celula45fijo_b45_cerca_s{0,1}_20261118-075106`);
- mejor época 98 / 97 (pérdida de validación 0.2895 / 0.2875); lr final $1.25\cdot10^{-4}$.

**Hiperparámetros del dataset:** `celula_b45fijo.yaml` (sección C), más el canal de distancia.

**Postproceso** (`postproc.detectar`):

1. **Máximos locales:** `max_pool3d` en una ventana de 7 × 7 × 7 (±3 vóxeles, ±3 planos); cuentan los vóxeles iguales al máximo, > 0 y con un pico compatible con el umbral; los empates en mesetas se cuentan una vez.
2. **Centro de masa** en 5 × 5 × 5.
3. **Confianza «masa»:** la suma de la ventana dividida por la de una gaussiana del target centrada en un vóxel; umbral 0.4.

**Resultados:** sección E.

**Limitaciones:**

- no usa el reflejo para $z$;
- ~2 % de errores > 300 nm;
- no predice $z$ < −2.33 µm en las secuencias single;
- piso de error axial a muchos fotones (red A: ~35–40 nm, frente a una CRLB de 5–12 nm).

### D.2 P2

- **Problema:** dar las posiciones de los reflejos visibles, sin GT, para P3.
- **Arquitectura:** A45 + una cabeza de reflejos sobre las características del decoder: conv 3×3 (64 → 16) + BN + LeakyReLU, conv 1×1 (16 → 1) y hardtanh. Son 9 265 parámetros más, **402 933** en total. La cabeza se crea al final, así que con la misma semilla el resto se inicializa como A45.
- **Entrenamiento:**
  - las mismas imágenes y el mismo orden que A45;
  - target 2D: gaussianas de σ = 25 nm sobre los reflejos con SNR pico ≥ 3.46;
  - pérdida: la de A45 + 1.0 × (MSE + Dice) del mapa;
  - 100 épocas, dos semillas; `mejor_reales.pt` = `mejor.pt` (época 99).
- **Postproceso de reflejos:** máximos 2D (7 × 7), centro de masa (5 × 5) y confianza «masa» ≥ 0.4.
- **Detector clásico complementario** (`tracking/reflejos.detectar_manchas`):
  - DoG con σ = 1.5 y 4 px y ruido = 1.4826 MAD(DoG);
  - máximos en una vecindad de 5 × 5 por encima de $k$ = 3 veces el ruido;
  - ajuste gaussiano 2D $A e^{-|\mathbf r - \mathbf r_0|^2/2s^2} + B$ por mínimos cuadrados (con jacobiano analítico) en 11 × 11 px;
  - se conservan los ajustes con $s \in [0.6, 4]$ px y el centro a < 1.5 px del máximo; en la unión, SNR ≥ 4.5.
- **Unión de candidatos:** sección 4.2 del notebook: exclusión de 2 px de A45 y desduplicación húngara a $r_{\text{dup}}$ = 175 / 200 nm.
- **Resultados y limitaciones:** E.3. P2 no localiza bien los reales (−3 puntos de recall), así que solo se usa su cabeza.

### D.3 Fusión geométrica (D)

**Procedimiento** (`figuras/fusion_espejo.py`):

1. **Asociación:** las detecciones de la red se asocian con su $(s, t, z_A, \sigma_A(\text{conf}))$.
2. **Candidatos** $j$ con $(s_j, t_j, \sigma_{\text{tri}}(\text{snr}_j))$ y triangulación $z_{\text{tri}}$.
3. **Costo:** $\chi^2 = (\Delta t/\sigma_t)^2 + (z_{\text{tri}} - z_A)^2/(\sigma_A^2 + \sigma_{\text{tri}}^2)$, con compuertas de 3σ y el lado del espejo.
4. **Asignación húngara** que maximiza $\sum(2k^2 - \chi^2)$.
5. **Fusión:** $z_D = w z_A + (1 - w) z_{\text{tri}}$, con $w = \sigma_{\text{tri}}^2/(\sigma_A^2 + \sigma_{\text{tri}}^2)$. La versión con covarianza, `D_cov`, dio lo mismo, porque $\operatorname{corr}(e_A, e_{\text{tri}}) \approx 0$.
6. **Calibración:** de $\sigma_A(\text{conf})$, $\sigma_{\text{tri}}(\text{snr})$, $\sigma_t$, del detector ($r$, $k$) y de la correlación, en las imágenes 0–999.

**Resultados:** E.2.

### D.4 P3 *physics-informed*

**Motivación.** A45 no usa el reflejo, y D lo usa con decisiones duras que no corrigen los errores gruesos ni aprovechan las hipótesis intermedias. P3 opera **en el dominio del volumen**, antes del postproceso.

**Formulación** (`models/p3.py`, `P3Epipolar.evidencia` y `.columnas`). Para cada imagen $b$ y cada columna $(u, v)$ con $\sum_k V_k > 0$:

1. **Centro lateral de la columna:** $x = (v + 0.5)/4 - 0.5$, $y = (u + 0.5)/4 - 0.5$, y sus coordenadas $(s, t)$ respecto de la recta.
2. **Hipótesis:** para cada plano, $s'_k = -s\cos 2\beta - z_k\sin 2\beta$.
3. **Evidencia por origen** $o \in$ {P2, clásico}; un par desduplicado cuenta como P2:
$$E^o_k = \sum_{j \in o} a_o(q_j)\,\exp\!\Big[-\frac{(s'_k - s_j)^2}{2\sigma_{s,o}^2}\Big]\exp\!\Big[-\frac{(t - t_j)^2}{2\sigma_{t,o}^2}\Big]\,[\,s - s_j > \delta\,],\qquad E_k = E^{P2}_k + E^{cl}_k .$$
4. **Ventana:** $W = \{k : |k - k_A| \le K_{P3}\}$ con $k_A = \arg\max_k V_k$ y $K_{P3}$ = 3 planos (no confundir con el recorte $K_{\text{PSF}}$ del simulador).
5. **Normalización con piso:** $\tilde E_k = (E_k + \varepsilon_0)/(\max_{i\in W}E_i + \varepsilon_0)$.
6. **Peso:** $w_k = (1 - \pi) + \pi\tilde E_k$ en $W$ y 1 fuera.
7. **Redistribución conservativa:** $V'_k = V_k w_k \dfrac{\sum_W V_i}{\sum_W V_i w_i}$ en $W$; $V'_k = V_k$ fuera.

**Parámetros:**

| | P3 fijo | P3.0 |
|---|---|---|
| $K_{P3}$ (semiancho de la ventana) | 3 planos (±300 nm) | igual |
| $\sigma_s$ (P2 / clásico) | 60.0 / 70.7 nm | igual |
| $\sigma_t$ (P2 / clásico) | 51 / 67 nm ($\sqrt{\sigma_{t,o}^2 + (49\ \text{nm})^2}$, con $\sigma_{t,o}$ = 13.9 / 45.5 nm) | igual |
| $\varepsilon_0$, $\delta$ | 0.05, 0 nm | igual |
| $a_o$ | 1 | $\mathrm{softplus}(\alpha_o)(q/q_{\text{ref},o})^{\gamma_o}$, con $q_{\text{ref}}$ = (1, 10) |
| $\pi$ | **1** | $\mathrm{clamp}(g, 0, 1)\,\mathrm{sigmoid}(\mathrm{MLP}_{7\to16\to1}(\mathbf f))$ |
| parámetros entrenados | 0 | 150 |

**Rasgos de la compuerta de P3.0** (7 por columna):

1. $\log(1 + \text{masa}/100)$;
2. el ancho axial en la ventana;
3. la evidencia máxima de P2 en la ventana;
4. la evidencia máxima del clásico en la ventana;
5. el número de picos de evidencia;
6. $|k_A - k_E|/K_{P3}$;
7. $s$/1000.

**Propiedades exactas** (`test_p3.py`, 7 tests):

- identidad con $g = 0$ o sin evidencia;
- conservación de la masa en $W$;
- donde $V = 0$, $V' = 0$;
- la geometría coincide con `GeometriaEspejo` (también a 40°).

**Lo que no garantiza:** el mismo número de detecciones (sección 5.1 del notebook).

**Origen de las constantes** (ninguna se ajustó mirando los tests 5 y 6 ni la validación):

| constante | valor | de dónde sale |
|---|---|---|
| $\sigma_{s,o}$ | 60.0 / 70.7 nm | $\sigma_{s,o}^2 = \sigma_{\text{loc},o}^2 + \sigma_{\text{aa}}^2$: $\sigma_{\text{loc}}$ = 11.7 nm (P2) y 39 nm (clásico tras la unión), la dispersión de la triangulación calibrada en las imágenes 0–999 del **test 4** (`resultados_p2_union_detectores.md`); $\sigma_{\text{aa}} = \sqrt{60^2 - 11.7^2} \approx 59$ nm, un ancho mínimo contra el aliasing de la evidencia muestreada cada 100 nm en $s'$ (Paso 0: error de lectura < 1 nm desde σ ≈ 60 nm; `diseno_p3_physics_informed.md`) |
| $\sigma_{t,o}$ | 51 / 67 nm | $\sqrt{\sigma_{t,o}^2 + (49\ \text{nm})^2}$, con $\sigma_{t,o}$ = 13.9 / 45.5 nm calibrados en la misma unión (0–999 del test 4) y 49 nm = 2 vóxeles, el radio de la ventana del centro de masa (comentario de `models/p3.py`) |
| $K_{P3}$ | 3 planos | el radio de supresión axial del postproceso (diseño; decisión deliberada de no hacer correcciones globales, que en el Paso 0 creaban errores gruesos) |
| $\varepsilon_0$ | 0.05 | piso de la normalización (diseño, `estado_p3.md`); no se barrió |
| umbrales de la unión | conf ≥ 0.4, snr ≥ 4.5, exclusión 2 px, $r_{\text{dup}}$ 175 / 200 nm | calibrados en 0–999 del test 4 en etapas anteriores |

**Consecuencia:** P3 fijo no tiene parámetros entrenados **propios**, pero sí constantes calibradas en datos simulados (test 4, 0–999) y **depende de dos redes entrenadas**: el volumen $V$ de A45 y los candidatos de la cabeza de P2.

**Entrenamiento de P3.0:**

- pérdida Huber(δ = 50 nm) sobre los TP más λ((z′ − z_A45)/100)², con λ = 0.1;
- Adam con lr 0.01, 30 épocas, lotes de 1024 detecciones;
- semilla 1, índices 2 000 000–2 009 999;
- selección por la pérdida de validación (semilla 2, imágenes 1000–2999);
- corridas `p3_a45_s{0,1}_lam0.1_i0_*`; mejores épocas 3 y 4.

**Pesos aprendidos** (s0 / s1):

| | P2 | clásico |
|---|---|---|
| softplus(α) | 1.77 / 1.81 | 0.84 / 0.94 |
| γ | +0.44 / +0.64 | −0.41 / −0.41 |

**Elección final de P3 fijo:** sección A.11 y E.4.

### D.5 S45

| aspecto | detalle |
|---|---|
| motivación | escenas de una partícula: menos FP e imágenes vacías bien rechazadas |
| arquitectura | la de A45, sin cambios (393 668 parámetros) |
| inicialización | copia de A45 s0 (`mejor.pt`, época 98, sha256 `9a78af5e…a6fe94c`), registrada como `inicializacion.pt`; solo los pesos; el original intacto (verificado) |
| datos | config exacta de la corrida A45 s0; solo cambian `n_emisores_rango` [1, 1], `prob_sin_emisor` 0.15, `ratio_reflejo_rango` [0, 1] y las semillas 12 / 13 / 14 |
| entrenamiento en Hypatia | máximo 20 épocas, parada temprana 4, lr $2\cdot10^{-4}$, paciencia 2, batch 8, 8 workers, ~325 s por época; mejor época 19 (pérdida de validación 0.1620) |
| comparaciones | A, B, C, D, D1, E, E1 (sección 14.1.2 del notebook) |
| criterio | fijado antes de entrenar (E.6) |
| decisión | **no aceptado**: falla la condición 3b |

### D.6 Tabla comparativa de los componentes

| componente | tipo | entrenado | relación con la PSF | rol en el sistema final |
|---|---|---|---|---|
| simulador | física | — | define la PSF | genera los datos |
| A45 | CNN | sí | la invierte implícitamente | localización de los reales y volumen V |
| P2 | CNN | sí | ídem | solo candidatos de reflejo |
| detector clásico | clásico | no | gaussiana aproximada | candidatos de reflejo |
| unión | clásico | no | no | candidatos sin GT |
| fusión D | clásico + geometría | no (calibrada) | no | línea base |
| P3 fijo | física | **no** (sin parámetros propios; constantes calibradas en el test 4; opera sobre A45 y P2, que sí están entrenadas) | no (geometría) | **corrección axial** |
| P3.0 | física + aprendizaje | sí (150) | no | comparación |
| postproceso | clásico | no | no | (x, y, z, conf) |
| multi / single / single-object | probabilístico / clásico | no | no | tracking |
| S45 | CNN | sí | misma PSF | experimental, no aceptado |

---

## E. Experimentos y resultados

### E.0 Conjuntos de evaluación

| conjunto | semilla | tamaño | generado con | uso |
|---|---|---|---|---|
| entrenamiento A45 / P2 | 1 | 2 000 000 | `celula_b45fijo(_p2).yaml`, al vuelo | entrenamiento |
| entrenamiento P3.0 | 1 | índices 2 000 000–2 009 999 | ídem | P3.0 |
| validación | 2 | 1000 (checkpoints); 2000 (índices 1000–2999) | ídem | elección de checkpoints y λ; ablación de P3 (**[val]**, no independiente) |
| test 3 (`test_celula_b45_cerca`) | 3 | 2000 | `celula.yaml` (β ∈ [40°, 50°]) | red A, Etapa 0 |
| test 4 (`test_celula45fijo_b45_cerca`) y su gemelo sin reflejo | 4 | 2000 + 2000 (13 108 emisores, 12 968 evaluables) | `celula_b45fijo.yaml` | factorial A45, P2, unión, P3.0; **0–999: calibración** de la unión y de las σ de P3; control A (gemelo, P3 fijo) |
| tests 5 y 6 (`..._semilla5`, `..._semilla6`) | 5, 6 | 2000 cada uno | ídem | **evaluación final de P3 fijo** (imágenes 1000–1999) |
| tracking multi | 7 / 8 | 20 / 50 secuencias (386 trayectorias y 19 300 puntos GT en la evaluación) | `generar_secuencias_tracking.py` | selección / evaluación |
| tracking single | 9 / 10 | 32 / 80 secuencias de 100 cuadros (7920 cuadros evaluables) | `figuras/tracking_single_sim.py` | selección / evaluación |
| independiente | 11 | secuencias de 1 partícula y grupos | ídem | single-object, variante clásica |
| S45 | 12 / 13 / 14 | — / 1000 (166 vacías) / 2000 | `s45_single.yaml` | entrenamiento / decisión / confirmación (no usada con S45) |

### E.1 ¿Usa A45 el reflejo? (factorial)

- **Objetivo:** probar H1 (A.7).
- **Datos:** test 4 y su gemelo; dos semillas; bootstrap pareado de imágenes.
- **Fuente:** `resultados_a45_espejo.md`, `figuras/a45_espejo/`. **[conf]**

| red, semilla, test | recall | precisión | Jaccard | RMSE z global [nm] | RMSE lateral [nm] |
|---|---|---|---|---|---|
| A45 s0, con reflejo | 0.7968 | 0.9553 | 0.7681 | 73.8 | 21.25 |
| A45 s1, con reflejo | 0.7973 | 0.9519 | 0.7664 | 74.3 | 21.42 |
| A45_sin s0, con reflejo | 0.7815 | 0.7256 | 0.6032 | 74.2 | 21.27 |
| A45_sin s0, sin reflejo | 0.7992 | 0.9639 | 0.7760 | 73.0 | 21.07 |
| A (β 40–50°), con reflejo | 0.7507 | 0.9515 | 0.7230 | 79.4 | 21.35 |

| efecto, RMSE z pareado [nm] (promedio de semillas) | resultado |
|---|---|
| diagonal | **+2.18 [+0.57, +3.77]** |
| I(A45) | +1.31 [−0.37, +2.98] |
| interacción | −1.62 [−2.42, −0.80] |

**Interpretación.** La red no extrae información axial del reflejo; lo descuenta parcialmente como fondo estructurado. La interacción negativa no es una ganancia: la luz del reflejo perjudica menos a A45 que a A45_sin.

**Limitación.** Con dos semillas, la variabilidad entre entrenamientos (1–3 nm) es del orden de los efectos.

### E.2 Complementariedad y fusión D

- **Fuentes:** `resultados_fusion_espejo.md` (red A, test 3) y `resultados_fusion_espejo_a45.md` (test 4). **[conf]**
- **Red A, sobre los mismos emisores** (cobertura 53 %, 1.4 % de pares incorrectos): RMSE z 62.2 → **33.3 nm** (−29.0 [−32.3, −25.5]). La triangulación sola da 36.1 nm.
- **Precisión de cada fuente** (pares correctos, σ robusta): red 47 nm, triangulación 18 nm y fusión 17 nm (teórica 19.8 nm).
- **Global** (TP del cilindro): 78.1 → 67.8 nm, con el Jaccard igual.
- **Con A45:** ganancia de D sobre los mismos emisores de −21.7 [−24.1, −19.4] (s0) y −22.1 [−24.5, −19.6] (s1) nm. Globalmente, RMSE z de los TP 73.5 → 65.7 (s0) y 74.6 → 66.5 (s1).
- **Control sin reflejo:** D − A = +0.015 nm [−0.000, +0.035]. **La mejora depende de ver el reflejo.**

### E.3 P2 y la unión de detectores

- **Fuentes:** `resultados_p2_vs_a45.md`, `resultados_p2_fusion_hibrida.md`, `resultados_p2_union_detectores.md`. Test 4. **[conf]**

| | P2 (cabeza) | detector clásico |
|---|---|---|
| precisión (reflejos) | 0.995 / 0.997 | 0.826 / 0.827 |
| recall de los visibles | 0.929 / 0.919 | 0.729 / 0.730 |
| recall de todos los reflejos en el FOV | 0.51 | 0.50 |
| RMSE lateral (mismos reflejos) | 21 nm | 42 nm |
| FP por imagen | 0.017 / 0.010 | 0.69 |

**Costo en los reales:** P2 − A45 = −3.3 / −2.6 puntos de recall y de Jaccard, y +3.3 / +3.9 nm de RMSE z sobre los mismos emisores.

**Unión** (A45 + {P2 ∪ clásico} + D):

- cobertura 67.4 / 67.2 %;
- RMSE z de los TP 60.3 / 61.7 nm, frente a 65.7 / 66.5 de A45 + Dcl (−5.48 [−6.47, −4.53] / −4.87 [−5.76, −3.97]);
- los errores gruesos no cambian (108 / 115).

### E.4 P3.0, ablación y P3 fijo

**Validación** (semilla 2, 2000 imágenes, `ablacion_p3_fijo_vs_aprendido.md`) **[val]**. Es la misma validación con la que se eligieron λ (0.1 frente a 1.0) y la época de P3.0, así que esta ablación es un **resultado de validación**, no una confirmación independiente: P3.0 está, por construcción, en su mejor punto sobre estos datos.

| variante | RMSE z de los TP [nm] (s0 / s1) | Jaccard | gruesos |
|---|---|---|---|
| A45 | 74.77 / 74.97 | 0.7676 / 0.7625 | 243 / 262 |
| P3 fijo | 56.50 / 57.47 | 0.7730 / 0.7690 | 202 / 209 |
| P3 fijo + $a_o$ entrenada | 56.46 / 57.25 | 0.7733 / 0.7690 | 203 / 209 |
| P3.0 | 56.46 / 57.25 | 0.7733 / 0.7690 | 203 / 209 |

**Diferencias pareadas:**

- **P3 fijo − A45:** −18.28 [−19.54, −17.15] / −17.50 [−18.71, −16.36] nm;
- **P3.0 − P3 fijo:** −0.03 [−0.35, +0.27] / −0.22 [−0.47, −0.02] nm.

**Tests 5 y 6** (imágenes 1000–1999; `resultados_p3_fijo.md`, `figuras/p3/p3_fijo_evaluacion.csv`) **[conf]**: Tabla A de `resumen_general_proyecto.md`. Es la **evidencia independiente** tanto de la mejora de P3 fijo como de la equivalencia P3 fijo ≈ P3.0. Recall y precisión de P3 fijo: 0.811–0.813 y 0.955–0.959 (test 5); 0.788–0.790 y 0.949–0.953 (test 6).

**Diferencias pareadas** (5 s0 / 5 s1 / 6 s0 / 6 s1):

| frente a | ΔRMSE z [nm] | ΔJaccard |
|---|---|---|
| A45 | −18.98 [−20.74, −17.31] / −18.18 [−19.76, −16.61] / −16.03 [−17.74, −14.37] / −16.08 [−17.73, −14.38] | +0.0054 / +0.0040 / +0.0059 / +0.0048 |
| A45 + unión + D | −6.01 / −6.45 / −4.91 / −4.75 (todos los IC < −3.3) | +0.0054 [0.0030, 0.0080] / +0.0040 [0.0019, 0.0064] / +0.0042 [0.0016, 0.0069] / +0.0042 [0.0019, 0.0068] |
| P3.0 | +0.17 [−0.23, 0.56] / −0.26 [−0.71, 0.07] / +0.05 [−0.29, 0.46] / +0.02 [−0.18, 0.23] | −0.0003 / −0.0007 [−0.0013, −0.0001] / 0.0000 / −0.0006 |

**RMSE lateral:** de 20.5 a 22.1 nm, con |Δ| < 0.2 nm entre sistemas.

**Qué mide el «RMSE z de los TP».** Solo entra un emisor emparejado con $|dz| \le 300$ nm, así que la métrica no ve los errores gruesos y cada sistema la calcula sobre **sus propios** TP (conjuntos casi iguales, pero no idénticos). No equivale al RMSE global sin restricción. El control B (abajo) la complementa sobre los mismos emisores.

**Control sin reflejo** (test 4 sin reflejo, P3.0, imágenes 1000–1999; `resultados_p3.md`): ΔRMSE z +0.18 [+0.05, +0.34] / +0.08 [−0.13, +0.28] nm y ΔJaccard 0.0000 / −0.0003. En el bloque de 24 imágenes del notebook (sección 9), P3 fijo = A45 bit a bit.

**Control A: P3 fijo en las 2000 imágenes del gemelo sin reflejo** **[rev · exploratorio]** (`figuras/revision/control_a_*.csv`, `revision_metodologica_final.md` §2.1). Inferencia de `infer_p3.py --modo fijo` sin cambiar nada:

| P3 fijo − A45 (s0 / s1) | resultado |
|---|---|
| detecciones / TP / FP | 0 / 0 / 0 · −1 / −1 / 0 |
| RMSE z de los TP | **+0.11 [+0.04, +0.20]** / +0.04 [−0.06, +0.15] nm |
| RMSE z sin restricción, mismos emisores | +0.04 [+0.01, +0.07] / +0.04 [+0.01, +0.08] nm |
| errores gruesos (mismos emisores) | 0 / +1 |
| imágenes cuya salida cambia | 48 / 52 de 2000 (2.4 / 2.6 %), **todas por candidatos espurios del detector clásico** (P2: 5–6 falsos en todo el test) |
| emisores cuyo error mejora / empeora | 19 / 33 · 22 / 34; $\lvert\Delta z\rvert$ máx. ~250 nm |

**Lectura:** sin luz de reflejo no hay ganancia, así que la mejora con reflejo necesita los reflejos reales. Pero «P3 fijo = A45 sin reflejo» solo vale en el bloque de 24 imágenes: en el test completo, los candidatos espurios del clásico cambian ~2.5 % de las imágenes y cuestan en promedio +0.04 a +0.2 nm.

**CPU frente a GPU** (P3 fijo, s0): ΔRMSE z de −0.03 y −0.11 nm.

**Limitaciones:**

- el test 4 se usó en etapas previas; la prueba independiente son los tests 5 y 6;
- los hiperparámetros ($\sigma_s$, $\sigma_t$, $\varepsilon_0$, $K_{P3}$) vienen del diseño y de la calibración de la unión en el test 4 (D.4); $\varepsilon_0$ y $K_{P3}$ no se barrieron;
- solo simulación.

**Control B: los mismos emisores** **[rev]** (`figuras/revision/control_b_*.csv`, `revision_metodologica_final.md` §2.2). Tests 5 y 6, imágenes 1000–1999, A45 / A45 + unión + D / P3 fijo sobre dos conjuntos idénticos para los tres: los TP comunes (TP en los tres) y los asociados comunes (asociación de dos pasos en los tres; admite $|dz| > 300$ nm). Cifras 5 s0 / 5 s1 / 6 s0 / 6 s1:

| métrica | A45 | unión + D | P3 fijo |
|---|---|---|---|
| RMSE z, TP comunes (5211–5227 / 5052–5059 emisores) | 73.2 / 73.2 / 74.0 / 73.9 | 60.2 / 61.4 / 62.8 / 62.5 | 53.9 / 55.0 / 57.4 / 57.4 |
| RMSE z sin restricción, asociados comunes (5176–5326) | 228.5 / 212.6 / 224.0 / 260.4 | 224.8 / 208.9 / 220.3 / 257.4 | 221.3 / 206.9 / 219.5 / 256.0 |
| mediana de $\lvert dz\rvert$ | 35.0 / 34.1 / 33.6 / 32.9 | **14.1 / 14.3 / 14.2 / 15.0** | 18.0 / 17.6 / 17.6 / 17.9 |
| fracción $\lvert dz\rvert$ > 300 nm | 0.0201 / 0.0182 / 0.0216 / 0.0239 | 0.0201 / 0.0182 / 0.0205 / 0.0236 | 0.0173 / 0.0161 / 0.0191 / 0.0209 |

- **Sobre los mismos TP** las diferencias son las originales (P3 − A45 de −16.5 a −19.3 nm; P3 − D de −5.1 a −6.4 nm; todos los IC < 0).
- **Sin restricción** el RMSE está dominado por el ~2 % de errores gruesos: P3 − A45 de −4.4 a −7.2 nm (IC < 0) y P3 − D de −0.8 a −3.5 nm (un IC incluye el 0).
- **La fusión D tiene menor mediana de $|dz|$** que P3 fijo (+2.8 a +3.9 nm a favor de D, IC > 0): en el error típico la triangulación dura es más precisa; P3 fijo gana en el RMSE (menos errores de 60–300 nm) y en los gruesos (−7 a −15 frente a D).

### E.5 Tracking

Sección F.

### E.6 S45

- **Fuente:** `resultados_s45.md`, `figuras/s45/`. Validación, semilla 13. **[conf]**, salvo E1 **[expl]**.

| | recall | precisión | imágenes correctas | FP / imagen | RMSE lateral | RMSE z | $\lvert dz \rvert$ > 300 nm |
|---|---|---|---|---|---|---|---|
| A: A45 | 0.938 | 0.934 | 0.910 | 0.055 | 19.0 | 59.5 | 1.64 % |
| B: A45 ≤ 1 detección | 0.930 | 0.970 | 0.938 | 0.024 | 18.6 | 58.6 | 1.90 % |
| C: A45 + P3 fijo | 0.939 | 0.934 | 0.910 | 0.055 | 18.9 | 46.7 | 1.51 % |
| D: S45 | 0.940 | 0.962 | 0.936 | 0.031 | 18.9 | 61.1 | 1.64 % |
| D1: S45 ≤ 1 detección | 0.938 | 0.980 | 0.948 | 0.016 | 18.9 | 61.1 | 1.51 % |
| E: S45 + P3 fijo | 0.942 | 0.962 | 0.938 | 0.031 | 19.0 | 48.3 | 1.63 % |
| *E1: S45 + P3 fijo ≤ 1 detección* | *0.940* | *0.980* | *0.950* | *0.016* | *18.9* | *48.2* | *1.51 %* |

| condición del criterio | resultado | ¿cumple? |
|---|---|---|
| 1. D1 − B ≥ +0.01, IC > 0 | +0.010 [+0.003, +0.019]: **exactamente 10 imágenes de 1000** (0.948 − 0.938; en la tabla, 0.010000000000000009 por redondeo binario) | sí, **por igualdad** con el umbral: una imagen menos y no se cumpliría |
| 2. recall D1 − B ≥ −0.01 | +0.007 [−0.001, +0.017] | sí |
| 3a. RMSE z D − A ≤ +5 nm | +1.6 [−1.9, +5.1] | sí |
| 3b. límite superior del IC de la fracción $\lvert dz \rvert$ > 300 nm (D − A) ≤ +0.005 | −0.00002 [−0.0063, **+0.0062**] | **no** |

**Test de semilla 14** (solo las líneas base, sin S45):

| | imágenes correctas | RMSE z |
|---|---|---|
| A | 0.905 | 63.3 nm |
| B | 0.927 | — |
| C | — | 51.9 nm |

C − A = −11.4 nm [−13.9, −9.5]. P3 baja la $z$ solo con reflejo: visible 64.9 → 46.8 nm, débil 61.8 → 57.1 nm, sin luz 58.2 → 58.3 nm.

**Interpretación.**

- **Qué aporta S45:** mejora la detección (+0.026 [0.014, 0.039] imágenes correctas frente a A; 0 FP en 166 imágenes vacías), pero no la $z$.
- **Por qué falla la 3b:** con ~13 errores gruesos en 795 emisores, el IC es más ancho que el margen. Es falta de potencia, no evidencia de daño, pero el criterio exigía descartarlo.
- **E1** indica que P3 es compatible con S45 (E1 − D1: −12.9 nm). Se calculó después de ver la validación y P3 no se recalibró para S45.

**Qué conocimiento aportó.**

1. Una regla de inferencia (B) ya da la mayor parte de la mejora de la detección.
2. La mejora axial no viene del entrenamiento especializado, sino de P3.
3. **Tamaño para resolver la condición 3b** (estimación, no un cálculo de potencia formal). Supuestos: el semiancho $h$ del IC pareado escala como $1/\sqrt n$ (imágenes i.i.d., la misma tasa de eventos ~1.6 % y la misma varianza por emisor), la diferencia verdadera es 0 y la aproximación normal vale. Con $h_0$ = 0.625 puntos (IC [−0.63, +0.62]) en $n_0$ = 795 emisores, $n(h) = n_0 (h_0/h)^2$. Para que el límite superior quede ≤ +0.5 puntos con probabilidad (potencia) $P$ hace falta $h \le 0.5/(1 + z_P/1.96)$, con $z_P$ el cuantil normal de $P$: con 80 % de potencia, $h$ ≤ 0.35 → **~2500 emisores evaluables**; con 90 %, $h$ ≤ 0.30 → ~3450; con $h$ = 0.25 (≈ 97.5 %), ~5000. La cifra «~5000» de versiones anteriores es este último caso; cualquiera de estos tamaños exige un **conjunto nuevo**, no ampliar la validación ya vista.

### E.7 Resultados negativos que motivaron decisiones

| resultado negativo | decisión que motivó | fuente |
|---|---|---|
| la red A no usa el reflejo (control sin reflejo) | fijar β (A45) | `resultados_celula.md` |
| A45 tampoco lo usa (H1 rechazada) | integración explícita de la geometría | `resultados_a45_espejo.md` |
| la triangulación sin compuerta es catastrófica en los pares incorrectos | usar la PSF para el emparejamiento (D) y la reponderación (P3) | `resultados_tracking_3d.md`, `resultados_fusion_espejo.md` |
| P2 pierde recall en los reales | P2 solo como detector de reflejos | `resultados_p2_vs_a45.md` |
| P2 + D e híbrido sin ganancia global | unión de detectores | `resultados_p2_fusion_hibrida.md` |
| el aprendizaje de parámetros adicionales de P3 no aporta (validación [val] y tests 5 / 6 [conf]) | P3 fijo | `ablacion_p3_fijo_vs_aprendido.md`, `resultados_p3_fijo.md` |
| la red v2 empeora en v1 | mantener la PSF fija de referencia | `resultados_celula_v2.md` |
| ningún ajuste de la pupila explica Yeast6_1 | no cambiar la PSF; calibrar con perlas | `resultados_calibracion_pupila.md`, `resultados_psf_esferica_yeast6_1.md` |
| S45 no cumple el criterio | conservar A45 | `resultados_s45.md` |
| single no llega a precisión 0.95 con espurias | documentado; no se cambió el algoritmo después de la evaluación | `resultados_tracking_single.md` |

---

## F. Tracking de partículas

### F.1 Fundamentos comunes

- **Movimiento:** browniano, $\Delta r_e\sim\mathcal N(0, 2D_{\text{dif}}\Delta t)$, con paso $= \sqrt{2D_{\text{dif}}\Delta t}$: 63 nm con $D_{\text{dif}}$ = 0.02 µm²/s y 200 nm con $D_{\text{dif}}$ = 0.2 µm²/s, a $\Delta t$ = 0.1 s. ($D_{\text{dif}}$ es la difusión; «D» a secas, en «A45 + unión + D», es la fusión geométrica.)
- **Medida:** un error gaussiano por eje $\sigma_e$. P3 y A45 no dan incertidumbre por detección, así que $\sigma$ es global: (15.4, 15.7, 72.0) nm, el RMS de los TP de los dos modelos juntos en la selección. **La misma $\sigma_z$ = 72 nm se usa para A45 y para P3**, aunque por separado serían 79.9 y 63.1 nm.
- **Costo:** el $\chi^2$ del residuo con varianza $2\sigma_e^2 + g\,\text{paso}^2$ (sección 12.0 del notebook).
- **Asignación:** algoritmo húngaro sobre la matriz aumentada de Jaqaman (`tracking/enlace.asignacion_lap`): nacimientos y pérdidas con costo $r_\chi^2$, y la asociación fuera de compuerta prohibida.
- **Huecos:** la cascada por antigüedad y `max_gap`.
- **Fragmentación:** una pista que pierde más de `max_gap` cuadros termina y la partícula sigue con otra pista. **Cambio de identidad:** una pista salta a otra partícula.
- **Métricas** (`localizacion/metricas_tracking.py`, `tracking/metricas.py`): ISBI α / β (Chenouard 2014, ε = 150 nm en $(x, y, 0.5z)$), JSC, JSC de pistas, cambios de identidad y fragmentación por pista, cobertura, partículas seguidas, y RMSE de los TP y en las pistas.
- **Videos sintéticos:** 96 × 96 px, 10 Hz, exposición = $\Delta t$ sin subpasos, la célula y el espejo de A45. Multi: 50 cuadros y 4–12 partículas. Single: 100 cuadros y 1 partícula.

### F.2 Multipartícula (`localizacion/tracking_3d.py`)

**Selección** (semilla 7): rejilla de movimiento {browniano, velocidad constante} × `max_gap` {0, 2, 5, 10} × `largo_min` {1, 5, 8} × $r_\chi$ {3.37, 4.59}, con el criterio β ISBI medio. Elegido: browniano, `max_gap` = 10, `largo_min` = 8, $r_\chi$ = 4.59.

**Evaluación** (semilla 8, 50 secuencias; `resultados_tracking_p3.md`) **[conf]**:

| métrica | A45 | P3 fijo | P3 − A45 [IC] |
|---|---|---|---|
| recall / precisión | 0.787 / 0.964 | 0.791 / 0.966 | |
| RMSE z de los TP | 71.2 | 51.8 | |
| RMSE z en las pistas | 68.2 | **48.9** | −19.2 [−21.8, −16.6] |
| RMSE 3D en las pistas | 70.8 | 52.7 | −18.2 [−20.5, −15.7] |
| α ISBI | 0.586 | 0.627 | +0.041 [0.033, 0.049] |
| cambios de identidad por pista | 0.430 | 0.415 | −0.016 [−0.062, 0.026] |
| fragmentación por pista | 1.84 | 1.78 | −0.054 [−0.117, 0.008] |
| partículas seguidas | 0.553 | 0.553 | 0.000 [−0.021, 0.020] |

**Por $D_{\text{dif}}$:**

| $D_{\text{dif}}$ [µm²/s] | RMSE z en las pistas, A45 → P3 | α, A45 → P3 | cambios de identidad por pista (A45 / P3 / GT + tracker) |
|---|---|---|---|
| 0.02 | 67.7 → 47.7 nm | 0.607 → 0.654 | 0.10 / 0.09 / 0 |
| 0.2 | 68.6 → 50.2 nm | 0.565 → 0.599 | 0.76 / 0.74 / 0.57 |

**Separación localización / asociación.** Con el oráculo de identidad, la mejora de α es la misma (+0.041): toda la ganancia es de localización. En los encuentros cercanos en $z$, los cambios de identidad (~12 por 100 cuadros) son los mismos con el GT exacto: son límites del enlace browniano a $D_{\text{dif}}$ = 0.2.

**Alcance de «la asociación no cambia».** Se obtuvo con **una $\sigma_z$ común** (72 nm) para los dos modelos, de modo que el tracker no «sabe» que la $z$ de P3 es mejor y sus compuertas en $z$ son idénticas. La prueba de sensibilidad con la $\sigma$ propia de cada modelo (79.9 / 63.1 nm; `tracking_p3_sensibilidad_sigma.csv`) da las mismas conclusiones, pero sigue siendo **este** régimen: σ lateral ≈ 15 nm frente a pasos de 63–200 nm y 4–12 partículas en 96 px, donde $x, y$ ya resuelven casi toda la asociación. **No se puede afirmar** que una mejor $z$ nunca mejore la asociación: en escenas más densas, con más superposición lateral, con $D_{\text{dif}}$ mayor o con una incertidumbre por detección, podría hacerlo; no se probó.

**Limitaciones:**

- el paso usa el **$D_{\text{dif}}$ verdadero** de cada secuencia;
- $\sigma$ es global;
- no hay parpadeo ni fotoblanqueo;
- un solo par A45 / P2 (s0).

### F.3 Un emisor único: modo single (`localizacion/tracking_single.py`)

**Por qué no es la detección de mayor confianza.** Elegir por cuadro ignora la continuidad temporal. Una espuria brillante o persistente gana un cuadro y la trayectoria salta. La asociación debe ser **global**.

**Modelo:**

- **Estados:** cada cuadro toma una detección o ninguna.
- **Movimiento:** browniano entre detecciones aceptadas, con una compuerta lateral $\chi^2_{xy} < 4.29^2$.
- **$z$:** una mezcla robusta $(1 - \varepsilon_z)\mathcal N + \varepsilon_z/Z$.
- **Espurias:** uniformes en el volumen, con $n_c$ por cuadro.
- **Evidencia por detección** (log razón de verosimilitud acotada a ±4):
  - el brillo: densidades de log conf estimadas en la secuencia;
  - el espejo: (a) hay una mancha en su recta epipolar del lado del espejo; (b) penalización si parece el reflejo de algo más brillante. Solo depende de $\varphi$.
- **Puntaje:** la log-verosimilitud frente a «todo espurio».
- **Algoritmos:**
  - Viterbi para el camino óptimo;
  - forward–backward para la posterior de cada detección: si $P_{\text{loc}}$ < 0.9, el cuadro queda como **hueco ambiguo**;
  - EM duro en dos pases con 4 reinicios.

**Evaluación** (semilla 10, 80 secuencias, 7920 cuadros; `resultados_tracking_single.md`) **[conf]**:

| A45 | cobertura | precisión de identidad | RMSE lateral / z [nm] |
|---|---|---|---|
| natural: single | 0.929 | 0.999 | 22.0 / 219 |
| natural: oráculo | 0.930 | 1 | 22.0 / 229 |
| natural: máx. conf | 0.927 | 0.991 | 22.1 / 236 |
| perturbado: single | **0.577** | **0.706** | 17.7 / 129 |
| perturbado: pista más larga (multi) | 0.281 | 0.365 | 19.1 / 86 |
| perturbado: máx. conf | 0.238 | 0.250 | 22.3 / 164 |
| perturbado: single sin espejo | 0.471 | 0.592 | 17.7 / 120 |

- **Evidencia del espejo:** +0.106 [0.055, 0.161] de cobertura y +0.114 [0.053, 0.181] de precisión.
- **P3 − A45:** cobertura −0.006 [−0.022, 0.002]; RMSE z −3.4 [−6.4, −2.0] nm (natural) y −7.6 [−15.3, −4.1] (perturbado).
- **Criterio no cumplido:** precisión de identidad ≥ 0.95 con espurias; se obtuvo **0.71** (0.88–0.90 en el conjunto de selección, chico y optimista). Falla sobre todo con $D_{\text{dif}}$ = 0.2 frente a señuelos lentos y persistentes (0.56).
- **Lectura correcta:** la cobertura comparable al oráculo (0.929 frente a 0.930) es **solo** el caso natural, sin espurias añadidas, donde A45 casi no da espurias y la asociación es fácil. Con ~7 espurias por cuadro single es mucho mejor que las reglas ingenuas, pero **no** alcanza la calidad pedida.

### F.4 Single-object (`localizacion/tracking_objeto.py`)

**Por qué seguir el centro de luz.** Cuando una estructura produce varias manchas, y A45 da una detección por mancha, la «posición» de la partícula no es ninguna detección individual.

**Algoritmo:**

1. la asociación de single con `radio_ambiguedad` = $r_{\text{grupo}}$ = 5 px;
2. el grupo: las detecciones a ≤ 5 px de la elegida;
3. el centroide iterativo de la imagen (`seguimiento_clasico.centroide`, $r_{\text{luz}}$ = 6 px, fondo del anillo [9, 14] px), sembrado en el centro ponderado del grupo;
4. huecos si no converge o se aleja más de $r_{\text{grupo}}$ (imagen ambigua), o si un posible reflejo cae en la región (con una compuerta geométrica conservadora $L = 2\cos\beta(s\cos\beta + z\sin\beta)$ en el borde inferior del rango);
5. la $z$ solo como diagnóstico, sin promediar.

**Escalas:** fijadas con la distribución bimodal de distancias de las detecciones al centro de luz en Yeast6_1: el objeto a 0–4 px y el halo a ≥ 6 px.

**Validación** (semilla 11, `figuras/single_objeto/`) **[conf]**:

| conjunto | método | ¿ROI manual? | cobertura | precisión | RMSE lateral | distancia mediana |
|---|---|---|---|---|---|---|
| emisores puntuales (32 secuencias, 3198 cuadros; GT = el emisor) | single A45 / P3 | no | 0.943 / 0.945 | 1.000 | 22.9 / 22.8 nm | 17 nm |
| | single-object A45 / P3 | no | 0.755 / 0.757 | 0.857 | 65.4 / 65.5 nm | 59 nm |
| | centroide clásico $r$ = 6 | **sí** (GT del cuadro 0 desplazado ≤ 2 px, simulada) | 0.659 | 0.712 | 72.2 nm | 82 nm |
| grupos de 2–3 emisores (12 secuencias de 40 cuadros; GT = centro de luz ponderado por fotones) | single A45 / P3 | no | 0 / 0 | 0 | — | 252 / 264 nm |
| | single-object A45 / P3 | no | 0.910 / 0.904 | 0.965 / 0.964 | 41.3 / 41.3 nm | 27 nm |
| | centroide clásico $r$ = 6 | **sí** | **0.979** | **0.981** | 46.5 nm | 28 nm |

**Cómo leerla:**

- **La línea base clásica cubre más en los grupos** (0.98 frente a 0.91) porque no pasa por la asociación, pero necesita que alguien marque la ROI inicial y en esta prueba no hay espurias ni otras estructuras que la desvíen. Single-object no necesita ROI: identifica el objeto por la asociación de single y deja hueco (6 %) cuando la región es ambigua.
- **Single no estima el centro del grupo porque resuelve otro problema:** su modelo es «un emisor puntual + espurias», así que elige **una** detección por cuadro, la de un emisor del grupo (mediana 250 nm del centro de luz). Su cobertura 0 en los grupos no es un fallo de single sino una pregunta distinta; con emisores puntuales es el mejor (0.94).
- **Single-object localiza peor un emisor puntual** (65 nm) porque el centro de luz lo sesgan los anillos, el halo del reflejo y el fondo; con un emisor puntual hay que usar single.

### F.5 Por qué tres modos

Cada modo responde a una hipótesis distinta sobre la escena (notebook, sección 14.5):

- **multi** fragmenta un objeto multimancha (~35 pistas en Yeast6_1);
- **single** es el mejor con un emisor puntual, pero sigue una mancha de un grupo;
- **single-object** reporta un centro de luz, que sesga la posición de un emisor puntual (anillos, halo).

La elección del modo es una declaración del usuario sobre el **modelo de la escena**.

---

## G. Análisis de los errores axiales **[expl]**

**Fuente:** `resultados/resultados_errores_axiales_single.md`, `figuras/errores_axiales/`, notebook sección 14.1.3. Son las 80 secuencias de evaluación del modo single (semilla 10), con detección natural. Es **posterior** a la evaluación confirmatoria y sobre sus mismos datos.

**Método:**

- se volvió a correr la inferencia congelada para obtener los volúmenes $V$ y $V'$; reproduce bit a bit las 7787 + 7787 detecciones guardadas;
- se regeneraron las imágenes con el simulador (bit a bit) para calcular $\Delta\chi^2(z) = \sum_{ij} (\mu_{ij}(z) - \mu_{ij}(z_{GT}))^2/(\mu_{ij}(z_{GT}) + \sigma^2_{\text{lect}})$, con el real + reflejo y con el real solo.
- **Unidades** (comprobadas en el código): $\mu$ en fotoelectrones por píxel (fondo exacto + PSF recortada × fotones) y $\sigma^2_{\text{lect}} = (\sigma_r^2 + 1/12)\,g^2$ en e⁻² (`simulador._var_lectura_e2`: ruido de lectura y de cuantización en ADU² pasados a e⁻²). $\Delta\chi^2$ es adimensional. Es la distancia de Mahalanobis al cuadrado entre las dos imágenes esperadas, con todo lo demás ($x$, $y$, fotones, fondo, geometría) fijo en su valor verdadero.

### G.1 Clasificación de los 7920 cuadros (P3 fijo + single)

| clase | cuadros | % | A45 + single |
|---|---|---|---|
| correcto (≤ 150 nm lateral y $\lvert dz \rvert$ ≤ 300 nm) | 7194 | 90.8 | 7183 |
| detección (ninguna detección del emisor) | 555 | 7.0 | 557 |
| error grande de localización (la única detección del emisor tiene $\lvert dz \rvert$ > 300 nm) | 164 | 2.1 | 173 |
| asociación (había una detección buena y el tracker eligió otra cosa) | 7 | 0.09 | 7 |

**Los errores grandes se dividen así:**

- 54 tienen un máximo secundario del volumen a ≤ 300 nm de la verdad (solo 7 sobre el umbral 0.4);
- 110 no tienen alternativa.

### G.2 Dependencia con la profundidad y con los fotones

- **Profundidad:** los errores grandes se concentran en $z < -2$ µm (14 % de los cuadros, frente a ≤ 2 % en el resto); 16–17 % de las detecciones laterales en el informe.
  - Ese extremo es el lado compacto de la PSF y está poco representado en el entrenamiento (2.8 % de los emisores).
  - La red nunca predice $z$ < −2.33 µm (A45) o −2.37 µm (P3).
  - En $z < -2$ µm **todos** los errores grandes van hacia arriba (74 de 74). **Esa dirección está condicionada por el borde del rango:** los emisores evaluables tienen $z_{GT} \ge -2.5$ µm, los planos de la red terminan en −2.7 µm y en estas secuencias A45 nunca predice por debajo de −2.33 µm; un error de más de 300 nm **hacia abajo** desde $z_{GT} < -2$ µm caería por debajo de −2.3 µm, donde la red no pone detecciones. Con $z_{GT} < -2.03$ µm un error hacia abajo de 300 nm ya es imposible. Por eso «todos hacia arriba» no es, por sí solo, evidencia de un sesgo físico ni de una ambigüedad de la PSF: es en buena parte una consecuencia de la ventana de predicción.
- **Fotones:** con ≥ 2500 fotones, 0.1 % de errores grandes y 0.03 % de huecos; con menos, 8.2 % y 28.8 %. A igualdad de fotones, $z < -2$ µm falla más: 42 % frente a 7 % con 1000–1500 fotones.

### G.3 Máximos secundarios, el reflejo y la ventana de P3

**Perfil del volumen:**

- en los errores moderados (300–600 nm), un pico de confianza alta corrido ~400 nm: es el mismo emisor con una $z$ sesgada;
- en los saltos (> 600 nm), casi no hay masa cerca de la verdad.

**Evidencia del reflejo en la ventana:** en el 81 % de los cuadros correctos con reflejo visible y en el 36 % con reflejo débil.

**Por qué P3 no corrige los 164 errores grandes:**

- en 155 no hay evidencia del reflejo (un emisor débil tiene un reflejo aún más débil, recortado y desenfocado);
- en 8, la evidencia estaba fuera de la ventana: una ventana más ancha rescataría como mucho 8 de 164;
- en 1 (secuencia 9, cuadro 10), una mancha clásica desplazada ~400 nm a lo largo de la recta epipolar **confirmó la $z$ equivocada**.

### G.4 Distinguibilidad

En el 93 % de los cuadros con error grande existe una $z$ a ≥ 300 nm de la verdad con $\Delta\chi^2 < 25$ (real + reflejo). En una muestra de cuadros correctos pasa en el 27 %.

**Qué significa un valor de $\Delta\chi^2$.** Para dos hipótesis simples con ruido gaussiano de igual covarianza, el error del test ideal con priors iguales es $\Phi(-\sqrt{\Delta\chi^2}/2)$: 31 % con $\Delta\chi^2$ = 1, 16 % con 4, 6.7 % con 9, 2.3 % con 16 y **0.6 % con 25**. Por lo tanto:

- **$\Delta\chi^2 < 25$ no implica una confusión probable.** Solo dice que un observador ideal se equivocaría en más del 0.6 % de los casos en ese par de profundidades. «Confusión probable» (≳ 30 %) corresponde a $\Delta\chi^2 \lesssim 1$.
- **Los valores medidos:** en los cuadros gruesos, la mejor alternativa a ≥ 300 nm tiene $\Delta\chi^2$ mediano de 6.8 (error pareado ideal ~10 %); en $z < -2$ µm, 5.0 (~13 %); en los cuadros de control correctos, 96 (~10⁻⁶). Son cuadros de **información baja** frente a los de control, no de confusión probable.
- **La $z$ que eligió la red está más lejos de ser indistinguible:** su $\Delta\chi^2$ frente a la verdad tiene mediana 16 en los gruesos (9.5 en $z < -2$ µm, 23 fuera; error pareado ideal ~2 %, ~6 % y ~1 %). Un estimador ideal rechazaría en la mayoría de los casos la $z$ que dio la red. Eso apunta a que **una parte de los errores es algorítmica** (subóptima frente al modelo), no solo falta de información.
- **Advertencias:** es un indicador pareado (con muchas $z$ alternativas, la probabilidad de caer en alguna es mayor que la pareada); fija $x$, $y$, fotones y fondo en su valor verdadero, lo que **sobrestima** la distinguibilidad frente a un estimador que debe estimarlos; y no incluye el prior de la célula ni la información temporal, que la **aumentarían**.

**Interpretación:** los errores grandes se concentran donde la imagen informa menos (fotones bajos, Δχ² bajos), pero **no está demostrado un límite físico**: con estas cifras no se puede separar cuánto es falta de información y cuánto es un estimador subóptimo.

**Limitación algorítmica en el borde inferior:** a igual $\Delta\chi^2$, la red falla de 2.8 a 3.8 veces más en $z < -2$ µm que entre −2 y −1.5 µm. Es un exceso de ~28 cuadros (0.36 % de los evaluables, 17 % de los errores grandes). Separar sus causas (borde del rango de entrenamiento, pocos ejemplos, lado compacto) exigiría reentrenar.

### G.5 Métricas globales y condicionadas: −3.4 nm frente a −9.6 nm

| métrica de P3 − A45 (modo single) | A45 → P3 [nm] | Δ [IC] | tipo |
|---|---|---|---|
| RMSE z de los cuadros correctos en el plano (todos) | 219.4 → 216.0 | **−3.4 [−6.4, −2.0]** | global, **[conf]** |
| RMSE z con $\lvert dz \rvert$ ≤ 300 nm | 76.3 → 66.7 | **−9.6 [−13.7, −6.0]** | condicionada, **[expl]** |
| mediana de $\lvert dz \rvert$ | 33.5 → 23.9 | −9.6 [−13.0, −6.1] | descriptiva, **[expl]** |
| fracción $\lvert dz \rvert$ > 300 nm | 0.0238 → 0.0226 | −0.0012 | descriptiva |

**Cómo leerlas:**

- **La global incluye el ~2 % de errores grandes** (~4 µm algunos), que P3 no toca y que dominan la RMSE (~220 nm): diluye la mejora.
- **La condicionada elige el subconjunto por el propio error**, así que no es confirmatoria. Muestra **dónde** actúa P3: el error típico.
- **El «+9.6 nm» de la tabla de comparaciones de `resultados_tracking_single.md`** es otra cosa: oráculo − single. No mide P3 y lo producen 2–3 cuadros con ~4 µm de error.

### G.6 Límites físicos plausibles frente a limitaciones algorítmicas

| tipo | qué |
|---|---|
| en parte de información (no demostrado como límite) | emisores débiles; mismo patrón en A45 y P3; Δχ² de la mejor alternativa bajo (mediana 6.8), aunque la $z$ elegida por la red es en general distinguible (mediana 16) |
| algorítmico, de la red | el borde inferior del rango |
| algorítmico, de P3 | la ventana de ±300 nm, la dependencia del detector de reflejos y la falta de evidencia en emisores débiles |
| no causa errores | la asociación (7 cuadros) |

**Decisión:** no se implementaron mejoras.

---

## H. Yeast6_1

| aspecto | qué se sabe | estado |
|---|---|---|
| procedencia | Micro-Manager 2.0.1, ORCA-Flash4.0 (C11440-22C), 2026-02-04, 100 cuadros de 900 × 1696 px, 100 ms; archivo externo no versionado, con su SHA256 en `localizacion/datos/yeast6_1_p3/origen.yaml` | verificado (metadatos) |
| adquisición | dos canales de polarización en las mitades del chip, espejados entre sí (`resultados_datos_reales.md`); canal derecho, ventana de 96 px; los metadatos dicen 0.4 µm/px, valor incorrecto: se usan 98.48 nm/px | verificado |
| relación con el simulador | la óptica real; el simulador modela el diseño (máscara esférica); ninguna imagen se generó con nuestra PSF | verificado |
| cámara | 0.45 e⁻/ADU, offset 97.75 ADU, ruido 2.18–2.9 ADU | medido |
| fotones y fondo | el real ~35 000–68 000 (canal derecho, cuadros 0–29), ~15 000 en los cuadros 60–80; fondo de 2.3 e⁻/px lejos y 7–17 junto a la célula | medido |
| geometría | β = 45° supuesto (estimaciones entre 38° y 48°), φ = −169.9° del par clásico, **la recta del espejo supuesta** (borde de la franja); la calibración de la pupila la mueve hasta 1.5 µm | **incierta** |
| procesamiento | `figuras/tracking_p3_yeast6_1.py preparar` escribe la ventana y un `config.json` descriptor; `infer_tracking_p3.py` corre A45 / P3 + tracking sin cambios | — |
| múltiples manchas | A45 da 2–4 detecciones a ≤ 6 px en los cuadros 60–80, ya separadas en el volumen | medido |
| diagnósticos | el gemelo (900 imágenes) y el híbrido (189 casos) dan 1.00 detecciones por emisor; el radio de supresión, la recta y el recorte no cambian la multiplicidad; la fracción no axisimétrica es 0.13–0.23 frente a ≤ 0.044 del modelo | medido |
| A45 y P3 | ~8.5 detecciones por cuadro; con multi, ~35 pistas; P3 cambia poco la $z$ (88 % idéntica) | descriptivo |
| tracking single | 92 / 91 cuadros, nunca sobre el reflejo, ≤ 3.5 px del real clásico; desde el cuadro 68 sigue una mancha (2.7 px del par clásico, mediana de 60–80) | descriptivo |
| seguimiento clásico | el centroide con $r$ = 6 no salta entre manchas | descriptivo |
| single-object | 95 cuadros; centro de luz a 0.67 px del par clásico (mediana de 60–80) | descriptivo |
| posiciones laterales | coherentes entre los métodos a ~1–3 px | consistencia, **no exactitud** |
| profundidad | la de la red es inconsistente (plana en ~−1.7 µm con saltos a +2 µm; Δz rms ~0.9 µm; sin correlación con la triangulación); la triangulada depende de β y de la recta (−1.85 / −0.86 / +0.11 µm con β = 40 / 45 / 50°) | **no validada** |
| hipótesis descartadas como causa de la multiplicidad | postproceso, normalización, canal de distancia, recorte de la ventana, cámara, fondo real, fotones fuera de rango, convención de $z$, saturación (máximo 727 ADU) y autofluorescencia | descartadas |
| hipótesis abiertas | (1) objeto no puntual (varias fuentes o un dipolo orientado), con lo que A45 se comporta como fue entrenada; (2) óptica no axisimétrica; (3) **detección separada por polarización y efectos vectoriales de NA alta** (ver abajo). La rotación de ~90° de los lóbulos del reflejo entre polarizaciones pesa a favor de un efecto de polarización | **abiertas** |

**Hipótesis de polarización y efectos vectoriales** (revisión metodológica; **no demostrada**).

- **Por qué es plausible.** El simulador usa una pupila **escalar** y un canal sin polarización. Yeast6_1 tiene dos canales de polarización (un analizador por mitad del chip) y NA = 1.1 en agua, es decir, $\theta_{\max} = \arcsin(1.1/1.333) \approx 55.6°$: con ese ángulo las componentes del campo después de un analizador lineal no son axisimétricas, incluso para un emisor de orientación aleatoria, y un dipolo de orientación fija o lenta da PSF claramente asimétricas. Además, el espejo metálico refleja s y p con amplitud y fase distintas (`resultados_datos_reales.md` lo señala como modelo alternativo).
- **Lo que la apoya:** los lóbulos del reflejo **giran ~90° entre canales** y el segundo lóbulo del real no aparece en el canal izquierdo (`resultados_psf_real.md`); una aberración escalar del camino común (esférica, astigmatismo o coma iguales en los dos canales) no puede hacer eso (`resultados_psf_esferica_yeast6_1.md`, `resultados_calibracion_pupila.md`, residuo ≥ ~40 % con cinco Zernike).
- **Lo que no encaja del todo:** para un emisor isótropo, la suma de dos analizadores ortogonales es la intensidad total, que sí es axisimétrica en teoría vectorial. La suma de los canales, incluso equilibrada, **mantiene** lóbulos en el reflejo (flujo 2/1 0.29), un núcleo asimétrico del real y anillos excéntricos (`resultados_suma_canales.md`). Así que el analizador solo no lo explica todo: haría falta además un dipolo con orientación definida, una aberración dependiente de la polarización (espejo, divisor) o un objeto no puntual. El registro entre canales (166 nm de mediana en el real) y la transmisión distinta (~2.8×) también contaminan la suma.
- **Cómo se decidiría:** el z-stack de perlas en **los dos canales** (`resultados_calibracion_espejo.md`): las perlas son emisores de orientación promediada. Si su PSF por canal tiene la misma asimetría, la causa es óptica (analizador, efectos vectoriales, espejo); si es axisimétrica y la reproduce el modelo, la causa está en el objeto (dipolo, varias fuentes).

**Validado:** que el pipeline corre de punta a punta en datos experimentales y que la asociación single / single-object da una trayectoria lateral coherente.

**No validado:**

- la profundidad;
- la exactitud lateral;
- el signo de `anillos_hacia_objetivo`;
- la geometría del espejo;
- que la imagen corresponda a un emisor puntual.

---

## I. Desarrollo computacional y reproducibilidad

### I.1 Estructura del repositorio

| carpeta / archivo | contenido |
|---|---|
| `simulador_nuevo/` | el simulador que usan las redes (`simulador.py`), con tests y checks |
| `simulador_psf/`, `generar_dataset.py`, `sim_imagenesPSF.py` (shim) | el simulador primario de los checks |
| `geometria_espejo.py`, `geometria_celula.py` | la geometría compartida |
| `legado/` | los simuladores antiguos (corkscrew, videos con fotofísica) |
| `localizacion/` | la red, los datos, el entrenamiento, la inferencia, P3, los trackers, las métricas, las configs, los tests y los checks |
| `tracking/` | enlace LAP, métricas ISBI, detector de manchas, espejo (triangulación, Kalman–RTS) y seguimiento clásico |
| `figuras/` | un script por análisis, con salida en una subcarpeta |
| `resultados/` | los informes (`resultados_*.md`, `modelo_final_p3.md`, este documento) |
| `notebooks/` | `visualizacion_modelo_physics_informed.ipynb`, `resumen_asesor.ipynb` |
| `hypatia/` | el entrenamiento en el clúster |
| `_archivo/` | lo que no se usa; nada se borra |

### I.2 Módulos principales

| módulo | qué contiene |
|---|---|
| `localizacion/config.py` | dataclasses validadas por sección de YAML, con `--set seccion.campo=valor` |
| `data/simulacion.py` | muestras, randomización por muestra, canal de distancia, `evaluable` |
| `data/dataset.py` | `DatasetSimulado` / `DatasetDisco` |
| `data/target.py` | la rejilla de vóxeles |
| `models/deepstorm3d.py` | la red A45 / P2 |
| `models/perdidas.py` | la pérdida |
| `models/p3.py` | P3 |
| `postproc.py` | el postproceso |
| `metricas.py` | las métricas de localización |
| `train.py` | el entrenamiento |
| `infer.py`, `evaluate.py` | la inferencia y la evaluación de una red |
| `infer_p3.py` | el modelo final de punta a punta |
| `p3_precalcular.py` | la unión y las constantes de P3 |
| `tracking_3d.py`, `tracking_single.py`, `tracking_objeto.py` | los tres trackers |
| `infer_tracking_p3.py` | localización + tracking de punta a punta |
| `metricas_tracking.py` | las métricas de tracking |
| `generar_secuencias_tracking.py` | las secuencias auténticas |

### I.3 Dependencias

- **Local:** entorno conda `tesis` (`environment.yml`): Python 3.11, numpy, scipy, pandas, tifffile, matplotlib, seaborn, scikit-image, pyyaml y torch con CUDA 12.8.
- **Hypatia:** un venv sobre el módulo `python/3.11` con torch 2.7.1+cu118 (`hypatia/instalar_entorno.sh`).
- **Ejecución local:** con `LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6` en todo lo que inicializa CUDA y después dibuja.

### I.4 Entrenamientos y GPU

- **Local:** RTX 3060, ~4 minutos por época de 20 000 muestras con `base.yaml`. Las evaluaciones y la inferencia corren en fp16.
- **Hypatia (SLURM):** `bash hypatia/lanzar_espejo.sh cerca` con las variables `CONFIG`, `PREFIJO`, `SEMILLA`, `EPOCAS`, `TIEMPO` y `CPUS`; S45 con `bash hypatia/lanzar_s45.sh`. GPU Quadro RTX 6000 en S45; las corridas vuelven con rsync.

### I.5 Checkpoints principales

| modelo | ruta |
|---|---|
| A45 | `localizacion/corridas/hypatia_celula45fijo_b45_cerca_s{0,1}_20261118-075106/mejor.pt` |
| A45_sin | `localizacion/corridas/hypatia_celula45fijo_sinrefl_b45_cerca_s{0,1}_*/` |
| P2 | `localizacion/corridas/hypatia_celula45fijo_p2_b45_cerca_s{0,1}_20261119-110826/mejor_reales.pt` |
| P3.0 | `localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903/p3.pt`, `p3_a45_s1_lam0.1_i0_20261120-023623/p3.pt` |
| S45 (experimental) | `localizacion/corridas/hypatia_s45_single_b45_cerca_s0_20261122-162547/mejor.pt` |
| red A (contexto) | `localizacion/corridas/hypatia_celula_b45_cerca_20261110-234627/` |

P3 fijo no tiene checkpoint. Todos los checkpoints guardan su config completa y `convencion_z`; `infer_p3.py` registra el sha256 de los que usa. **No se modificó ningún checkpoint.**

### I.6 Datasets

Todo bajo `localizacion/datos/` (no versionado):

- **tests:** `test_celula45fijo_b45_cerca` (4), `..._sinrefl_...` (4 sin reflejo), `..._semilla5` y `..._semilla6`;
- **P3:** precálculos y detecciones de las evaluaciones en `p3/`;
- **tracking:** secuencias en `tracking_p3/`, `tracking_single/`;
- **diagnósticos:** `errores_axiales/`;
- **S45:** `val_s45_single_b45_cerca/` y `test_s45_single_b45_cerca/`;
- **Yeast6_1:** `yeast6_1_p3/`, `yeast6_1_single/`, `yeast6_1_objeto/`.

### I.7 Comandos de ejecución

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
# modelo final sobre imagenes nuevas (geometria obligatoria)
LD_PRELOAD=$LD $PY localizacion/infer_p3.py imagen.tif --beta 45 --phi 0 --p0 X Y --salida pred.csv
# tracking 3D (multi por defecto; --modo-tracking single | single-object)
LD_PRELOAD=$LD $PY localizacion/infer_tracking_p3.py video.tif --modelos p3 a45 --D-um2-s 0.2 --beta 45 --phi 0 --p0 X Y --salida salida/
# evaluacion del modelo final en los tests 5 y 6
bash localizacion/datos/p3/eval/fijo/correr.sh; $PY figuras/p3_fijo_evaluacion.py
# entrenamiento local de humo
$PY localizacion/train.py --config localizacion/configs/smoke.yaml
```

Los comandos completos de cada experimento están en el `CLAUDE.md` del repositorio y al comienzo de cada informe.

### I.8 Pruebas automatizadas

| comando | tests |
|---|---|
| `$PY simulador_nuevo/tests/correr_tests.py` | 114 |
| `$PY localizacion/tests/correr_tests.py` | 122 |
| `$PY tracking/tests/test_tracking.py` | 19 |
| `$PY tests/test_espejo.py` | 25 |
| `$PY tests/regresion.py`, `tests/test_convencion_z.py` | regresiones |
| `*/checks/run_all_checks.py` | validaciones con figuras |

Los tests filtran por subcadena de `modulo.funcion`.

### I.9 Versionado de experimentos

- **Git:** rama `experimento/physics-informed`.
- **Cada corrida** guarda `config.yaml`, `log.csv` y `log_iter.csv`.
- **Cada evaluación** guarda `resumen.yaml` y los CSV por emisor.
- **Manifiestos con sha256:** por ejemplo `figuras/tracking_p3/manifiesto_reproducibilidad.yaml` y `figuras/a45_espejo/a45_checkpoints_sha256.txt`.
- **Reglas del proyecto** (`CLAUDE.md`): no seleccionar nada con los tests; imágenes 0–999 para calibrar y 1000–1999 para medir; criterios fijados antes de entrenar.

### I.10 Regenerar las figuras y ejecutar el notebook

**Figuras.** Cada script de `figuras/` escribe en `figuras/<analisis>/`, con los subcomandos documentados en su docstring.

**Notebook:**

```bash
cd notebooks && LD_PRELOAD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6 PATH=$HOME/miniforge3/envs/tesis/bin:$PATH \
    jupyter nbconvert --to notebook --execute --inplace visualizacion_modelo_physics_informed.ipynb
```

- tarda unos 72 s en la RTX 3060;
- necesita los checkpoints y los datos locales de `localizacion/datos/`;
- escribe las figuras en `figuras/p3_notebook/` y los HTML interactivos en `figuras/tracking_interactivo/` (ignorados por git);
- **en CPU** las verificaciones bit a bit se hacen con tolerancia.

---

## J. Discusión científica

Cada punto separa lo **observado**, la **interpretación** y la **hipótesis**.

**1. Qué aporta el espejo de 45°.**

- **Observado:** a 45° la posición del reflejo es $-z$ (verificado) y su forma no depende de $z$. La CRLB conjunta es 2.2 veces mejor que la del real solo (red A, test 3), y la triangulación, cuando el par es correcto, es ~2.6 veces más precisa que la red.
- **Interpretación:** el espejo convierte una medida axial mal condicionada en una lateral bien condicionada. 45° maximiza $|\partial s'/\partial z|$.

**2. Qué aprende A45 de las imágenes.**

- **Observado:** localiza en 3D con un error axial de ~74 nm; aprende a **rechazar** los reflejos como emisores; no usa la información axial del reflejo; tiene agujeros y un piso de error que no son de la PSF ni de la rejilla.
- **Hipótesis:** la correspondencia no local real–reflejo es difícil de aprender con una pérdida por vóxel. La red puede minimizar la pérdida usando solo la PSF local.

**3. Qué información adicional incorpora P3.**

- **Observado:** P3 usa la ecuación del espejo y las posiciones de los reflejos detectados, sin GT. Sin luz de reflejo no hay ganancia (control A: ΔRMSE z de +0.04 a +0.21 nm), pero sí cambios en el ~2.5 % de las imágenes por candidatos espurios del detector clásico.
- **Interpretación:** la ganancia de 16–19 nm necesita los reflejos reales; no es un sesgo de la operación. Los candidatos espurios tienen un costo pequeño pero medible, que en datos reales (más espurias) podría crecer.

**4. Por qué P3 fijo resultó suficiente.**

- **Observado:** la compuerta aprendida convergió a 1 y los pesos aprendidos cambian décimas de nm, en la validación donde se eligió P3.0 **[val]** y en los tests 5 y 6 **[conf]** (|Δ| ≤ 0.26 nm, IC con 0).
- **Interpretación:** con candidatos de buena precisión y una ventana local, la regla «confiar en la evidencia epipolar cuando existe» ya es la mejor alcanzable **por esa parametrización** (compuerta de 7 rasgos y pesos por origen). Eso no dice que el aprendizaje no sirva en general: P3 fijo opera sobre dos redes entrenadas (A45 y P2), y otra parametrización podría aprender algo más.

**5. Cuándo la información del reflejo mejora la estimación.**

- **Observado:** cuando el reflejo es visible y se detecta, cuando el error de A45 está dentro de ±300 nm y en SNR baja e intermedia y cerca del espejo, frente a D.
- **Interpretación:** la información del reflejo vale más donde la PSF del real informa menos.

**6. Por qué algunos errores axiales no pueden corregirse con P3.**

- **Observado:** el 94 % de los errores grandes no tiene ningún candidato en la recta epipolar (emisores débiles), y el resto queda fuera de la ventana o tiene evidencia equivocada.
- **Interpretación:** es estructural: P3 reordena hipótesis que la red ya considera y necesita observar el reflejo.

**7. Qué aporta el seguimiento temporal.**

- **Observado:** en multi, con una $\sigma_z$ común para los dos modelos y en el régimen probado, la asociación no se beneficia de la mejor $z$, pero las pistas heredan su precisión. En single, con las detecciones naturales la cobertura es comparable al oráculo; con espurias inyectadas la precisión de identidad es 0.71 y no alcanza el criterio de 0.95.
- **Hipótesis no probada:** la información temporal no se usó para corregir $z$ (por ejemplo, con un suavizado). Un estudio con oráculo (`resultados_temporal_espejo.md`, convención vieja) sugiere que combinar cuadros podría ayudar.

**8. Limitaciones al pasar de simulación a imágenes del montaje.**

- **Observado:** en Yeast6_1 la imagen de la partícula no es la de un emisor puntual del modelo, la $z$ de la red es inconsistente y la geometría es en parte supuesta.
- **Interpretación:** todo el rendimiento axial medido está **condicionado al modelo de imagen**. La validación necesita una calibración con perlas.

**9. Qué enseñó S45.**

- **Observado:** el entrenamiento especializado mejora la detección en escenas de un emisor, pero no la $z$, y una regla de inferencia logra gran parte de la mejora.
- **Lección metodológica:** un criterio pre-registrado puede no ser decidible con un conjunto chico (eventos raros). La potencia estadística hay que planearla.

**10. Qué constituye una contribución.**

1. La demostración controlada de que una CNN convencional no explota el reflejo.
2. Un operador físico sin parámetros entrenados propios (sobre las redes entrenadas A45 y P2) que sí lo explota, con ganancias significativas en tests independientes en el RMSE z y en los errores gruesos; en la mediana de $|dz|$ la fusión D sigue siendo mejor.
3. La evidencia, en validación y en los tests 5 y 6, de que entrenar parámetros adicionales de P3 con esa parametrización no mejora la operación fija.
4. Un pipeline reproducible y verificado, de la simulación al tracking.

**11. Preguntas abiertas:**

- el signo de `anillos_hacia_objetivo`;
- el origen de la estructura de Yeast6_1;
- la sensibilidad de P3 a la calibración;
- el comportamiento con β ≠ 45°;
- cómo reducir los errores del borde inferior del rango;
- si una combinación temporal de $z$ ayudaría en datos reales.

---

## K. Conclusiones y trabajo futuro

**Contribuciones físicas:**

- un modelo de formación de imagen con PSF esférica escalar, recorte de pupila del real y del reflejo, y geometría exacta del espejo, verificado contra sus ecuaciones;
- la caracterización de la información axial: la PSF esférica codifica $z$ débilmente y de forma no monótona, y el reflejo a 45° la codifica con pendiente 1 en su posición.

**Contribuciones computacionales:**

- el simulador reproducible (114 tests y regresiones bit a bit);
- la CNN A45 (393 668 parámetros);
- la inferencia de punta a punta verificada;
- los tres modos de tracking (multi LAP, single Viterbi y single-object), con su evaluación.

**Contribuciones metodológicas:**

- el operador *physics-informed* P3 fijo, sin parámetros entrenados propios (depende de A45 y P2);
- la ablación P3 fijo frente a P3.0 (validación [val]; confirmada en los tests 5 y 6);
- los controles sin reflejo y con oráculos;
- la separación confirmatorio / exploratorio;
- los criterios pre-registrados (S45).

**Resultados cuantitativos más importantes** (simulación):

| resultado | cifra |
|---|---|
| RMSE z de los TP en los tests 5 / 6 | 73–74 nm (A45) → **54.3–58.1 nm** (A45 + P3 fijo) |
| P3 fijo frente a la fusión D | −4.8 a −6.5 nm en el RMSE z de los TP; la fusión D tiene 2.8–3.9 nm menos de mediana de $\lvert dz\rvert$ (control B) |
| RMSE z sin restricción, mismos emisores | ~210–260 nm en los tres sistemas; P3 − A45 de −4.4 a −7.2 nm (control B) |
| P3 fijo frente a P3.0 | ≤ 0.26 nm en los tests 5 / 6 (IC con 0) |
| P3 fijo sin luz de reflejo | sin ganancia; ΔRMSE z +0.04 a +0.21 nm; cambia ~2.5 % de las imágenes (control A) |
| tracking multi, RMSE z en las pistas | 68.2 → 48.9 nm (asociación sin cambio con $\sigma_z$ común) |
| tracking single | cobertura 0.929 (oráculo 0.930) sin espurias añadidas; **precisión de identidad 0.71 con espurias (criterio 0.95 no cumplido)** |

**Limitaciones verificadas:** sección 12 de `resumen_general_proyecto.md` y sección 16 del notebook.

**Experimentos futuros razonables** (no implementados):

1. un z-stack de perlas en el montaje;
2. la sensibilidad de P3 a errores de β, φ y $\mathbf p_0$, en simulación;
3. estimar $D$ sin conocerlo;
4. datos con referencia axial;
5. si se decide atacarlos, experimentos sobre el borde inferior del rango o la ventana de P3, con su propio criterio y su conjunto nuevo.

---

## L. Trazabilidad: fuentes, conjuntos y contradicciones resueltas

### L.1 Fuente de cada tabla principal

| tabla de esta memoria | fuente | conjunto | métrica |
|---|---|---|---|
| D.1 (parámetros por bloque) | checkpoint A45 s0, contado en el notebook (sección 4.1) | — | número de parámetros |
| E.1 | `figuras/a45_espejo/a45_celdas.csv`, `a45_efectos.csv` | test 4 y gemelo | `evaluate.py`, cilindro 150 / 300 |
| E.2 | `figuras/fusion_espejo/`, `figuras/fusion_espejo_a45/` | tests 3 y 4, imágenes 1000–1999 | RMSE z sobre la cobertura / los mismos emisores |
| E.3 | `figuras/p2_comparacion/`, `figuras/p2_union_detectores/` | test 4 | detección de reflejos; RMSE z de los TP |
| E.4 | `figuras/p3/p3_ablacion*.csv`, `p3_fijo_evaluacion.csv`, `p3_evaluacion.csv` | validación (semilla 2); tests 5 y 6 | RMSE z de los TP; Jaccard; gruesos de los mismos emisores |
| E.6 | `figuras/s45/s45_val_s45_*.csv`, `s45_val_e1_*.csv`, `s45_test_base_*.csv` | validación 13; test 14 (A, B y C) | imágenes correctas, etc. |
| F.2 | `figuras/tracking_p3/tracking_p3_metricas.csv`, `_diferencias.csv` | semilla 8 | ISBI, RMSE en las pistas |
| F.3 | `figuras/tracking_single/tracking_single_metricas.csv`, `_comparaciones.csv` | semilla 10 | cobertura, precisión de identidad |
| F.4 | `figuras/single_objeto/puntual_metricas.csv`, `grupos_metricas.csv` | semilla 11 | cobertura, RMSE lateral |
| G | `figuras/errores_axiales/*.csv` | semilla 10 | clases; RMSE condicionadas |
| H | `figuras/diagnostico_multideteccion_yeast6_1/`, `figuras/single_objeto/yeast_comparacion.csv` | Yeast6_1 | descriptivas |

### L.2 Aparentes contradicciones entre informes y cómo se resuelven

| aparente contradicción | explicación |
|---|---|
| **RMSE z de A45:** 73.8 nm (test 4, `resultados_a45_espejo.md`), 73.5 nm (test 4, `resultados_p3.md`), 73.27–74.20 nm (tests 5 / 6), 74.77 nm (validación) y 59.5 nm (validación de S45) | son conjuntos distintos: test 4 completo (2000 imágenes), test 4 en las imágenes 1000–1999, tests 5 / 6 en las 1000–1999, validación (semilla 2) y escenas de **un** emisor (semilla 13, menos vecinos) |
| **errores gruesos de A45 en los tests 5 / 6:** 107 / 96 / 111 / 124, pero la sección 7 del notebook lista «107 / 96 / 105 / 122» | la segunda lista es la de **A45 + unión + D** (`resultados_p3_fijo.md`); la frase del notebook compara P3 fijo con los dos sistemas a la vez |
| **«54» en el diagnóstico axial** | dos cifras distintas: 54 de los 164 errores grandes tienen un máximo secundario a ≤ 300 nm (todos los $z$), y el 54 % (40 de 74) de los errores grandes en $z < -2$ µm tiene algo de masa en la $z$ verdadera |
| **−3.4 nm frente a −9.6 nm frente a «+9.6 nm»** (modo single) | métrica global, métrica condicionada y oráculo − single, respectivamente (G.5) |
| **fracción de la pupila a 45°:** 95.3 % (`CLAUDE.md`), 95.4 % (`resultados_psf_esferica_yeast6_1.md`) y pérdida del 4.7 % (YAML) | el cálculo con el código da **0.95301** (notebook, sección 1.2); el 95.4 % es un redondeo inexacto |
| **recorte $K$ de la PSF:** «208 px con anillos hacia el objetivo» (`CLAUDE.md`, configuración de espejo) | con el banco extendido de A45 (hasta −7.6 µm), el recorte automático es **256 px**, lo que registran los tests (`K_psf_usado`) |
| **escala del canal de distancia:** 64 px (comentario de la YAML) | el código usa $\max(H, W)$ de entrenamiento = **96 px** (`data/simulacion.escala_distancia`) |
| **`anillos_hacia_objetivo`:** `false` en `celula_b45fijo.yaml` | el lanzador (`lanzar_espejo.sh cerca`) lo cambia: `True` en los `config.yaml` de las corridas y en los checkpoints; un informe anterior lo había dicho mal y fue corregido en `resultados_psf_esferica_yeast6_1.md` |
| **β medido en Yeast6_1:** ~45° (datos reales), 38–45° y 48.0° (calibración de la pupila, cerca) | son métodos distintos con supuestos distintos; β = 45° se **supone** en la inferencia |
| **«la PSF real es distinta»** en informes anteriores | corregido en `resultados_multideteccion_yeast6_1.md`: debe leerse «la imagen de la partícula no es reproducida por el modelo de emisor puntual»; el origen no está decidido |
| **«modo single sigue uno de los dos lóbulos»** | corregido en `resultados_diagnostico_lobulo_yeast6_1.md`: es una **tercera** mancha del núcleo |
| **banco de PSF «de −7596 a +3000 nm»** (versiones anteriores de esta memoria) | −7596.27 es lo que pide `z_banco_nm`; la rejilla real son 531 planos de **−7600** a +3000 nm cada 20 nm (`simulador.rejilla_z`, verificado) |
| **«sin reflejo, P3 fijo = A45»** (notebook 9) frente a cambios en el gemelo (control A) | lo primero es el bloque de 24 imágenes; en las 2000 cambian 48 / 52 imágenes por candidatos espurios del clásico |
| **RMSE z de los TP (~54–74 nm) frente a ~210–260 nm sobre los mismos emisores** | la primera exige $\lvert dz\rvert$ ≤ 300 nm para ser TP; la segunda usa la asociación de dos pasos e incluye los errores gruesos |
| **cifras de unión + D casi iguales entre tests** | cada test tiene su CSV (sha256 distintos) y las cifras se reproducen desde él (`figuras/revision/procedencia_union_D.csv`) |
| **ángulo del espejo 34°/56° en informes antiguos** | convención y valor anteriores; `resultados_crlb_espejo.md` y `resultados_temporal_espejo.md` quedan en la convención vieja y no se usan como resultados actuales |

### L.3 Información que no se pudo verificar

- El valor físico de `anillos_hacia_objetivo` y de `altura_celula_nm` (= 0, «pendiente de confirmar»).
- La geometría exacta del montaje en Yeast6_1 (la recta del espejo).
- La sensibilidad de P3 a errores de calibración: **no se midió**.
- El comportamiento con β ≠ 45°: **no validado**; `infer_p3.py` solo avisa.
- **El aumento de 66×** es nominal (valor por defecto de todos los simuladores); no hay en el repositorio una medida del tamaño de píxel. Los 98.48 nm/px de Yeast6_1 son una elección, no una calibración.
- La sensibilidad de P3 a $\varepsilon_0$ y a $K_{P3}$, que no se barrieron.
- La hipótesis de polarización / efectos vectoriales para Yeast6_1 (H): justificada como hipótesis, no demostrada.

---

## Apéndice: glosario

| término | definición |
|---|---|
| **TP / FP / FN** | detecciones emparejadas a un emisor evaluable dentro del cilindro / sobrantes / emisores no detectados |
| **evaluable** | `en_fov` y `en_rango_z` |
| **Jaccard** | TP / (TP + FP + FN) |
| **mismos emisores** | los asociados por todos los sistemas comparados (asociación de dos pasos: cilindro y luego lateral), para contar los errores gruesos |
| **error grueso** | $\lvert e_z \rvert$ > 300 nm |
| **cobertura** (tracking) | cuadros con la salida sobre el emisor / cuadros evaluables |
| **precisión de identidad** | salidas sobre el emisor / salidas |
| **unión** | candidatos de reflejo P2 ∪ clásico, sin GT |
| **fusión D** | fusión geométrica por triangulación y varianza inversa (nombre propio; no confundir con $D_{\text{dif}}$ ni con la condición D de S45) |
| **$D_{\text{dif}}$** | coeficiente de difusión [µm²/s] |
| **$\eta$** | reflectividad del espejo (`ratio_reflejo`) |
| **RMSE z de los TP** | RMSE axial de los emisores emparejados en el cilindro 150 / 300 nm: condicionado a $\lvert dz\rvert$ ≤ 300 nm; no es el RMSE global |
| **P3.0 / P3 fijo** | redistribución epipolar con compuerta aprendida / con π = 1 |
| **variante cerca / lejos** | `anillos_hacia_objetivo` True / False |
| **par clásico** | la detección clásica del real y del reflejo en Yeast6_1, con su $z$ triangulada; es una referencia, **no GT** |
