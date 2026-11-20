# Etapa 1 physics-informed, Paso 0 (sin entrenar): isometría de P1, piso de la representación, visibilidad de los reflejos y oráculo epipolar

Comprobaciones previas a cualquier entrenamiento de la Etapa 1. No entrené P2 ni P3. No cambié el modelo, el postproc, el simulador, los checkpoints, los datos ni los resultados de etapas anteriores. El diseño de P1, P2 y P3 está en la conversación del 2026-11-19 y se resume aquí solo donde hace falta.

**Preguntas**

1. ¿La pérdida P1-GT (reflejo predicho frente a reflejo GT) es redundante con una pérdida de posición del real?
2. ¿La representación volumétrica de A45 (planos cada 100 nm, σ_z = 1 plano, lectura por centro de masa) limita la precisión axial al nivel que permite la geometría (18–29 nm)?
3. Sin aprendizaje, ¿un mecanismo de fusión epipolar **en el dominio del volumen** (el de P3) aprovecha la información geométrica y reproduce la ganancia de la fusión D?
4. ¿Qué cambios mínimos hacen falta para empezar P2 y después P3?

**Supuesto documentado: geometría calibrada conocida por muestra.** En todo el Paso 0 (y en la Etapa 1) la geometría del espejo (β = 45°, φ, línea p0) es la del simulador para cada muestra. Es el mismo supuesto que ya usan el canal de distancia de A45 y la fusión D, así que no agrega uno nuevo. Pero en P3 la geometría entra en el mecanismo central, y la sensibilidad es 1:1: un error δp0 en la línea produce δz ≈ δp0, y ~110 nm por grado de β. Con datos reales, todo resultado de la Etapa 1 queda condicionado a la calibración con beads (`resultados_calibracion_espejo.md`).

## Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/pinn_paso0.py isometria      # segundos
$PY figuras/pinn_paso0.py piso           # ~42 min de CPU (volúmenes objetivo de 55 x 384 x 384)
$PY figuras/pinn_paso0.py visibilidad    # regenera 2000 muestras de entrenamiento y el test de semilla 4
$PY figuras/pinn_paso0.py perfiles       # A45 s0 y s1 en CPU sobre el test de semilla 4 (~29 min por red)
$PY figuras/pinn_paso0.py oraculo        # ~11 s
```

- **Código nuevo.** Todo está en `figuras/pinn_paso0.py`, que solo importa y llama a `localizacion/` (`data/target.py`, `postproc.py`, `infer.predecir`, `utils.cargar_modelo`), a `simulador_nuevo`, a `geometria_espejo.py` y a `figuras/fusion_espejo.py` / `fusion_espejo_a45.py` (asociación, `emparejar_D`, `fusionar`, `tabla_sigma`). La función `extraer_perfiles` replica `postproc.detectar` para devolver además la columna en z de cada detección. Se comprueba que reproduce las detecciones de `detectar` (diferencia máxima 3.8·10⁻⁴ en x, y, z y conf).
- **Salidas:**
  - tablas y figuras en `figuras/pinn_paso0/`;
  - crudos en `localizacion/datos/pinn_paso0/` (visibilidad por reflejo, detecciones y perfiles en CPU, tabla por detección del oráculo).
- **Datos:** el test con reflejo de semilla 4 (`localizacion/datos/test_celula45fijo_b45_cerca`, 2000 imágenes, β = 45° fijo) y los checkpoints `mejor.pt` de A45 s0 y s1, todos de solo lectura.
- **Calibración y evaluación.** Todo parámetro del oráculo (σ_t, σ_red(conf), σ_R, π) se ajusta en las imágenes 0–999. **Todas las cifras son de las imágenes 1000–1999.** El umbral de visibilidad se ajusta en el conjunto de **entrenamiento** (semilla 1).
- **Bootstrap.** IC 95 % por bootstrap de imágenes, 2000 remuestreos (semilla 20261121). Es pareado: los mismos pesos para todos los sistemas de una red.

**Verificaciones**

| comprobación | resultado |
|---|---|
| perfiles CPU (fp32) frente a la evaluación local (GPU, fp16) | s0: 10 823 de 10 824 detecciones emparejadas, mediana \|Δz\| 0.03 nm, 10 con \|Δz\| > 1 nm (máx. 80 nm). s1: 10 871 de 10 871, mediana 0.03 nm, 23 con \|Δz\| > 1 nm (máx. 72 nm). Las diferencias grandes son máximos casi empatados que cambian de plano con la precisión numérica. |
| lectura del perfil guardado (float32) frente a la z de la detección | máx. 1.9·10⁻⁴ nm |
| asociación del oráculo frente a `resultados_fusion_espejo_a45.md` | idéntica: todas las asociadas, A45 → D: s0 242.4 → 240.4 nm, s1 246.3 → 244.0 nm |
| test regenerado para la visibilidad | imágenes y GT idénticos a los guardados |
| entradas protegidas | `figuras/fusion_espejo_a45/fa45_entradas_sha256.json` se reescribió al importar `fusion_espejo_a45`, pero es **idéntico byte a byte** a la copia tomada antes del Paso 0, así que ninguna entrada cambió |

## 1. Isometría de P1-GT

**Análisis.** La reflexión es M(p) = Rp + c, con R = I − 2nnᵀ y c = 2(p0·n)n. R es ortogonal y simétrica (RᵀR = I), así que

- ‖M(p̂) − M(p)‖² = ‖R(p̂ − p)‖² = ‖p̂ − p‖²;
- ∇_p̂ ‖M(p̂) − M(p)‖² = 2Rᵀ R (p̂ − p) = 2(p̂ − p).

La pérdida P1-GT (reflejo predicho frente a reflejo GT) es, en valor y en gradiente, **la misma** pérdida de posición del real. Con pesos por eje W, la pérdida sobre el reflejo es (p̂ − p)ᵀ Q (p̂ − p), con Q = RᵀW²R: una forma cuadrática **fija** de p̂ − p. A 45°, Q intercambia los pesos de s y z. Es otra pérdida de posición pesada, y no aporta información nueva.

**Prueba numérica** (`p0_isometria.csv`, `p0_isometria_resumen.json`). 400 geometrías aleatorias, 200 de ellas a β = 45°, en float64 con autograd de torch:

| comprobación | resultado |
|---|---|
| M implementada en torch frente a `GeometriaEspejo.reflejar_nm` | máx. 3.6·10⁻¹² nm |
| pérdida sobre el reflejo frente a pérdida sobre el real | diferencia relativa máx. 3.3·10⁻¹⁵ |
| gradiente respecto de p̂ (los dos casos) | diferencia máx. 9.7·10⁻¹² (gradiente máx. 641) |
| pérdida pesada frente a (p̂ − p)ᵀQ(p̂ − p) | diferencia relativa máx. 3.3·10⁻¹⁵; gradiente máx. 9.7·10⁻¹⁶ |
| Q − W² | máx. 3.1·10⁻⁶: la forma pesada **no** es la del real, sino otra forma fija |

**Conclusión.** P1-GT es redundante: queda cerrada en simulación. Lo que quedaría de un entrenamiento P1-GT es el efecto de agregar una pérdida directa de coordenadas, y eso no prueba nada sobre la geometría. P1 solo deja de ser redundante con un reflejo **observado** en lugar del GT (P1-obs), cuyo uso natural es la adaptación a datos reales.

## 2. Piso de la representación volumétrica

**Método.** Se construyen volúmenes objetivo perfectos con `RejillaVoxeles.target` (55 planos de 100 nm, upsampling 4, 2 planos de margen, σ = 1 vóxel y escala 100, como A45), y se leen con `postproc.detectar` (máximos locales de radio 3, centro de masa en ±2 planos y ±2 vóxeles, umbral 0.4). Los casos son:

- emisores aislados (4 por imagen, uno por cuadrante), con un barrido de la fase sub-plano y del ancho de salida;
- las escenas reales del test de semilla 4.

**Resultados** (`p0_piso.csv`, `p0_piso_fase.csv`):

| conjunto | σ_z [planos] | σ_xy [vóxeles] | n | recall | RMSE z [nm] | sesgo máx. por fase [nm] | p99 \|Δz\| [nm] | RMSE lateral [nm] |
|---|---|---|---|---|---|---|---|---|
| aislados | 1.0 | 1.0 | 10 000 | 1.000 | **2.4** | ±3.9 | 4.4 | 0.85 |
| aislados | 1.5 | 1.0 | 3000 | 1.000 | 10.7 | ±16.7 | 18.4 | 0.84 |
| aislados | 2.0 | 1.0 | 3000 | 1.000 | 17.0 | ±26.4 | 29.0 | 0.85 |
| aislados | 1.0 | 1.5 | 3000 | 1.000 | 2.4 | ±3.9 | 4.4 | 3.8 |
| aislados | 1.5 | 1.5 | 3000 | 1.000 | 10.7 | ±16.7 | 18.4 | 3.7 |
| escenas del test (semilla 4) | 1.0 | 1.0 | 12 968 | 0.999 | **2.6** | — | 4.4 | 0.95 |
| escenas, vecino a 0–300 nm | 1.0 | 1.0 | 1502 | 0.991 | 3.9 | — | 10.7 | 1.3 |
| escenas, vecino a 300–500 nm | 1.0 | 1.0 | 2164 | 1.000 | 2.5 | — | 4.4 | 0.85 |
| escenas, vecino ≥ 500 nm | 1.0 | 1.0 | 9141 | 1.000 | 2.4 | — | 4.4 | 0.85–0.93 |

- **El error de lectura es un diente de sierra en la fase sub-plano.** Con σ_z = 1 va de −3.9 nm (fase 0.4) a +3.9 nm (fase 0.5). La ventana de ±2 planos del centro de masa trunca la gaussiana, y el sesgo crece rápido con el ancho del perfil: ±17 nm con 1.5 planos y ±26 nm con 2.
- **El ancho de los perfiles reales de A45** (segundo momento en k0 ± 3 planos, en las 10 824 / 10 871 detecciones del test): mediana 1.1 planos, p10 1.0 y p90 1.5, igual en las dos semillas. La red reproduce el ancho del objetivo en la mayoría de los casos. En el 10 % más ancho, el piso de lectura sube hacia el valor de 1.5 planos (~10 nm).

**Conclusión.** Con el ancho actual, el piso típico (2.4–2.6 nm, 3.9 nm con vecinos a < 300 nm) es ≪ 18 nm. Sumado en cuadratura a un error de 17–20 nm agrega menos de 0.5 nm. La representación **no** limita a A45 (núcleo de 45–55 nm, mediana 24–26 nm sobre los emisores con reflejo), ni a una fusión de ~20 nm. Dos reservas:

1. Los perfiles anchos (p90 = 1.5 planos) tienen un piso de ~10 nm, que ya no es despreciable a 17–20 nm.
2. El volumen sí impone un límite a la **evidencia** que se fusiona en él (sección 4).

`resultados_cuantizacion.md` ya mostró que el piso de A no era la cuantización. Este resultado lo confirma al nivel de precisión que pide la geometría.

## 3. Definición reproducible de visibilidad de un reflejo (objetivos de P2)

**Definición.** Un reflejo en el FOV es **visible** si su SNR de píxel pico es ≥ SNR50 = **3.46**:

- SNR = N_r·p_max(z′) / √(N_r·p_max(z′) + b + σ_lectura²) en electrones;
- N_r = `photons_reflejo`;
- p_max(z′) es el pico de la PSF recortada exacta del reflejo (`PSFRecortada`, φ = 0), en una rejilla de z′ de −7700 a 3000 nm cada 20 nm;
- b es el fondo de la muestra en ese píxel;
- σ_lectura es el ruido de lectura del simulador.

SNR50 es el SNR con P(detección) = 0.5 para el detector clásico fijo de la Etapa 0 (`tracking/reflejos.detectar_manchas`, r = 2, k = 4.5, asociado con `fusion_espejo.asociar`). Se obtiene por regresión logística en 2000 muestras de **entrenamiento** (semilla 1), no del test. La definición solo usa cantidades del simulador y del GT, así que se puede calcular para cada ítem de entrenamiento sin correr el detector.

| | reflejos en el FOV | fracción visible | detección clásica | detección si visible | detección si no visible |
|---|---|---|---|---|---|
| entrenamiento (semilla 1, 2000 muestras) | 12 825 | 0.542 | 0.519 | 0.740 | 0.257 |
| test (semilla 4, 2000 muestras) | 13 066 | 0.539 | 0.523 | 0.745 | 0.262 |

- **Logística:** a = −2.18, b = 1.75 (en log SNR); SNR90 = 12.1. La curva empírica del test coincide con la de entrenamiento (`fig_p0_visibilidad`, panel izquierdo).
- **p_max frente a φ:** varía como máximo 0.6 % en φ = 37, 90, 145 y 255°, así que la tabla a φ = 0 sirve para cualquier orientación. La fracción de pupila conservada a 45° es 0.953.
- **Visible frente a z′ del reflejo:**

  | z′ [µm] | −8 a −6 | −6 a −5 | −5 a −4 | −4 a −3 | −3 a −2 | −2 a −1 |
  |---|---|---|---|---|---|---|
  | fracción visible | 0.01 | 0.20 | 0.41 | 0.58 | 0.71 | 0.71 |

  **Visible frente a fotones del reflejo:**

  | fotones del reflejo | < 1000 | 1000–2000 | 2000–4000 | 4000–8000 | 8000–16 000 | > 16 000 |
  |---|---|---|---|---|---|---|
  | fracción visible | 0.00 | 0.05 | 0.49 | 0.78 | 0.94 | 0.99 |
- **La fracción visible del test (54 %) coincide con la cobertura de D (~53 %).** La definición mide lo mismo que limita a D.

**Uso.** El objetivo 2D de P2 incluirá solo los reflejos visibles. La variante con **todos** los reflejos en el FOV queda como ablación posterior, ya aprobada como tal. La regla es una SNR de un modelo, no una medida de la red: un reflejo "no visible" puede tener información residual (el detector clásico encuentra el 26 % de ellos).

## 4. Oráculo epipolar en el dominio del volumen

**Mecanismo.** Es la versión sin aprendizaje de P3-epipolar, aplicada a la salida existente de A45. Para cada detección de A45 se toma su perfil en z, P_k (los 55 planos sumados en la ventana lateral del centro de masa), y se fusiona

```
P'_k = P_k · [(1 − π) + π E_k],    E_k = Σ_j G(t'_j − t; σ_t) · G(z_k + s'_j; σ_R) · 1[s'_j < s]
```

- A 45°, el reflejo de un real en (s, t, z_k) está en s′ = −z_k, t′ = t, así que E_k es la evidencia de los reflejos muestreada sobre la recta epipolar en cada plano.
- La z se lee por centro de masa en ±2 planos, como en postproc, alrededor del máximo de P′:
  - modo **local**: máximo dentro de k0 ± 3 planos, el radio de supresión de postproc;
  - modo **global**: máximo en toda la columna.

  Sin evidencia (E = 0) la lectura queda en k0, igual que A45. Multiplicar en probabilidad equivale a sumar en logits: es el análogo de Λ′ = Λ + g(E) de P3.
- **Reflejos idealizados:** la posición GT (s′, t′) más ruido gaussiano de 17.7 nm por eje (el σ_tri medido en la Etapa 0, sin sesgo). Solo se usan los reflejos **visibles** según la sección 3.
- **Parámetros:** σ_t = 20.1 nm (dispersión robusta de t − t′ en los pares GT de calibración). (σ_R, π) se eligen por RMSE en 0–999 en las rejillas σ_R ∈ {10, 18, 25, 35, 50, 70, 100, 150} nm y π ∈ {0.5, 0.9, 0.99, 0.999}, por separado para cada condición, modo y red.
  - π elegido: 0.999 en casi todo (0.99 o 0.9 en C2 de s1). Es el borde de la rejilla: la evidencia domina, P′ ≈ P·E.
  - σ_R elegido: 50–100 nm. Si se elige por RMSE del núcleo, da 50 nm en todos los casos salvo C2 global de s0.

**Condiciones**, las tres que se pidieron:

- **C1, correspondencia correcta conocida:** E usa solo el reflejo propio del real, si es visible.
- **C2, reflejos detectables sin correspondencia GT:** E usa **todos** los reflejos visibles de la imagen, sin identidad. La única restricción es la geométrica (lado s′ < s, recta epipolar por σ_t).
- **C3, reflejos ausentes o ambiguos.** Cada detección se clasifica por su reflejo propio:
  - **visible único** (54 % de las detecciones evaluadas);
  - **visible ambiguo** (9 %): otro reflejo visible en la misma recta, con |Δt| < 3σ_t, en el lado correcto y dentro del rango de z;
  - **ausente con ajeno** (2 %): propio no visible y otro reflejo visible en la recta;
  - **ausente sin ajeno** (34 %).

**Referencias con la misma evidencia:**

- **pt_C1:** fusión puntual por varianza inversa (`fusionar`) de la z de A45 (σ_red(conf) calibrada en 0–999) con la triangulación del reflejo propio, z = −s′ con σ = 17.7 nm.
- **pt_C2:** `emparejar_D` de la Etapa 0 (compuertas de 3σ, asignación 1:1) sobre los mismos reflejos idealizados visibles, sin identidad. Cobertura 0.61; pares incorrectos 0.3 % (s0) y 0.2 % (s1), frente a 1.2–1.5 % de D real.
- **D_real:** la fusión D de `resultados_fusion_espejo_a45.md` (manchas clásicas reales) sobre las mismas detecciones.

**Métricas** (`p0_oraculo.csv`):

- RMSE con IC;
- diferencia pareada con A45, con IC;
- mediana de |e|;
- **RMSE del núcleo**: detecciones con |e_A45| < 300 nm. El RMSE de "todas" lo dominan el ~2 % de errores gruesos de A45 (108 / 115 detecciones), y 87 / 97 de ellos están en la categoría "ausente sin ajeno", donde ningún mecanismo geométrico puede actuar;
- errores gruesos de A45 corregidos, y errores gruesos nuevos (en el núcleo, |e| ≥ 300 nm tras la fusión).

### 4.1 Comparación limpia: emisores cubiertos por D real con reflejo propio visible

Son los mismos emisores para todos los sistemas (n = 2287 / 2288): D real los empareja, y el reflejo propio es visible. Las celdas dan s0 / s1.

| sistema | RMSE [nm] (IC 95 %) | Δ frente a A45 [nm] (IC 95 %) | mediana \|e\| [nm] | RMSE núcleo [nm] |
|---|---|---|---|---|
| A45 | 55.5 [44.1, 72.6] / 46.1 [43.8, 48.3] | — | 23.5 / 23.8 | 45.6 / 45.5 |
| D_real (manchas clásicas) | 44.5 [26.0, 67.6] / 26.8 [25.3, 28.4] | −11.0 [−19.8, −4.3] / −19.2 [−21.7, −16.7] | 11.0 / 11.2 | 27.7 / 26.8 |
| **C1** puntual (pt_C1) | 16.5 [16.1, 17.0] / 16.6 [16.2, 17.1] | −39.0 [−55.9, −27.5] / −29.4 [−31.8, −27.2] | 11.3 / 11.4 | 16.5 / 16.6 |
| **C1** volumen local | 37.5 [19.3, 59.5] / 19.6 [18.9, 20.3] | −18.0 [−27.0, −12.3] / −26.5 [−28.5, −24.5] | 12.4 / 12.3 | **20.0 / 19.5** |
| C1 volumen global | 22.5 [21.7, 23.3] / 20.0 [19.2, 20.7] | −33.0 [−49.8, −21.9] / −26.1 [−28.3, −23.9] | 13.4 / 12.4 | 22.5 / 20.0 |
| **C2** puntual (pt_C2, D idealizada) | 38.2 [19.9, 59.9] / 23.5 [20.7, 26.5] | −17.3 [−25.8, −11.7] / −22.6 [−25.0, −20.3] | 11.4 / 11.6 | 21.3 / 22.4 |
| **C2** volumen local | 40.6 [20.5, 64.8] / 21.3 [20.4, 22.3] | −14.9 [−25.8, −7.0] / −24.8 [−26.7, −23.0] | 12.3 / 12.8 | **21.2 / 21.1** |
| C2 volumen global | 21.2 [20.3, 22.2] / 26.4 [24.5, 28.7] | −34.3 [−51.3, −22.9] / −19.6 [−21.2, −18.1] | 12.3 / 14.0 | 21.2 / 25.5 |

En s0, el RMSE de A45, D_real, C1 local y los dos puntuales C2 en este subconjunto lo domina **un** error grueso (\|e\| > 300 nm). Lo corrigen pt_C1 y los dos modos globales, y no los locales ni D. Por eso sus IC son anchos, y el núcleo es la comparación informativa.

![Oráculo epipolar](../figuras/pinn_paso0/fig_p0_oraculo.png)

*`fig_p0_oraculo`. a) z leída solo de la evidencia (reflejo propio sin ruido) frente a su ancho σ_R. b) RMSE del núcleo con reflejo propio visible (3292 / 3299 detecciones, 1000–1999) frente a σ_R, para la fusión en el volumen (π calibrado), con la fusión puntual como referencia. c) La tabla 4.1.*

### 4.2 Muestreo en planos de 100 nm: la evidencia tiene que ser ancha

- **Aliasing (panel a).** La z leída solo de la evidencia del reflejo propio sin ruido, con el mismo centro de masa, tiene un RMSE de 27, 23, 18 y 9.8 nm para σ_R = 10, 18, 25 y 35 nm. Baja a 1.6 nm con 50 nm y a 0.13 nm con 70 nm, y vuelve a subir por truncamiento (2.4 nm con 100 nm y 10.7 nm con 150 nm). Una evidencia del ancho físico (σ_tri ≈ 18 nm), o un pico de reflejo de 1 vóxel lateral (≈ 25 nm), cae entre planos y **no** se puede leer con planos cada 100 nm. Hace falta σ_R ≳ 50 nm, es decir, ≳ 0.5 planos.
- **Costo en la fusión (panel b).** En el núcleo con reflejo propio visible, el RMSE de la fusión C1 local es:

  | σ_R [nm] | 10 | 25 | 35 | 50 | 70 | 100 | 150 |
  |---|---|---|---|---|---|---|---|
  | s0 | 38.5 | 29.5 | 24.9 | 21.4 | 21.6 | 25.4 | 33.6 |
  | s1 | 37.9 | 28.4 | 23.6 | 20.2 | 20.6 | 24.8 | 33.2 |

  En la misma rejilla, C2 local alcanza su mínimo con 50–70 nm (22.7–23.0 / 22.7–22.9 nm). La fusión puntual con la misma evidencia da 17.2 nm (C1) y 30.5 / 32.7 nm (C2); A45 da 54.8 / 55.2 nm.
- **La fusión en el volumen pierde ~3–4 nm de RMSE** frente a la puntual con identidad conocida (20–21 frente a 17.2 nm, ~11 nm en cuadratura). **Interpretación, no establecida:** se suman dos efectos. (i) Hay que ensanchar la evidencia (σ_R ≥ 50 nm frente a 17.7 nm). (ii) El perfil de A45 tiene un ancho fijo (~1.1 planos, el del objetivo) que no codifica la incertidumbre de la red, así que el producto P·E pondera por anchos y no por varianzas. No separé los dos efectos.

### 4.3 Resultados por condición

**C1, correspondencia conocida.** El mecanismo en el volumen recupera la mayor parte de la ganancia de la fusión puntual:

- **núcleo:** con reflejo propio visible, 54.8 / 55.2 → 20.2–21.4 nm (pt_C1: 17.2 nm). En "visible único" el núcleo baja de 53.8 / 53.2 a 21.3 / 20.3 nm, y en "visible ambiguo" de 60.4 / 66.1 a 22.8 / 22.1 nm;
- **mediana:** 26 → 13 nm en "visible único" (pt_C1: 11.5);
- **errores gruesos:** el modo local corrige 5 de 10 / 5 de 9 de A45 en "visible único", porque solo puede moverse ±3 planos; el global, 9 de 10 / 7 de 9. pt_C1 los corrige casi todos (10 de 10 / 8 de 9), porque la triangulación los reemplaza.

**C2, sin correspondencias GT.** Sin identidad, el volumen local da casi lo mismo que con identidad. En el núcleo con reflejo propio visible: 21.2 / 21.1 nm en el subconjunto de 4.1, y 22.7 / 22.9 nm en el panel b (C1: 20.0 / 19.5). Es **mejor que la fusión puntual D idealizada** con la misma evidencia: 30.5 / 32.7 nm en el núcleo visible, 29.0 / 30.9 en "visible único". Las compuertas de 3σ de D rechazan los pares en que A45 está lejos (cobertura 0.61 frente a 0.54 + 0.09 = 0.63 de visibles), así que ahí D se queda con la z de A45. El producto suave no rechaza nada: deja que la evidencia de la PSF arbitre. Sobre todas las asociadas, C2 local da −3.1 [−4.1, −2.3] / −3.6 [−4.5, −3.0] nm, frente a −2.8 / −2.5 de pt_C2 y −2.0 / −2.3 de D real.

**C3, reflejos ambiguos o ausentes:**

- **Visible ambiguo (9 %).** Con C2 local, el núcleo es 29.5 / 29.1 nm, frente a 22.8 / 22.1 con C1: la ambigüedad cuesta ~7 nm. Aun así queda muy por debajo de A45 (60.4 / 66.1) y de pt_C2 (38.2 / 42.0).
- **Ausente con ajeno (2 %).** El reflejo ajeno empuja la z:
  - **C2 local:** la mediana sube de 51.1 / 47.3 a 69.5 / 60.3 nm, y el núcleo de 92.6 / 96.0 a 105.6 / 104.9. El RMSE, +1.8 [−13.5, 17.4] / +4.2 [−1.1, 16.7] nm, no es significativo.
  - **C2 global:** crea 3 errores gruesos nuevos en s0, con un RMSE de 402 nm (+285 [+3.9, +517]).
- **Ausente sin ajeno (34 %).** Sin evidencia, todos los mecanismos devuelven A45 exactamente (C2 local, ±0.4 nm). Salvo C2 global, que, con evidencia ajena lejos en la columna, crea 3 / 1 errores gruesos y +9.0 / +7.8 nm. **Aquí están 87 / 97 de los 108 / 115 errores gruesos de A45, y ningún mecanismo con reflejos puede corregirlos.**
- **Modos:**
  - **El modo global no es seguro sin identidad.** Con C1 es el que más errores gruesos corrige. Con C2 empeora el núcleo de todas las asociadas (96.9 / 79.9 frente a 62.2 / 63.0 nm del local) y crea 8 / 1 errores gruesos nuevos.
  - **P3 usa los máximos locales de postproc sobre el volumen fusionado.** Una evidencia ajena podría crear un pico nuevo, es decir, una **detección falsa**. El oráculo no lo mide, porque solo relee las detecciones existentes de A45.

**Todas las asociadas** (n = 5214 / 5243):

| sistema | Δ RMSE frente a A45 (s0 / s1) | RMSE del núcleo (s0 / s1) |
|---|---|---|
| A45 | — | 73.5 / 74.6 nm |
| D real | −2.0 / −2.3 nm | 65.9 / 66.7 nm |
| pt_C1 | −20.7 / −15.2 nm | 60.5 / 61.6 nm |
| C1 local | −3.9 / −3.8 nm | 61.4 / 62.2 nm |
| C2 local | −3.1 / −3.6 nm | 62.2 / 63.0 nm |

Los IC están en `p0_oraculo.csv`. La ganancia global la acota la fracción sin reflejo visible (36 %), donde están casi todos los errores gruesos. La gran diferencia de pt_C1 (−15 a −21 nm) viene de corregir los pocos errores gruesos con reflejo visible.

**Límites del oráculo:**

- Los reflejos son idealizados: posición GT con ruido de 17.7 nm, sin sesgo del centroide (−7 nm en las manchas clásicas), sin reflejos visibles perdidos y sin falsos. Por eso C1 y C2 superan a D real (núcleo de ~27 nm). Esa diferencia **no** se atribuye al mecanismo: es la diferencia entre la evidencia ideal y la real, y es justo lo que P2 tendría que cerrar.
- No hay aprendizaje: π, σ_R y σ_t son globales. P3 aprende g(E) y puede hacerlo mejor o peor.
- El oráculo relee detecciones existentes. No mide falsos positivos ni recall.
- La geometría es exacta (supuesto de arriba).

## 5. Decisiones

1. **P1-GT es redundante.** Lo es de forma analítica (isometría) y numérica (pérdida y gradiente iguales a 10⁻¹⁵ relativo; con pesos, una forma cuadrática fija). **Se cierra en simulación.** P1-obs (reflejo observado) queda para la adaptación a datos reales.
2. **La representación volumétrica no limita la precisión axial** al nivel actual ni al de una fusión de ~20 nm. El piso de lectura es de 2.4–2.6 nm (3.9 nm con vecinos a < 300 nm) con perfiles de 1 plano, y los perfiles de A45 miden 1.1 planos en la mediana. **No hace falta cambiar dz ni la lectura para empezar P2 ni P3.** Dos condiciones para P3:
   - la evidencia que se fusiona en el volumen debe tener σ ≳ 50 nm: con planos de 100 nm, una evidencia de 18–25 nm sufre aliasing de 18–23 nm;
   - hay que vigilar el ancho de los perfiles tras entrenar, porque con 1.5 planos el piso sube a ~10 nm.
3. **El mecanismo epipolar en el volumen aprovecha la geometría sin entrenar,** con evidencia idealizada y geometría exacta.
   - **Con identidad (C1):** núcleo con reflejo propio visible de 55 → 20–21 nm, frente a 17 nm de la fusión puntual. Pierde ~3–4 nm por el muestreo y por el ancho fijo del perfil.
   - **Sin identidad (C2):** 22–23 nm, mejor que D idealizada con la misma evidencia (31–33 nm), porque no necesita compuertas duras.
   - **Reflejos ausentes (34 %):** no cambia nada, como debe.
   - **Ambiguos (9 %):** ~7 nm peor que con identidad.
   - **Lectura local, no global:** la global corrige más errores gruesos con identidad, pero sin ella crea errores gruesos nuevos.
   - **No** demuestra que una red vaya a aprender g(E). Demuestra que la información es explotable en esa representación, y fija los requisitos de muestreo.
4. **Cambios mínimos.** Los de la sección 6. Cada uno necesita tu aprobación antes de tocar `localizacion/`.

## 6. Cambios mínimos propuestos (no implementados)

Todas las opciones nuevas estarían **apagadas por defecto**, con regresión bit a bit de A45: el checkpoint de A45, cargado con el código nuevo, debe dar exactamente las mismas detecciones en el test de semilla 4. También los tests existentes y `test_regresion_celula`.

**P2 (cabeza de reflejos):**

1. `data/dataset.py` / `collate`: el ítem lleva las posiciones (x′, y′) de los reflejos en el FOV y su bandera `visible`, calculada como en la sección 3:
   - una tabla p_max(z′) precalculada una vez por configuración;
   - la SNR con `photons_reflejo`, el fondo de la muestra y el ruido de lectura;
   - umbral 3.46;
   - relleno con máscara, como `pos`.

   El GT ya tiene todo lo necesario. La geometría por muestra ya está en `meta`.
2. `data/target.py`: objetivo 2D en la misma rejilla lateral, T_r = escala · Σ_j G(u − u′_j; σ_r), solo con los reflejos visibles. **σ_r es una decisión a fijar:** 1 vóxel (25 nm) da la mejor localización 2D, pero para P3 la evidencia tendría que ensancharse hasta ~50 nm (sección 4.2). Mi propuesta: σ_r = 1 vóxel en P2, y el ensanchamiento dentro del muestreador de P3.
3. `models/deepstorm3d.py`: una cabeza 2D (conv 3×3 64→16→1) sobre el decoder, creada solo si la opción está activa, para que el `state_dict` de A45 no cambie.
4. `models/perdidas.py`: el término λ_r·(MSE + Dice) sobre la salida 2D, registrado con `@termino` y con peso 0 por defecto.
5. `postproc.py`: una función **nueva** de detección 2D (máximos más centro de masa) para la salida de reflejos. `detectar` no cambia.
6. `config.py`: los campos nuevos, con valores por defecto que reproducen A45.
7. **Evaluación**, en `figuras/`, sin tocar `evaluate.py` salvo que se apruebe:
   - recall y precisión de reflejos por z′ y fotones, σ lateral y sesgo frente al detector clásico;
   - **P2 + D frente a A45 + D** sobre los mismos emisores, sustituyendo las manchas clásicas por las detecciones de la cabeza en `fusion_espejo` (que hoy recibe manchas de `tracking/reflejos.py`).
8. **Tests:** ítems con reflejos (H ≠ W), objetivo 2D, carga de A45 bit a bit con las opciones apagadas, y entrenamiento smoke con la cabeza.

**P3 (fusión epipolar, después de P2):**

1. **Muestreador epipolar.** A 45°, E_k(s, t) = R(s′ = −z_k, t) · 1[s − s′ > margen], en coordenadas de la geometría de la muestra. Se muestrea **una línea por plano** y se expande en s. Antes de muestrear, R se suaviza a lo largo de s′ hasta σ ≈ 50 nm (≈ 2 vóxeles), por la sección 4.2.
2. **Fusión en logits:** Λ′_k = Λ_k + g_θ(E_k), con g de 1×1 sin sesgo (g(0) = 0). Así, sin evidencia, la salida es la de la PSF sola, lo que coincide con el comportamiento que el oráculo mostró correcto para el 34 % sin reflejo. El postproc no cambia.
3. **dz no cambia** (sección 2).
4. **Riesgos medidos aquí que P3 tiene que controlar:**
   - picos espurios por evidencia ajena: evaluar con precisión y recall además de z, por categoría;
   - el control de geometría mezclada;
   - las pruebas E1–E3 del diseño.

**Pregunta pendiente para P2.** σ_r del objetivo de reflejos: propongo 1 vóxel, con el ensanchamiento en P3. Y si, además de la fracción visible, se registra el SNR de cada reflejo para los desgloses.

## Archivos

- `figuras/pinn_paso0.py`: nuevo; cinco partes, sin modificar código existente.
- `figuras/pinn_paso0/`:
  - `p0_isometria.csv`, `p0_isometria_resumen.json`;
  - `p0_piso.csv`, `p0_piso_fase.csv`;
  - `p0_visibilidad*.csv`, `fig_p0_visibilidad.{png,pdf}`;
  - `p0_perfiles_concordancia.csv`;
  - `p0_oraculo.csv`, `p0_oraculo_calibracion.csv`, `p0_oraculo_sigmaR.csv`, `fig_p0_oraculo.{png,pdf}`.
- `localizacion/datos/pinn_paso0/` (ignorado por git):
  - `visibilidad_{train,test}.csv.gz`;
  - `detecciones_cpu_A45_s{0,1}.csv.gz`, `perfiles_A45_s{0,1}.npy`;
  - `oraculo_A45_s{0,1}.csv.gz`.
