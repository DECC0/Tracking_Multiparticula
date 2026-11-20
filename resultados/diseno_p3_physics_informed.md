# Diseño de P3 (physics-informed): fusión epipolar dentro de la red

**Estado: diseño para revisión. No hay código ni entrenamiento de P3.** No se modificó A45, P2, sus checkpoints ni ningún resultado. Las únicas mediciones nuevas, de tamaño, memoria y tiempo, se hicieron con un script temporal (no versionado) que solo lee los checkpoints. Sus cifras están en la §8.

## 0. Punto de partida

**Lo que ya está establecido**, por documento:

| fuente | hallazgo | consecuencia para P3 |
|---|---|---|
| `resultados_a45_espejo.md` | Con β = 45° fijo, la CNN no usa el reflejo para z. Aprende a **no** detectarlo como emisor | La información axial del reflejo no la explota la red sola: hace falta la geometría explícita |
| `resultados_physics_informed_paso0.md` §1 | Una pérdida sobre el reflejo predicho frente al GT (P1-GT) es una isometría de la pérdida de posición del real: es redundante | La geometría tiene que entrar como **evidencia** (un reflejo observado), no como pérdida con la correspondencia GT |
| Paso 0, §2 | Con planos de 100 nm y lectura por centro de masa, el piso de la representación es 2.4–2.6 nm | **No hace falta cambiar dz = 100 nm** |
| Paso 0, §4.2 | Una evidencia de 18–25 nm muestreada cada 100 nm produce aliasing de 18–23 nm. El error de lectura es 1.6 nm con σ_R = 50 nm y 0.13 nm con 70 nm, y vuelve a subir con 100 nm o más | **La evidencia en el volumen debe tener σ_R ≈ 50–70 nm a lo largo de s′** |
| Paso 0, §4.3 | El oráculo de fusión en el volumen, con reflejos idealizados, da núcleo de 20–21 nm con identidad y 21–23 nm sin ella. Es mejor que D idealizada sin identidad (30–33 nm), porque no usa compuertas duras. El modo local es seguro; el global crea errores gruesos sin identidad | Hay que fusionar **en una ventana local** alrededor de la z de la red |
| `resultados_p2_vs_a45.md` | El entrenamiento multitarea (P2) cuesta −2.6 a −3.3 puntos de recall, −5 a −12 cerca del espejo, y +3–4 nm en z | **No reentrenar la red de reales en P3.0.** A45 queda congelada |
| `resultados_p2_fusion_hibrida.md` | La ganancia de D la pone el detector de reflejos, no la red. P2ref localiza a 9 nm (σ robusta) frente a 15 nm del clásico, sin el sesgo de −7.5 nm | Usar los reflejos de P2 como evidencia |
| `resultados_p2_union_detectores.md` | La mejor fusión explícita es A45 + unión (P2ref ∪ clásico) + D: RMSE z de los TP 60.27 / 61.67 nm y cobertura 67 %. Los ~110 errores gruesos por semilla no cambian, y el 84–87 % no tiene reflejo visible | **Referencia a superar.** Ningún mecanismo con el reflejo corrige los errores gruesos sin reflejo |

**Qué podría aportar P3 que D no da.** Son hipótesis a falsar, no resultados.

1. **H-gate: compuertas suaves.** D rechaza los pares cuya triangulación está a más de 3σ_comb de la z de la red, con σ_comb ≈ 45 nm (unos 135 nm). Una reponderación local en ±3 planos (±300 nm) puede usar el reflejo cuando A45 se equivoca entre 135 y 300 nm. En la unión, la cobertura es 67 % frente a un techo con correspondencia GT de 72 %. Parte de esa diferencia son pares rechazados.
2. **H-amb: ambigüedad.** Cuando hay dos reflejos en la misma recta epipolar, D asigna 1:1 de forma dura. La fusión en el volumen multiplica perfiles: deja que la PSF arbitre sin descartar ninguno. En el Paso 0, C2 local superó a D idealizada.
3. **H-rob: robustez.** Entrenando con geometría perturbada, la red puede aprender a ensanchar la confianza en la evidencia. D no tiene ese mecanismo.

**Lo que P3 no puede hacer por diseño:** corregir los errores gruesos sin reflejo visible (~2 % de las asociadas). El RMSE sobre todas las asociadas (~240 nm) seguirá dominado por ellos.

## 1. Arquitectura propuesta (P3.0)

**Idea.** A45 queda congelada y su salida V(k, u, v) no cambia. Un módulo nuevo construye, para cada vóxel, la evidencia de que un reflejo observado es coherente con un emisor en ese plano: el **muestreo epipolar**. Después redistribuye la masa de V **a lo largo de z y solo localmente**, con una compuerta aprendida. La salida V′ entra al mismo `postproc.detectar`.

```
 imagen (B,1,96,96) ADU ──► normalización + canal de distancia ──► A45 (CONGELADA, sin cambios)
                                                                       │
                                                                       ▼
                                                     V  (B, 55, 384, 384)  volumen de A45 ∈ [0, 100]
                                                                       │
 reflejos observados (sin GT):                                         │
   cabeza P2 (conf ≥ 0.4) ∪ manchas clásicas (r 2, k 4.5)              │
   − exclusión 2 px de los reales de A45 − desduplicación (r_dup)      │
   → candidatos j: (x_j, y_j, origen o_j, calidad q_j)                 │
                │                                                      │
                ▼                                                      │
 geometría por muestra (β, φ, p0) ──► coordenadas del espejo (s_j, t_j) │
                │                                                      │
                ▼                                                      │
  MUESTREADOR EPIPOLAR ANALÍTICO (diferenciable)                       │
   E^(o)(k,u,v) = Σ_j a_o(q_j) · G_s(s′_k(u,v) − s_j; σ_s,o)           │
                       · G_t(t(u,v) − t_j; σ_t,o) · H(s(u,v) − s_j − δ)│
   E^(o): (B, 2 orígenes, 55, 384, 384) — solo hace falta donde V > 0  │
                │                                                      │
                ▼                                                      ▼
  rasgos de columna (B, F=7, 384, 384) ──► compuerta π_θ(u,v) ∈ [0,1] (MLP 7→16→1, ×g, g=0 al inicio)
                │                                                      │
                ▼                                                      ▼
  REPONDERACIÓN LOCAL CONSERVATIVA EN z:   w_k = (1−π) + π·Ẽ_k
       V′_k = V_k · w_k · [Σ_{|i−k|≤K} V_i] / [Σ_{|i−k|≤K} V_i w_i]      (K = 3 planos)
                │
                ▼
  V′ (B, 55, 384, 384) ──► postproc.detectar SIN CAMBIOS ──► (x, y, z, conf)
```

**Propiedades por construcción:**
- **Sin evidencia** (E = 0 en la ventana), **o con π = 0** (g = 0 al inicio): V′ = V **exactamente**, y las detecciones son las de A45.
- **No crea masa donde V = 0.** Una evidencia ajena no puede producir una detección nueva lejos de una respuesta de A45. Es el riesgo del modo global del Paso 0.
- **Conserva la masa local** (ventana de ±K planos). La confianza `masa` del postproc, y con ella la decisión de detección, cambia poco. P3.0 mueve z y casi no toca el recall: evita por diseño el problema de P2.
- **Mueve z como mucho unos ±K = 3 planos (±300 nm), el modo local.** No puede corregir errores gruesos de más de 300 nm. Es una renuncia deliberada: el Paso 0 mostró que, sin identidad, el modo global crea errores gruesos nuevos.
- **No modifica A45.** P3 envuelve la red congelada (`models/p3.py`, un módulo nuevo). Solo usa V, no la pre-activación, así que `deepstorm3d.py` no se toca.

## 2. Geometría y operación epipolar

**Convenciones** (las de `geometria_espejo.py`, `tracking/espejo.py` y `fusion_espejo.py`):
- +z apunta hacia el objetivo; la línea del espejo está en el plano focal (z_ref = 0);
- β se mide desde el eje óptico;
- px = 98.4848 nm, S = 4 vóxeles por píxel.

**Vóxel → nm** (`data/target.py`): x = (v + 0.5)/S − 0.5 y y = (u + 0.5)/S − 0.5 [px]. Los planos son z_k = −2700 + 100·k nm, con k = 0…54 (incluye 2 planos de margen a cada lado).

**Coordenadas del espejo** (`coordenadas_espejo`), con φ la orientación y p0 = (x0, y0) un punto de la línea:

$$s = \big[(x-x_0)\cos\varphi + (y-y_0)\sin\varphi\big]\,p_x,\qquad t = \big[-(x-x_0)\sin\varphi + (y-y_0)\cos\varphi\big]\,p_x\ \ [\text{nm}]$$

**Reflexión** de p′ = p − 2[(p − p0)·n]n, con n = cos β m + sin β ẑ y d = s cos β + z sin β (comprobado contra `GeometriaEspejo.reflejar_nm` en el Paso 0):

$$s' = -s\cos 2\beta - z\sin 2\beta,\qquad t' = t,\qquad z' = z\cos 2\beta - s\sin 2\beta .$$

A β = 45°: **s′ = −z y t′ = t**. La posición lateral del reflejo a lo largo de m depende solo de la profundidad del real. Este es el contenido físico que explota P3.

**Lado del espejo.** El real cumple d > 0, es decir s′ < s. Se exige s − s′ > δ, con δ = 0 (la regla `sF < sA` de D). La exclusión de 2 px de los candidatos alrededor de los reales de A45 ya quita el propio real.

**Evidencia por origen** o ∈ {P2, clásico}. Candidatos j, en las mismas coordenadas:

$$E^{(o)}_k(u,v)=\sum_{j\in\mathcal C_o} a_o(q_j)\,\exp\!\Big[-\tfrac{\big(s'_k(u,v)-s_j\big)^2}{2\sigma_{s,o}^2}-\tfrac{\big(t(u,v)-t_j\big)^2}{2\sigma_{t,o}^2}\Big]\,\mathbb 1\big[s(u,v)-s_j>\delta\big]$$

- s′_k(u, v) = −s(u, v) cos 2β − z_k sin 2β es dónde debería verse el reflejo si el emisor del vóxel estuviera en el plano k.
- a_o(q) = softplus(α_o) · q^{γ_o} es un peso monótono de la calidad (conf de P2 o snr del clásico), con 2 parámetros por origen.
- La evidencia combinada es E = Σ_o E^{(o)}. Las dos componentes se dan también por separado a la compuerta.

**Ancho a lo largo de s′ (requisito de discretización):**

$$\sigma_{s,o}^2=\sigma_{\mathrm{loc},o}^2+\sigma_{\mathrm{aa}}^2,\qquad \sigma_{\mathrm{aa}}=\sqrt{60^2-\sigma_{\mathrm{loc},P2}^2}\approx 59\ \text{nm}$$

- σ_loc,o es la dispersión de la triangulación de cada origen, calibrada en 0–999 en `resultados_p2_union_detectores.md`: 11.7 nm (P2) y 39 nm (clásico, tras la unión).
- Resultado: σ_s,P2 = 60 nm y σ_s,clásico = 71 nm.
- **Justificación:** a 45°, el paso entre planos en s′ es dz·sin 2β = 100 nm. El Paso 0 midió el error de lectura por centro de masa de una evidencia gaussiana muestreada cada 100 nm: 27, 18, 9.8, 1.6 y 0.13 nm para σ = 10, 25, 35, 50 y 70 nm, y 2.4 nm para 100 nm (truncamiento). 60 nm está en la meseta de error < 1 nm (interpolado: ~0.5 nm) y no ensancha de más.
- σ_aa se puede dejar aprendible, acotado a ≥ 50 nm, como ablación.

**Ancho a lo largo de t:** σ_t,o es el σ_t de D por origen, calibrado en 0–999: 13.7–14.0 nm (P2) y 45 nm (clásico tras la unión). Implementa la restricción t′ = t, la "compuerta" en t de D, en forma suave.

**Normalización local** (solo la forma importa, no la amplitud absoluta):

$$\tilde E_k=\frac{E_k}{\max_{|i-k|\le K}E_i+\epsilon}\quad\text{si }\max_{|i-k|\le K}E_i>\epsilon;\ \ \text{si no, }\tilde E_k\equiv1\ \text{(sin información)}.$$

**Reponderación local conservativa** (K = 3 planos, el radio de supresión en z de `postproc`):

$$w_k=(1-\pi)+\pi\,\tilde E_k,\qquad V'_k=V_k\,w_k\,\frac{\sum_{|i-k|\le K}V_i}{\sum_{|i-k|\le K}V_i\,w_i}\quad(0/0\to V'_k=V_k).$$

Con π → 1 se reproduce el oráculo local del Paso 0, P′ = P·E (allí el π calibrado fue 0.999). La lectura por centro de masa en ±2 planos y la supresión de máximos no cambian.

**Compuerta por columna.** π(u, v) = g · σ(MLP_θ(f(u, v))), con g ∈ [0, 1] un escalar de confianza global que **arranca en 0** (identidad exacta y gradiente no nulo en g). Los rasgos f, todos sin GT:
1. log(1 + Σ_k V_k): masa de A45;
2. el ancho del perfil de A45 en z;
3. max_k E^(P2);
4. max_k E^(clásico);
5. el número de picos de E en la ventana (ambigüedad);
6. |k_A45 − k_E|, la distancia en planos entre el máximo de A45 y el de la evidencia (el análogo suave de la compuerta en z de D);
7. la distancia del vóxel a la línea del espejo.

**Diferenciabilidad.** Todo es diferenciable respecto de θ, α, γ, σ_aa y g, de las posiciones de los candidatos y de la geometría (β, φ, p0). Esto último abre la puerta a la autocalibración en datos reales (§3, alternativa H), que no forma parte de P3.0.

### Dimensiones de los tensores (por lote de B imágenes de 96 × 96)

| tensor | forma | tipo / tamaño (B = 8) |
|---|---|---|
| imagen de entrada | (B, 2, 96, 96): ADU normalizado + canal de distancia | fp16, 0.3 MB |
| V (A45) | (B, 55, 384, 384) | fp16, 130 MB denso; **2314 vóxeles > 0 por imagen (0.03 %, medido)** |
| candidatos | (B, J_max ≈ 15, 5): s, t, origen, calidad, válido | despreciable |
| (s, t) por vóxel | (B, 384, 384) × 2 | fp32, 9 MB |
| E^(o) | (B, 2, 55, 384, 384) denso, o (N_nz, 2) disperso | 520 MB fp32 denso; < 1 MB disperso |
| rasgos de columna f | (B, 7, 384, 384) | 33 MB |
| π | (B, 1, 384, 384) | 5 MB |
| V′ | (B, 55, 384, 384) | como V |

**Ruta dispersa.** V′ difiere de V solo donde V > 0, porque la reponderación es multiplicativa. Basta evaluar E y w en los vóxeles con V > 0 y en sus ventanas en z: ~2314 × 7 por imagen. El costo es despreciable y permite **precalcular V una vez** (§6).

**Ruta densa** (para mapas continuos, P3.1 / P3.2):
1. rectificar el mapa de reflejos a una rejilla (s′, t) con paso de un vóxel (24.6 nm), mediante `grid_sample`;
2. suavizar a lo largo de s′ con conv1d de σ_aa;
3. muestrear la fila s′ = −z_k de cada plano y llevarla a cada vóxel según su t, mediante `grid_sample`.

Un prototipo (no versionado) midió **74 ms y 1.6 GB por lote de 8 en fwd + bwd, fp32**, en la RTX 3060.

## 3. Alternativas consideradas

| | alternativa | ventajas | desventajas | decisión |
|---|---|---|---|---|
| **A** | **Evidencia analítica de candidatos (P2 ∪ clásico) + reponderación local multiplicativa, A45 congelada** (P3.0) | Misma evidencia que A45 + unión + D, así que la comparación aísla "fusión aprendida en el volumen frente a D". No toca el recall. Identidad exacta. < 200 parámetros. Entrenable en local | Depende de dos redes y del detector clásico, como la unión. No usa información bajo el umbral de detección. No corrige errores > 300 nm | **Recomendada como primer experimento** |
| B | Muestreo denso del **mapa continuo** de la cabeza de P2 (ruta rectificada) | Usa la evidencia bajo el umbral, sin umbrales ni desduplicación | Sigue dependiendo de la red P2. La cabeza no se entrenó con reflejos no visibles (el escalón en SNR = 3.46). Pierde los débiles del clásico | P3.1, solo si A tiene éxito |
| C | **Cabeza de reflejos entrenada sobre A45 congelada** + ruta densa | Una sola red. Sin interferencia multitarea, porque el tronco está congelado | Hay que comprobar que los rasgos de A45 codifican los reflejos: A45 aprendió a suprimirlos, así que puede que sí. Necesita entrenar la cabeza (~9 k parámetros) | P3.2, con una prueba previa de sondeo (F7) |
| D | Suma en la pre-activación, Λ′ = Λ + g(E) (la propuesta del Paso 0) | Puede **recuperar** detecciones que A45 perdió y que tienen reflejo visible (ganancia de recall posible) | Crea picos desde evidencia ajena: FP. Requiere exponer la pre-activación (cambio en `deepstorm3d.py`). Rompe la conservación de masa | Ablación posterior, con control de FP |
| E | Muestreo de **rasgos** del decoder (C = 64) en los puntos epipolares + conv | La más expresiva | Memoria ×64 (~17 GB denso en fp32 a B = 8). Si se entrena con el tronco, reaparece el riesgo de P2 | Descartada por costo y riesgo |
| F | Nivel de detección: una red pequeña sobre el perfil z de cada detección y la evidencia 1D → Δz | La más barata. Equivalente a una "D aprendida" | No está "dentro del volumen" y no comparte el postproc. Para igualar a D con aprendizaje habría que demostrar que no es solo D con otros pesos | Línea base de control, si A falla por la representación |
| G | Asignación suave diferenciable (Sinkhorn) entre reales y reflejos | Trata la ambigüedad de forma explícita | Más hiperparámetros. Opera sobre puntos, como F | Fuera de alcance |
| H | Autocalibración de β y p0 mediante el muestreador diferenciable | Atacaría la sensibilidad de ~110 nm/° | En simulación la geometría es exacta; solo tiene sentido con datos reales | Futuro (datos reales) |
| — | Pérdida geométrica P1-GT | — | Redundante (isometría, Paso 0 §1) | Cerrada |

## 4. Reflejos ausentes, ambiguos o de baja confianza

| caso (categorías del Paso 0) | tratamiento en P3.0 |
|---|---|
| ausente sin ajeno (~34 % de las asociadas) | E = 0 en la ventana → Ẽ ≡ 1 → w ≡ 1 → **V′ = V exacto** |
| fuera del rango de planos o del FOV | s′_k fuera de los candidatos → E = 0 → identidad |
| baja confianza | a_o(q) monótono en la calidad. Origen clásico con σ más ancho (71 nm en s′ y 45 nm en t) y peso aprendido aparte |
| ambiguo (~9 %): dos reflejos en la misma recta t | E multimodal en la ventana. El producto V·Ẽ deja que el perfil de A45 elija. El rasgo de número de picos permite bajar π |
| ausente con ajeno (~2 %): un reflejo de otro emisor en la recta | La ventana local limita el desplazamiento a ±3 planos. El rasgo \|k_A45 − k_E\| y la masa de A45 permiten bajar π. Es el caso de mayor riesgo, y se mide aparte |
| el propio real como candidato | quitado por la exclusión de 2 px y por el lado s′ < s |

## 5. Entrenamiento, calibración y evaluación sin fuga

**Datos y semillas**:
- **entrenamiento:** semilla 1, el generador de A45 (`celula_b45fijo.yaml`, β = 45°), N = 20 000 muestras fijas;
- **validación:** semilla 2, 1000 muestras, para la selección de modelo y de hiperparámetros;
- **test:** semilla 4, que ya existe. Las imágenes 0–999 son de calibración, como antes. **Las 1000–1999 se evalúan una sola vez**, al final, con el modelo y los parámetros congelados;
- **control sin luz de reflejo:** `test_celula45fijo_sinrefl_b45_cerca`, las mismas escenas. Las imágenes 0–999 para desarrollo, las 1000–1999 para el informe.

**Parámetros fijos heredados**, calibrados en 0–999 en etapas anteriores y que no se reajustan: umbral de la cabeza 0.4; clásico r = 2, k = 4.5; exclusión 2 px; r_dup 175 / 200 nm; σ_loc y σ_t por origen.

**Parámetros nuevos de P3.0:** θ (la compuerta), α y γ por origen, g, y σ_aa si se aprende. Se entrenan en la semilla 1. Las decisiones de diseño se toman en la semilla 2 y en 0–999.

**Pérdida.** La de A45, sin cambios: MSE + Dice de V′ contra el objetivo gaussiano 3D (`RejillaVoxeles.target`). Así, lo único que cambia frente a A45 es el módulo. Ablación pre-registrada: añadir λ·Huber(z_CoM − z_GT, δ = 50 nm) sobre la lectura diferenciable de las detecciones de A45 asociadas a un GT. El GT solo se usa en el entrenamiento.

**Optimización**:
- Adam, lr 1e-3, unas 30 épocas sobre el conjunto fijo;
- `mejor.pt` por la pérdida de validación;
- A45 congelada: `requires_grad = False`, BatchNorm en `eval`.

**Por cada semilla de A45** (s0, s1): un P3.0. Para estimar la variabilidad del propio módulo, dos semillas de inicialización por cada A45.

**Inferencia:**
- sin GT;
- los candidatos salen de la cabeza de P2 y del clásico, sobre la imagen;
- la geometría por muestra es la de `muestras.csv`, con el mismo supuesto de calibración perfecta que D.

**Evaluación final (1000–1999)**, con la batería de `resultados_p2_union_detectores.md`:
- precisión, recall, Jaccard;
- RMSE z de los TP;
- RMSE sobre todas las asociadas y sobre los mismos emisores;
- desgloses por SNR, distancia al espejo y z;
- errores gruesos (corregidos, empeorados, nuevos);
- bootstrap pareado por imagen (2000 remuestreos).

Además:
- las categorías del Paso 0: visible único, visible ambiguo, ausente con ajeno, ausente sin ajeno;
- la cola rechazada por D: emisores con |e_A45| entre 135 y 300 nm y reflejo visible;
- detecciones partidas o duplicadas: pares de detecciones a menos de 150 nm en una misma columna;
- la sensibilidad a errores de calibración (δβ ±0.25 / 0.5 / 1°, δp0 ±0.25 / 0.5 px), con la misma rejilla que D.

## 6. Parámetros, memoria y costo

Mediciones en la RTX 3060 Laptop (6 GB):

| | valor |
|---|---|
| parámetros de A45 | 393 668 (congelados) |
| parámetros nuevos de P3.0 | compuerta MLP 7 → 16 → 1: 145; a_o: 4; g: 1; σ_aa (opcional): 1. **≈ 150 (+0.04 %)** |
| parámetros de P3.2 | la cabeza de reflejos, como en P2: 9265 (+2.4 %) |
| inferencia de A45, fp16, lote 8 | 28.6 ms por imagen; memoria pico 0.9 GB |
| entrenamiento de A45, fwd + bwd, fp16, lote 8 (referencia) | memoria pico 2.3 GB |
| salida de A45 | 2314 vóxeles > 0 por imagen (fracción 2.85·10⁻⁴) |
| muestreador denso (prototipo), fwd + bwd, lote 8, fp32 | 74 ms por lote; memoria pico 1.6 GB |
| P3.0 por la ruta dispersa | memoria < 50 MB por lote; tiempo dominado por la carga de datos |

**Costo de P3.0, todo en local, sin Hypatia**, por cada semilla de A45:
1. **Precálculo del conjunto de entrenamiento** (20 000 + 1000 de validación):
   - simulación con `DatasetSimulado`: ~10 min con 8 procesos;
   - inferencia de A45 (V disperso, ~14 KB por muestra → ~300 MB) y de la cabeza de P2: 2 × ~10 min;
   - manchas clásicas: ~5 min con 14 procesos;
   - total: **~35–40 min**.
2. **Entrenamiento:** con ~150 parámetros y entradas dispersas, de segundos a pocos minutos por época. 30 épocas en **< 30 min**.
3. **Evaluación en el test:** ~2 min.

En total, unas **1.5 h de GPU local por semilla de A45**, y ~3 h para s0 y s1.

**Costo de P3.2** (cabeza sobre A45 congelada, ruta densa en línea):
- unas 15 min por época de 20 000 muestras en local, o unas 3 min en Hypatia (la mitad del costo de entrenamiento de A45, porque el tronco no propaga gradientes);
- unas 30 épocas: ~6–8 h en local o ~1.5 h en Hypatia.

Es el primer paso que podría justificar Hypatia.

## 7. Plan por etapas

Cada etapa se aprueba antes de empezar la siguiente.

| etapa | qué | sale | puerta para seguir |
|---|---|---|---|
| **P3-I0** | Implementar `localizacion/models/p3.py` (envoltorio y muestreador analítico y denso) y los tests (§8, F1–F4). Una opción de config `modelo.p3` apagada por defecto. **Nada de A45 cambia** | código + tests | F1–F4 pasan; regresión bit a bit de A45 |
| **P3-E0** | **Fusión fija sin aprendizaje:** π constante, σ_aa = 59 nm, a_o = 1, calibrados solo en 0–999 de las dos semillas de A45. Evaluación por el postproc completo en 0–999 frente a A45 + unión + D en 0–999 | tabla de desarrollo | F5: no más de 3 nm peor que la unión en RMSE z de los TP, en 0–999 |
| **P3-E1** | Precálculo de los conjuntos de entrenamiento y validación (V disperso + candidatos) para A45 s0 y s1 | `localizacion/datos/p3/` (no versionado) | V precalculado = V de `predecir` (bit a bit) en 50 muestras |
| **P3-E2** | Entrenar P3.0 (A45 congelada), con 2 inicializaciones por semilla de A45. Ablaciones: σ_aa aprendible, origen único o separado, pérdida + Huber | `corridas/p3_*` | F6: en validación, mejora sobre E0 y control sin reflejo dentro de ±0.5 nm |
| **P3-E3** | **Evaluación única** en 1000–1999 y control sin reflejo, con perturbaciones de calibración | `resultados_p3_*.md` | criterios de la §9 |
| P3-E4 | Solo si E3 tiene éxito o es prometedor: P3.1 (mapa continuo de P2) y P3.2 (cabeza sobre A45 congelada, primero el sondeo F7) | — | aprobación previa |
| P3-E5 | Solo con aprobación explícita: ajuste conjunto de A45 a lr baja, con una "guarda de recall" (pérdida de A45 en reales + penalización por pérdida de masa) | — | no inferioridad de Jaccard |

## 8. Pruebas de validación y de falsación locales (antes de Hypatia)

| | prueba | criterio | qué falsa |
|---|---|---|---|
| F1 | **Identidad.** Con `modelo.p3` apagado, `evaluate.py` sobre el test de semilla 4 reproduce bit a bit las `predicciones.csv` locales de A45. Con P3 encendido, g = 0: V′ = V exacto (diferencia 0) y las mismas detecciones. Además, `localizacion/tests` y `test_regresion_celula` | igualdad exacta | rotura de la ruta A45 |
| F2 | **Geometría sintética.** Un candidato en (s_j, t_j) da un pico de E en z = −s_j a 45°, y en la fórmula general a cualquier β. Invariante a φ y p0. s′ coincide con `GeometriaEspejo.reflejar_nm` (diferencia < 10⁻⁶ nm). El lado s′ < s funciona. `gradcheck` en float64 | exacto / tolerancia numérica | errores de convención (signo de z, β, t) |
| F3 | **Aliasing.** Lectura por centro de masa de E sola, en función de σ_s | reproduce la curva del Paso 0 (1.6 nm a 50 nm, < 1 nm a 60–70 nm) | discretización |
| F4 | **Conservación.** Σ de V′ en la ventana = Σ de V (error < 10⁻⁵). V′ = 0 donde V = 0. Sin evidencia, V′ = V | exacto | creación de detecciones o cambios de recall |
| F5 | **Techo y piso sin aprendizaje (E0), en 0–999:** (a) evidencia oráculo (reflejo GT + ruido de 11.7 nm) por el módulo y el postproc completo; (b) evidencia real (la unión), con π y σ calibrados en 0–999 | si (a) no supera a A45 + unión + D en RMSE z de los TP, la representación no puede ganar: **parar**. Si (b) queda más de 3 nm peor que la unión, el aprendizaje de la compuerta tendría que recuperarlo todo: revisar antes de E2 | utilidad de fusionar en el volumen con evidencia real |
| F6 | **Aprendizaje en validación (semilla 2)** | E2 mejora a E0 en validación; π ≈ 0 en "ausente sin ajeno"; control sin reflejo dentro de ±0.5 nm y ΔJaccard dentro de ±0.001 | que la compuerta aprenda algo útil y seguro |
| F7 | **Sondeo de A45** (antes de P3.2): entrenar en local una cabeza de reflejos sobre rasgos congelados (unos 5000 pasos) y medirla en 0–999 frente a la cabeza de P2 | recall de visibles ≥ 0.85 y precisión ≥ 0.95 | que una sola red (A45 congelada) baste para la evidencia |
| F8 | **Coste de la ambigüedad.** Separar en 0–999 las categorías del Paso 0 | en "ausente con ajeno" no empeora más de 5 nm frente a A45 + unión + D | daño por evidencia ajena |

## 9. Comparaciones y criterios de éxito frente a A45 + unión + D

Pre-registrados antes de mirar las imágenes 1000–1999. Cada criterio se exige **en las dos semillas de A45**, con IC 95 % por bootstrap pareado por imagen; la variabilidad del módulo se mide con 2 inicializaciones.

**Sistemas en la comparación final:**
- A45;
- A45 + D clásico;
- A45 + P2ref + D;
- **A45 + unión + D, la referencia**;
- **P3.0**;
- P3.0 + D, para comprobar si P3 y D son complementarios. Es exploratorio y no forma parte del criterio.

| | criterio | umbral |
|---|---|---|
| **C1 (principal)** | RMSE z de los TP (cilindro de 150 / 300 nm), P3.0 − (A45 + unión + D) | **≤ −2 nm, con IC que excluye 0, en las dos semillas** (dos veces la mayor diferencia entre semillas observada en la unión, ~1 nm) |
| C2 (no inferioridad) | Jaccard de P3.0 − A45 | ≥ −0.002 (límite inferior del IC ≥ −0.005) |
| C3 (seguridad) | errores gruesos nuevos frente a A45 | ≤ 5 por semilla; detecciones partidas o duplicadas nuevas ≤ 10 por semilla |
| C4 (control) | test sin luz de reflejo: P3.0 − A45 | \|ΔRMSE z de los TP\| ≤ 0.5 nm y \|ΔJaccard\| ≤ 0.001 |
| C5 (mecanismo, secundario) | la cola rechazada por D (\|e_A45\| entre 135 y 300 nm, reflejo visible) y la categoría "visible ambiguo" | mejora frente a la unión con IC que excluye 0. Es la firma de H-gate y H-amb |
| C6 (robustez, secundario) | pendiente del RMSE z de los TP frente a δβ y δp0 | menor que la de A45 + unión + D. Solo como exploración, sin entrenar con perturbaciones salvo ablación aprobada |

**Lectura de los resultados posibles:**
- **C1–C4 se cumplen:** la fusión en el volumen con geometría explícita supera a la fusión explícita con la **misma** evidencia. Se puede pasar a P3.1 y P3.2 para quitar las dependencias.
- **C1 equivalente** (\|Δ\| < 2 nm, IC que incluye 0) y C2–C4 se cumplen: P3 iguala a D. Solo tiene sentido como paso a una red única (P3.2). No hay ventaja física demostrada.
- **C1 peor**, o falla C3 o C4: la fusión dentro de la red no aporta frente a D con estos datos. Se cierra P3 en simulación, y la referencia física sigue siendo A45 + unión + D.

## 10. Riesgos

**Técnicos:**

| riesgo | mitigación |
|---|---|
| Errores de convención geométrica (signo de z, β desde el eje, t′ = t, lado) | F2. La misma geometría que `geometria_espejo.py`, comprobada a 10⁻¹² en la regresión de D |
| Aliasing por evidencia estrecha | σ_s ≥ 60 nm (F3). σ_aa aprendible acotado a ≥ 50 nm |
| Detecciones partidas: evidencia bimodal que crea dos máximos en una columna | La ventana K y la conservación de masa. Métrica explícita (C3). Si aparecen, reponderar solo alrededor del máximo de A45 en la columna |
| Cambios de recall por cambios de `masa` | Conservación local (F4). C2 |
| Dependencia de las dos redes + detector clásico | Igual que la referencia, así que la comparación es justa. Quitarla es P3.2 |
| Memoria de la ruta densa | 1.6 GB medidos con fp32. Por planos en bloques si hiciera falta |
| Conjunto de entrenamiento fijo (A45 usó muestras renovadas) | El módulo tiene ~150 parámetros, con poco riesgo de sobreajuste. La validación lo vigila |

**Científicos:**

| riesgo | consecuencia |
|---|---|
| El techo de mejora es pequeño: los emisores con reflejo visible y asociación correcta ya están a 13–16 nm con D | El margen está en la cola de 135–300 nm, la ambigüedad y los débiles. Puede no alcanzar los 2 nm de C1 |
| Los errores gruesos sin reflejo (84–87 %) no son alcanzables | El RMSE sobre todas las asociadas (~240 nm) casi no cambiará. **No presentar la mejora de los TP como corrección de errores gruesos** |
| Geometría exacta en simulación | Con datos reales, la sensibilidad a β (~110 nm/°) y a la línea (~98 nm/px) se aplica igual a P3 y a D. Cualquier ventaja de P3 queda condicionada a la calibración con beads |
| Validez fuera del simulador (PSF, cerca, β = 45°) | Nada de esto es validación experimental. La adaptación a datos reales (P1-obs, alternativa H) es posterior |
| Comparación con el mismo conjunto de calibración | Los parámetros de la unión salieron de 0–999. P3 no debe ajustar nada mirando 1000–1999, y su evaluación es única |

## 11. Qué necesito que decidas antes de implementar

1. ¿Apruebas P3.0 (alternativa A: misma evidencia que la unión, A45 congelada, reponderación local) como primer experimento, con P3.1 y P3.2 condicionados al resultado?
2. Criterio principal C1: ¿te parece bien un margen de −2 nm en el RMSE z de los TP frente a A45 + unión + D, en las dos semillas?
3. Pérdida: ¿solo la de A45 (MSE + Dice sobre V′) como principal, con el Huber de z como ablación? ¿O prefieres la pérdida de z directa como principal?
4. ¿Hago antes P3-E0 (fusión fija sin aprendizaje, en 0–999) como puerta, aunque eso ya requiera implementar el muestreador (P3-I0)?
