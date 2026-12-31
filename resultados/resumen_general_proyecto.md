# Resumen general del proyecto de grado: localización y seguimiento 3D con PSF esférica y espejo a 45° (2026-11-24, revisado)

Resumen integral del trabajo, como base de los capítulos de metodología y resultados de la tesis.

- **Documento detallado:** `resultados/memoria_tecnica_completa_proyecto.md`.
- **Presentación visual con todas las figuras:** `notebooks/visualizacion_modelo_physics_informed.ipynb`.
- **Origen de las cifras:** cada una indica su conjunto de evaluación, su semilla y su métrica, y viene de los informes de `resultados/` o de las tablas de `figuras/`. Las únicas cifras nuevas son las de los controles A y B de la revisión metodológica (`resultados/revision_metodologica_final.md`, `figuras/revision/`), marcadas **[rev]**.
- **Revisión metodológica:** este resumen incorpora las correcciones de `resultados/revision_metodologica_final.md`, que responde una por una a las observaciones críticas.

**Convenciones.**

- **Ejes:** $+z$ apunta hacia el objetivo y $z = 0$ es el plano focal.
- **Ángulo del espejo:** $\beta$ se mide desde el eje óptico.
- **Píxel:** el píxel (fila $i$, columna $j$) está centrado en $(x = j, y = i)$, con 98.485 nm/px.
- **Métricas:** «TP» son los emisores emparejados dentro del cilindro de 150 nm lateral / 300 nm axial. Los IC son del 95 % por bootstrap pareado.
- **«RMSE z de los TP»:** como un emisor solo es TP si $|dz| \le 300$ nm, esta métrica **excluye los errores axiales grandes** y no es el RMSE global. Sobre los mismos emisores y sin esa restricción, el RMSE z es de ~210–260 nm en los tests 5 / 6, dominado por el ~2 % de errores > 300 nm (control B, §8). Los errores grandes se cuentan aparte.
- **Etiquetas:** [conf] = conjunto independiente con protocolo previo; [val] = la validación usada para elegir hiperparámetros o checkpoints; [expl] = exploratorio; [desc] = Yeast6_1 sin GT; [rev] = control de la revisión.
- **Notación:** $\rho$ = radio normalizado de la pupila; $\eta$ = reflectividad del espejo (`ratio_reflejo`); $\operatorname{corr}$ = correlación; $D_{\text{dif}}$ = coeficiente de difusión, distinto de la **fusión D** (sistema «A45 + unión + D») y de la **condición D de S45**; $N_{\text{FFT}}$ = lado de la rejilla de la pupila, distinto del aumento (66×, nominal); $K_{\text{PSF}}$ = recorte de la PSF del simulador, distinto de $K_{P3}$ = 3 planos, el semiancho de la ventana de P3.

---

## 1. Resumen ejecutivo

- **Problema.** Localizar en 3D, cuadro a cuadro, partículas fluorescentes dentro de una levadura y reconstruir sus trayectorias. Se usa un solo plano de imagen con una PSF de aberración esférica y un espejo plano inclinado 45° junto a la muestra. El espejo produce un reflejo de cada emisor cuya posición lateral codifica su profundidad: a 45°, $s' = -z$.
- **Método.** Hay tres componentes:
  1. un **simulador físico** propio, con PSF escalar de pupila, espejo, célula y cámara, que da imágenes con ground truth exacto;
  2. una **CNN tipo DeepSTORM3D (A45)**, que convierte cada cuadro en un volumen de densidad de emisores;
  3. una operación **physics-informed sin parámetros entrenados propios (P3 fijo)**: redistribuye la masa axial de cada columna del volumen de A45 hacia las profundidades compatibles con los reflejos observados, según la ecuación del espejo. Opera sobre dos redes entrenadas (A45 y la cabeza de reflejos de P2), y sus constantes se calibraron en el test 4 (imágenes 0–999).

  Los candidatos de reflejo salen de una cabeza de red (P2) y de un detector clásico. Las trayectorias se construyen con tres modos de seguimiento: multi, single y single-object.
- **Resultado principal** **[simulación · confirmatorio]**. En los tests independientes 5 y 6 (imágenes 1000–1999, dos semillas):
  - el RMSE z de los TP (condicionado a $|dz| \le 300$ nm) baja de **73–74 nm (A45)** a **54.3–58.1 nm (A45 + P3 fijo)**: de −16 a −19 nm, con todos los IC pareados por debajo de 0. Sobre exactamente los mismos TP la diferencia es la misma (−16.5 a −19.3 nm) **[rev]**;
  - sin esa restricción, sobre los mismos emisores, el RMSE z baja de ~213–260 a ~207–256 nm (−4.4 a −7.2 nm) y los errores > 300 nm bajan de 97–124 a 86–108 **[rev]**;
  - frente a la fusión geométrica clásica previa, P3 fijo mejora el RMSE z de los TP en **4.8–6.5 nm** y tiene menos errores gruesos, pero la fusión D tiene **menor mediana de $|dz|$** (14–15 frente a 18 nm) **[rev]**;
  - la detección y el RMSE lateral (~21 nm) no cambian;
  - entrenar parámetros adicionales de P3 (P3.0) no mejora a P3 fijo: ≤ 0.26 nm en los tests 5 / 6, IC con 0 (la ablación en validación es **[val]**, porque P3.0 se eligió ahí). El operador fijo no necesita parámetros propios, **pero depende de A45 y de P2, que sí son redes entrenadas**.
  - sin luz de reflejo no hay ganancia (control A, 2000 imágenes): ΔRMSE z +0.04 a +0.21 nm, con cambios en el ~2.5 % de las imágenes por candidatos espurios del detector clásico **[rev · expl]**.
- **Tracking.**
  - **Multi:** el RMSE z a lo largo de las pistas baja de 68.2 a 48.9 nm; la ganancia es de localización. La asociación no cambia de forma significativa **con una incertidumbre axial común para A45 y P3** y en este régimen (σ lateral ~15 nm, 4–12 partículas); no se afirma que una mejor $z$ nunca pueda ayudar a asociar.
  - **Single:** con las detecciones naturales, cobertura comparable al oráculo (0.929 frente a 0.930). **Con espurias inyectadas, la precisión de identidad es 0.71 y no cumple el criterio fijado de 0.95.**
- **Limitaciones.**
  - todo lo cuantitativo es simulación con la geometría conocida;
  - P3 no corrige errores mayores de ±300 nm ni sin un reflejo detectado, y los candidatos espurios pueden empeorar la $z$;
  - en los datos experimentales disponibles (Yeast6_1), la imagen de la partícula no corresponde a un emisor puntual del modelo y la profundidad **no está validada**.

## 2. Problema y objetivos

**Problema físico.** En la imagen de un emisor, la posición lateral sale del centro de la mancha, con precisión de decenas de nm. La profundidad solo cambia su **forma**. La PSF esférica del montaje mantiene el emisor visible en ±2.5 µm, precisamente porque cambia poco con $z$, así que $z$ es la coordenada difícil.

**Objetivos:**

1. un simulador físico verificable del montaje (PSF esférica, espejo, célula, cámara);
2. una red de localización 3D entrenada con él;
3. evaluar si la geometría del espejo puede mejorar la $z$ de la red y cómo integrarla;
4. construir trayectorias 3D;
5. probar el sistema en una adquisición real;
6. delimitar con controles qué está demostrado y qué no.

**Alcance** (decisión del estudiante, en el `CLAUDE.md` del proyecto):

- **una sola PSF de referencia:** la esférica del montaje; la aleatorización de la PSF del simulador v2 quedó solo como exploración;
- **comparaciones con una variable a la vez**, sobre conjuntos y semillas pareados;
- **un criterio de refutación** para cada experimento.

## 3. Fundamento físico

**Formación de la imagen** (`simulador_nuevo/simulador.py`, `generar_video`):
$$\mu_{ij} = \sum_e \big[N_e\,h_{ij}(\mathbf r_e) + \eta N_e\,h_{ij}(\mathbf r'_e)\big] + b_{ij},\quad n_{ij}\sim\mathrm{Poisson}(\mu_{ij}),\quad \mathrm{ADU} = \mathrm{round}(n/g + \varepsilon + o),\ \varepsilon\sim\mathcal N(0,\sigma_r^2).$$

| término | significado | valor |
|---|---|---|
| $N_e$ | fotones del emisor | — |
| $\eta$ | reflectividad (`ratio_reflejo`) | [0.45, 1] en el entrenamiento de A45 |
| $h$ | PSF | — |
| $b$ | fondo | — |
| $g$, $o$, $\sigma_r$ | cámara Orca Flash 4.0 | 0.46 e⁻/ADU, 99 ADU, 3.26 ADU |

**PSF escalar de pupila:**
$$h(\mathbf r; z) \propto \Big|\mathcal F^{-1}\big\{\mathrm{circ}(\rho)\,T(\mathbf f)\,e^{i[\Phi(\rho) + k q\cos\theta]}\big\}\Big|^2 \ast \text{(blur gaussiano 0.6 px)} \ast \text{(píxel)},$$

- **radio normalizado y ángulo:** $\rho = |\mathbf f|\lambda/\mathrm{NA}$, $\sin\theta = \mathrm{NA}\rho/n$, $k = 2\pi n/\lambda$;
- **máscara de fase:** $\Phi(\rho) = a(6\rho^4 - 6\rho^2 + 1)$, la aberración esférica $Z_4^0$ con $a = 1.5\pi$;
- **coordenada de desenfoque:** $q = +z$ en la variante de A45 (`anillos_hacia_objetivo = True`: los anillos crecen hacia el objetivo);
- **recorte del espejo:** $T(\mathbf f) = [\mathbf w\cdot\hat n > 0]$; los rayos que chocan con el espejo forman el reflejo.

**Espejo** (`geometria_espejo.py`):

- **normal:** $\hat n = \cos\beta\,\hat m + \sin\beta\,\hat z$;
- **reflexión especular:** $\mathbf p' = \mathbf p - 2[(\mathbf p - \mathbf p_0)\cdot\hat n]\hat n$;
- **coordenadas respecto de la recta del espejo** (intersección del espejo con el plano focal):
$$s' = -s\cos 2\beta - z\sin 2\beta,\quad t' = t,\quad z' = z\cos 2\beta - s\sin 2\beta \;\overset{45^\circ}{\Longrightarrow}\; s' = -z,\ t' = t,\ z' = -s.$$

A 45° la **posición** del reflejo codifica $z$ con pendiente 1 y su **forma** no depende de $z$. La separación en la imagen es $L = s + z$.

## 4. Descripción de la PSF

| parámetro | valor | fuente |
|---|---|---|
| NA, $n$ (agua), $\lambda$ | 1.1, 1.333, 530 nm | `simulador.Config` |
| píxel | 6.5 µm / 66× = 98.485 nm; el 66× es el aumento **nominal** (no hay una medida en el repositorio) | ídem |
| máscara | esférica $Z_4^0$, $a = 1.5\pi = 4.712$ rad | config de la corrida A45 |
| `anillos_hacia_objetivo` | **True** (variante «cerca», $q = +z$); sin confirmar experimentalmente | `config.yaml` de las corridas A45 / P2 / S45 |
| rejilla FFT / recorte de la PSF | $N_{\text{FFT}} = 256$; $K_{\text{PSF}} = 256$ px en los tests (`K_psf_usado`) | `config_simulador.json` de los tests |
| blur / integración en el píxel | 0.6 px / sí (OTF sinc) | `simulador.Config` |
| recorte de pupila del real y del reflejo | sí; pasa el **95.30 %** a β = 45°; sin renormalizar | `PSFRecortada` (verificado en el notebook, sección 1.2) |
| banco de PSF | 531 planos de **−7600** a +3000 nm cada 20 nm (la config pide −7596.27; `simulador.rejilla_z` lo lleva a la rejilla de 20 nm que contiene los planos de ±2500 nm) | `celula_b45fijo.yaml`, verificado con el código |
| derivados | σ₀ = 0.21λ/NA = 101 nm; DOF = nλ/NA² = 584 nm | `simulador.Config` |

**Cómo varía con $z$** (notebook, Figuras 1.3–1.5):

- **lado $z < 0$:** núcleo compacto;
- **lado $z > 0$:** anillos que se expanden;
- **entre −1 y +1.8 µm:** el pico y la energía encerrada no son monótonos.

$z$ queda en detalles finos de la forma. La información de Fisher axial es baja: en el test de la célula (semilla 3, variante cerca), la CRLB por emisor es de 78 nm RMS con el real solo y de 35 nm con real + reflejo (`resultados_celula.md`).

**Una sola PSF para todos los modelos.** A45, P2 y S45 se entrenaron con imágenes de este mismo modelo óptico, con las mismas semillas para A45 y P2. Ni P3 ni la fusión D usan la PSF: usan solo la geometría y las posiciones de los candidatos.

## 5. Geometría del espejo

| parámetro | descripción | valor |
|---|---|---|
| $\beta$ | ángulo espejo–eje óptico | 45° fijo (montaje; el comentario de la adquisición real dice «around 45 degree angle») |
| $\varphi$ | azimut de $\hat m$ (recta → muestra) | uniforme en [0°, 360°) por imagen en el entrenamiento |
| $\mathbf p_0$ | punto de la recta del espejo en el plano focal | fijado por el contacto célula–espejo (célula tangente al espejo, en el centro del FOV ±10 px) |
| canal de distancia | entrada de A45: distancia con signo a la recta / 96 px | `data/simulacion.mapa_distancia_espejo` |

**Condición epipolar.** El reflejo de un emisor en $(s, t)$ cae en la recta $t' = t$, del lado del espejo ($s' < s$).

**Ambigüedades de la triangulación** (`resultados_fusion_espejo.md`):

| ambigüedad | efecto |
|---|---|
| correspondencia | 5.9 % de pares incorrectos sin compuerta en $z$ |
| visibilidad del reflejo | cobertura del 38 % a < 0.5 µm del espejo y del 27 % a 4–6 µm |
| calibración | 116 nm por grado de β, 100 nm por píxel de recta, 21 nm RMS por grado de φ |
| sesgo del centroide del reflejo | −5 a −20 nm en $z$ |

## 6. Arquitecturas

### 6.1 A45 (`localizacion/models/deepstorm3d.py`, `configs/celula_b45fijo.yaml`)

- **Entrada:** 2 × 96 × 96 (imagen normalizada $(e - \mathrm{mediana})/(1.4826\,\mathrm{MAD})$ y distancia al espejo).
- **Red:**
  - conv 3×3 (2 → 64);
  - 6 convoluciones dilatadas ($d$ = 1…32, con la entrada concatenada y conexión residual);
  - decoder de 2 etapas bilineal ×2 + conv;
  - cabeza a 55 canales con 2 capas residuales, conv 1×1 y hardtanh [0, 100].
- **Tamaño:** **393 668 parámetros** y campo receptivo de 129 px.
- **Salida:** volumen 55 × 384 × 384. Planos $z_k = -2700 + 100k$ nm y vóxel lateral de 24.62 nm.
- **Objetivo:** una gaussiana 3D (σ = 1 vóxel, pico 100) por emisor evaluable.
- **Pérdida:** MSE + (1 − Dice suave).
- **Entrenamiento:**
  - AdamW (lr $10^{-3}$, wd $10^{-4}$), ReduceLROnPlateau (0.5, paciencia 3), batch 8, AMP;
  - 100 épocas en Hypatia con 20 000 imágenes nuevas por época (2 000 000 en total, semilla 1);
  - validación con 1000 imágenes (semilla 2); dos semillas (s0, s1).
- **Postproceso:** máximos 3D en 7 × 7 × 7 vóxeles, centro de masa en 5 × 5 × 5 y confianza «masa» ≥ 0.4.

### 6.2 P2 (`configs/celula_b45fijo_p2.yaml`)

- **Red:** A45 + una cabeza de reflejos (conv 3×3 64 → 16, conv 1×1 16 → 1), **402 933 parámetros**.
- **Objetivo extra:** gaussianas 2D de σ = 25 nm en los reflejos visibles (SNR del píxel pico ≥ 3.46). Se entrena con las mismas imágenes y la pérdida de A45 + 1.0 × (MSE + Dice) del mapa.
- **Uso:** solo como detector de reflejos, porque pierde ~3 puntos de recall en los reales frente a A45.
- **Unión** (`p3_precalcular.union`):
  - candidatos: P2 (conf ≥ 0.4) ∪ detector clásico (DoG + ajuste gaussiano, SNR ≥ 4.5);
  - exclusión: se quitan los que están a ≤ 2 px de una detección de A45;
  - desduplicación: asignación húngara a ≤ 175 nm (s0) / 200 nm (s1).

### 6.3 Fusión geométrica D (línea base, `figuras/fusion_espejo.py`)

1. **Triangulación:** $z_{\text{tri}} = -(s' + s\cos 2\beta)/\sin 2\beta$.
2. **Emparejamiento epipolar con compuertas de 3σ:** en $t$, en $z_{\text{tri}} - z_A$ y del lado del espejo; asignación húngara.
3. **Fusión por varianza inversa** con σ calibradas en las imágenes 0–999 de cada test.

### 6.4 P3 fijo (`localizacion/models/p3.py`, `P3Epipolar`, `pi_fijo = 1`)

Para cada columna $(u, v)$ con masa, sean $(s, t)$ su posición respecto de la recta y $j$ los candidatos de la unión.

- **Evidencia epipolar:**
$$E_k = \sum_j a_o\,e^{-(s'_k - s_j)^2/2\sigma_{s,o}^2}\,e^{-(t - t_j)^2/2\sigma_{t,o}^2}\,[s > s_j],\qquad s'_k = -s\cos 2\beta - z_k\sin 2\beta .$$
- **Ventana** $W = \{|k - k_A| \le K_{P3}\}$, $K_{P3}$ = 3 planos, alrededor del máximo $k_A$ de la columna.
- **Normalización y redistribución:**
$$\tilde E_k = \frac{E_k + \varepsilon_0}{\max_W E + \varepsilon_0},\qquad V'_k = V_k\,\tilde E_k\,\frac{\sum_W V}{\sum_W V\tilde E}\ (k\in W),\qquad V'_k = V_k\ (k\notin W).$$
- **Parámetros:** $\sigma_s$ = 60 / 70.7 nm, $\sigma_t$ = 51 / 67 nm (P2 / clásico), $\varepsilon_0$ = 0.05, $a_o$ = 1.
- **Origen de las constantes** (ninguna se ajustó con los tests 5 / 6 ni con la validación): $\sigma_s^2 = \sigma_{\text{loc}}^2 + 59^2$ y $\sigma_t^2 = \sigma_{t,o}^2 + 49^2$ nm², con $\sigma_{\text{loc}}$ = 11.7 / 39 nm y $\sigma_{t,o}$ = 13.9 / 45.5 nm calibrados en las imágenes 0–999 del test 4; 59 nm evita el aliasing de la evidencia muestreada cada 100 nm y 49 nm es el radio (2 vóxeles) del centro de masa. $K_{P3}$ y $\varepsilon_0$ son de diseño y no se barrieron.
- **Propiedades:**
  - conserva exactamente la masa de la ventana;
  - sin evidencia, $V' = V$;
  - no crea masa donde $V = 0$;
  - **no garantiza** el mismo número de detecciones: el postproceso puede separar o fundir máximos.
- **P3.0** (comparación): agrega una compuerta $\pi$ = $g\cdot$sigmoid(MLP) y pesos $a_o(q)$, 150 parámetros entrenados con A45 congelada; λ y la época se eligieron en la validación (semilla 2). La compuerta convergió a 1.

## 7. Experimentos de entrenamiento

| corrida | config | semillas | épocas | mejor época (pérdida de validación) | nota |
|---|---|---|---|---|---|
| A45 | `celula_b45fijo.yaml`, variante cerca | s0, s1 | 100 | 98 (0.2895) / 97 (0.2875) | la red del modelo final |
| A45_sin | igual, `ratio_reflejo_rango` [0, 0] | s0, s1 | 100 | — | control del factorial A45 |
| P2 | `celula_b45fijo_p2.yaml` | s0, s1 | 100 | 99 | `mejor_reales.pt` = `mejor.pt` |
| P3.0 | A45 congelada, λ = 0.1 (elegido en validación) | s0, s1 | 30 | 3 / 4 (pérdida en validación) | g → 1; solo comparación |
| S45 | `s45_single.yaml`, inicializada desde A45 s0 | s0 | 20 | 19 (0.1620) | piloto no aceptado |
| red A (anterior) | `celula.yaml` (β ∈ [40°, 50°]) | — | 100 | 99 | referencia y Etapa 0 |
| red v2 (exploratoria) | `celula_v2.yaml` (PSF aleatoria) | s0, s1 | 150 | 139 / 138 | no adoptada como referencia |

## 8. Resultados cuantitativos principales

**Tabla A. Modelo final y comparaciones** **[simulación · confirmatorio]**. Tests 5 y 6 (semillas 5 y 6), imágenes 1000–1999, semillas s0 / s1 del par A45 / P2. Fuente: `resultados/resultados_p3_fijo.md`, `figuras/p3/p3_fijo_evaluacion.csv`.

| sistema | RMSE z de los TP [nm], 5 s0 / 5 s1 / 6 s0 / 6 s1 | Jaccard | RMSE lateral de los TP [nm] | errores > 300 nm (mismos emisores) |
|---|---|---|---|---|
| A45 | 73.27 / 73.51 / 74.08 / 74.20 | 0.7785 / 0.7793 / 0.7543 / 0.7511 | 20.5 / 20.7 / 21.4 / 22.1 | 107 / 96 / 111 / 124 |
| A45 + unión + D | 60.30 / 61.78 / 62.96 / 62.87 | 0.7785 / 0.7793 / 0.7560 / 0.7516 | 20.5 / 20.7 / 21.5 / 22.2 | 107 / 96 / 105 / 122 |
| P3.0 entrenado | 54.12 / 55.59 / 57.99 / 58.10 | 0.7842 / 0.7840 / 0.7602 / 0.7564 | 20.5 / 20.7 / 21.6 / 22.1 | 92 / 85 / 99 / 106 |
| **P3 fijo (modelo final)** | **54.29 / 55.33 / 58.05 / 58.12** | **0.7839 / 0.7834 / 0.7602 / 0.7558** | 20.5 / 20.7 / 21.6 / 22.0 | 92 / 85 / 98 / 108 |

La columna de RMSE z es la métrica original: condicionada a $|dz| \le 300$ nm y calculada sobre los TP de cada sistema.

**Diferencias pareadas de P3 fijo:**

- **frente a A45:** de −16.0 a −19.0 nm;
- **frente a A45 + unión + D:** −6.01 [−7.62, −4.50] / −6.45 [−7.83, −5.12] / −4.91 [−6.41, −3.41] / −4.75 [−6.21, −3.36] nm, con ΔJaccard de +0.004 a +0.005 e IC > 0;
- **frente a P3.0:** +0.17 [−0.23, +0.56] / −0.26 [−0.71, +0.07] / +0.05 [−0.29, +0.46] / +0.02 [−0.18, +0.23] nm, con todos los IC que incluyen el 0. Esta es la evidencia **independiente** de que P3.0 no mejora a P3 fijo.

**Control B: los mismos emisores** **[rev]** (`figuras/revision/control_b_mismos_emisores.csv`). Se usan dos conjuntos idénticos para los tres sistemas en cada test y semilla:

- **TP comunes:** los TP del cilindro en los tres sistemas;
- **asociados comunes:** la asociación de dos pasos en los tres (primero el cilindro y después solo lateral ≤ 150 nm), que sí admite $|dz| > 300$ nm.

| métrica (5 s0 / 5 s1 / 6 s0 / 6 s1) | A45 | A45 + unión + D | P3 fijo |
|---|---|---|---|
| RMSE z, TP comunes [nm] | 73.2 / 73.2 / 74.0 / 73.9 | 60.2 / 61.4 / 62.8 / 62.5 | 53.9 / 55.0 / 57.4 / 57.4 |
| RMSE z sin restricción, asociados comunes [nm] | 228.5 / 212.6 / 224.0 / 260.4 | 224.8 / 208.9 / 220.3 / 257.4 | 221.3 / 206.9 / 219.5 / 256.0 |
| mediana de $\lvert dz\rvert$ [nm] | 35.0 / 34.1 / 33.6 / 32.9 | **14.1 / 14.3 / 14.2 / 15.0** | 18.0 / 17.6 / 17.6 / 17.9 |
| fracción $\lvert dz\rvert$ > 300 nm | 0.0201 / 0.0182 / 0.0216 / 0.0239 | 0.0201 / 0.0182 / 0.0205 / 0.0236 | 0.0173 / 0.0161 / 0.0191 / 0.0209 |

Diferencias pareadas con IC 95 %:

- **sin restricción:** P3 − A45 de −4.4 a −7.2 nm (IC < 0); P3 − (unión + D) de −0.8 a −3.5 nm (en 6 s0 el IC incluye el 0);
- **mediana de $|dz|$:** P3 − (unión + D) de **+2.8 a +3.9 nm** (IC > 0): en el error típico la fusión dura por triangulación es más precisa;
- **fracción de errores > 300 nm:** P3 − A45 de −0.0021 a −0.0031 (IC < 0).

**Tabla B. Otros resultados**, cada uno con su conjunto.

| experimento | conjunto | métrica | resultado | tipo | fuente |
|---|---|---|---|---|---|
| P3 fijo en validación; ablación P3.0 − P3 fijo | semilla 2, 2000 imágenes (donde se eligieron λ y la época de P3.0) | RMSE z de los TP | A45 74.77 / 74.97 → P3 fijo 56.50 / 57.47 nm; P3.0 − P3 fijo −0.03 / −0.22 nm | **validación [val]**, no independiente | `ablacion_p3_fijo_vs_aprendido.md` |
| control sin luz de reflejo, P3.0 | test 4 sin reflejo (gemelo), 1000–1999 | ΔRMSE z (P3.0 − A45) | +0.18 [+0.05, +0.34] / +0.08 [−0.13, +0.28] nm | confirmatorio | `resultados_p3.md` |
| **control A: P3 fijo sin luz de reflejo** | gemelo, 2000 imágenes | ΔRMSE z de los TP; imágenes que cambian | +0.11 [+0.04, +0.20] / +0.04 [−0.06, +0.15] nm; 48 / 52 imágenes (2.4 / 2.6 %), todas por candidatos espurios del clásico; 1 error grueso nuevo (s1) | **[rev · exploratorio]** | `revision_metodologica_final.md` §2.1 |
| ¿usa A45 el reflejo? | test 4 y gemelo | diagonal de RMSE z | +2.18 [+0.57, +3.77] nm (H1 rechazada); Jaccard: E(con) = +0.165 / +0.158 | confirmatorio | `resultados_a45_espejo.md` |
| la información del reflejo existe | test 3 (red A) | RMSE z sobre la cobertura de la fusión D | 62.2 → 33.3 nm (−29.0 [−32.3, −25.5]); $\operatorname{corr}(e_A, e_{\text{tri}}) \approx 0$ | confirmatorio | `resultados_fusion_espejo.md` |
| P2 frente al detector clásico (reflejos) | test 4 | precisión / recall de los visibles | 0.995 / 0.929 frente a 0.826 / 0.729 (s0) | confirmatorio | `resultados_p2_vs_a45.md` |
| tracking multi | semilla 8, 50 secuencias; σ = (15.4, 15.7, 72.0) nm común a A45 y P3 | RMSE z en las pistas; α ISBI; cambios de identidad | 68.2 → 48.9 nm (−19.2 [−21.8, −16.6]); 0.586 → 0.627; −0.016 [−0.062, 0.026] | confirmatorio | `resultados_tracking_p3.md` |
| tracking single | semilla 10, 80 secuencias, detección natural | cobertura; precisión de identidad | 0.929 (oráculo 0.930); 0.999 | confirmatorio | `resultados_tracking_single.md` |
| tracking single con espurias inyectadas | ídem, ~7 espurias por cuadro | cobertura; precisión de identidad | 0.577; **0.706** (criterio ≥ 0.95: **no cumplido**) | confirmatorio | `resultados_tracking_single.md` |
| tracking single, P3 − A45 | ídem | RMSE z de los correctos en el plano | −3.4 [−6.4, −2.0] nm (global); −9.6 [−13.7, −6.0] nm condicionada a $\lvert dz \rvert$ ≤ 300 nm (exploratoria) | conf. / explor. | `resultados_errores_axiales_single.md` |
| S45 | validación, semilla 13, 1000 imágenes | imágenes correctas; RMSE z | A 0.910, B 0.938, condición D (S45) 0.936, D1 0.948; RMSE z A 59.5 / D 61.1 / C 46.7 nm | decisión pre-registrada en validación | `resultados_s45.md` |
| errores axiales (single) | semilla 10, 7920 cuadros | clasificación | 7194 correctos / 555 sin detección / 164 errores grandes / 7 de asociación | exploratorio | `resultados_errores_axiales_single.md` |

## 9. Tracking single y multi

**Multi** (`localizacion/tracking_3d.py`).

- **Costo:** $\chi^2 = \sum_e r_e^2/(2\sigma_e^2 + g\,\text{paso}^2)$, con $\text{paso} = \sqrt{2D_{\text{dif}}\Delta t}$ y $\sigma = (15.4, 15.7, 72.0)$ nm **común a A45 y P3** (RMS de los TP de los dos modelos juntos; por separado, $\sigma_z$ sería 79.9 y 63.1 nm).
- **Asignación:** húngara aumentada de Jaqaman con cascada por antigüedad.
- **Parámetros**, elegidos en la semilla 7: huecos ≤ 10 y pistas ≥ 8.

En la evaluación (semilla 8, 50 secuencias de 50 cuadros a 10 Hz, 4–12 partículas, $D_{\text{dif}}$ = 0.02 y 0.2 µm²/s):

- P3 mejora la $z$ de las pistas;
- el control con oráculo de identidad muestra que **toda la ganancia es de localización**;
- los cambios de identidad por pista (−0.016 [−0.062, 0.026]) y la fragmentación no cambian de forma significativa;
- **alcance:** con la misma $\sigma_z$ para los dos modelos, el tracker no aprovecha que la $z$ de P3 es mejor; con la $\sigma$ propia de cada uno las conclusiones no cambian, pero solo se probó este régimen. No se afirma que una mejor $z$ nunca mejore la asociación (escenas más densas, $D_{\text{dif}}$ mayor o incertidumbre por detección quedan sin probar).

**Single** (`localizacion/tracking_single.py`).

- **Modelo:** un emisor siempre presente y el resto espurias.
- **Algoritmo:** el camino global de máxima verosimilitud (Viterbi) con evidencia de brillo y del espejo, y posteriores por forward–backward. Los cuadros ambiguos quedan como hueco.

**Resultados:**

- **sin espurias añadidas** (las detecciones naturales de A45, con pocas espurias): cobertura comparable al oráculo (0.929 frente a 0.930);
- **con ~7 espurias por cuadro:** cobertura 0.58 y precisión de identidad **0.71**, frente a 0.28 / 0.37 (pista más larga) y 0.24 / 0.25 (máx. conf);
- **no alcanza el criterio fijado de antemano** (precisión ≥ 0.95); falla sobre todo con $D_{\text{dif}}$ = 0.2 frente a señuelos lentos y persistentes (0.56).

**Single-object** (`localizacion/tracking_objeto.py`). Sigue el centro de luz de una estructura que da varias detecciones.

| conjunto (semilla 11) | single-object (sin ROI) | single (sin ROI) | centroide clásico $r$ = 6 (**con ROI manual**) |
|---|---|---|---|
| grupos conocidos de 2–3 emisores (GT = centro de luz) | cobertura 0.91, precisión 0.965, 41 nm | cobertura 0 (sigue a un emisor, mediana 252 nm del centro) | **cobertura 0.98**, precisión 0.98, 46.5 nm |
| emisores puntuales (GT = el emisor) | cobertura 0.76, precisión 0.86, 65 nm | **cobertura 0.94**, precisión 1.00, 23 nm | cobertura 0.66, precisión 0.71, 72 nm |

- **La línea base clásica cubre más en los grupos** porque no pasa por la asociación, pero necesita una ROI manual y en esta prueba no hay espurias ni otras estructuras que la desvíen.
- **Single no estima el centro del grupo porque resuelve otro problema:** su modelo es un emisor puntual más espurias, así que elige una detección por cuadro, la de un emisor del grupo. Con emisores puntuales es el mejor modo.

## 10. Experimentos con Yeast6_1

**[Yeast6_1 · descriptivo, sin GT]**

**La adquisición.** Micro-Manager 2.0.1 con una cámara ORCA-Flash4.0, el 2026-02-04: 100 cuadros a 10 Hz, dos canales de polarización y una partícula con su reflejo. Se usó el canal derecho, en una ventana de 96 px.

**La geometría:**

- β = 45°, el de A45;
- φ = −169.9°, del par clásico;
- la recta del espejo es un **supuesto**: el borde de la franja.

**Resultados:**

- **el pipeline completo corre:** con el modo multi da ~35 pistas; con single, una trayectoria en 92 / 91 cuadros, nunca sobre el reflejo; con single-object, el centro de luz en 95 cuadros;
- **multidetección:** A45 da 2–4 detecciones alrededor de la partícula. Con un emisor del modelo dibujado con la misma configuración (gemelo, 900 imágenes) o insertado en los cuadros reales (híbrido, 189 casos), da **1.00 detecciones por emisor**. La multiplicidad viene de la imagen de la partícula, cuya fracción no axisimétrica (0.13–0.23) el modelo esférico no produce (≤ 0.044);
- **sin decidir:** si el origen es el objeto (varias fuentes o un dipolo) o la óptica;
- **hipótesis de polarización y efectos vectoriales (no demostrada):** el simulador es escalar y sin polarización; Yeast6_1 tiene un analizador por canal y NA 1.1 ($\theta_{\max}$ ≈ 55.6°), con lo que la PSF de cada canal no es axisimétrica. A favor: los lóbulos del reflejo giran ~90° entre canales, y ninguna aberración escalar común lo produce. En contra: la suma de los canales, que para un emisor isótropo debería ser axisimétrica, conserva lóbulos y un núcleo asimétrico (`resultados_suma_canales.md`). Lo decidiría un z-stack de perlas en los dos canales;
- **$z$ no validada:** inconsistente entre cuadros y sin correlación con la triangulación. Su signo depende de `anillos_hacia_objetivo`, no confirmado, y la $z$ triangulada depende de β y de la recta supuestas.

## 11. Experimento S45

**Pregunta.** ¿Una red especializada en escenas de **un** emisor, obtenida por fine-tuning de A45, mejora la detección y la $z$ frente a A45 con la regla de inferencia «como mucho una detección» (B)?

**Diseño:**

- la misma arquitectura, PSF, óptica y geometría que la corrida A45 s0, y la misma inicialización (copia verificada por sha256);
- solo cambian las escenas: 1 emisor, 15 % vacías, $\eta \in [0, 1]$;
- semillas 12, 13 y 14; 20 épocas en Hypatia.

**Criterio pre-registrado** (en validación):

1. imágenes correctas D1 − B ≥ +0.01 con IC > 0;
2. el recall no baja más de 0.01;
3. RMSE z de D − A ≤ +5 nm y límite superior del IC de la fracción $|dz|$ > 300 nm ≤ +0.005 (aquí D es la **condición D**, S45 sola; no la fusión D).

**Resultado** (validación, semilla 13, 1000 imágenes, 166 vacías):

| condición | resultado | ¿cumple? |
|---|---|---|
| 1 | +0.010 [+0.003, +0.019]: exactamente **10 imágenes de 1000** (0.948 − 0.938) | sí, **por igualdad** con el umbral |
| 2 | +0.007 | sí |
| 3a | +1.6 nm [−1.9, +5.1] | sí |
| **3b** | −0.00002 [−0.0063, **+0.0062**] | **no** |

**S45 no se acepta.**

- **Lo que sí mejora:** la detección (imágenes correctas 0.910 → 0.936, sin FP en las imágenes vacías).
- **Lo que no mejora:** la $z$ (61.1 frente a 59.5 nm).
- **Qué dice la condición 3b:** no muestra un daño. La validación, con ~13 eventos en 795 emisores, no alcanza para descartarlo.
- **Tamaño para un experimento nuevo** (estimación, no un cálculo de potencia formal). Supone que el semiancho del IC escala como $1/\sqrt n$ desde ±0.625 puntos con 795 emisores, que la diferencia verdadera es 0 y que la tasa de eventos es la misma. Para que el límite superior quede ≤ +0.5 puntos harían falta ~2500 emisores evaluables con 80 % de potencia, ~3450 con 90 % y ~5000 con ~97.5 %. Siempre en un conjunto nuevo.
- **El test de semilla 14 no se usó con S45:** estaba reservado para confirmar un piloto aceptado.
- **E1 (exploratorio):** S45 + P3 fijo con ≤ 1 detección da RMSE z 48.2 nm e imágenes correctas 0.950. Indica que P3 es compatible con S45, pero no cambia la decisión.

## 12. Limitaciones

1. **Solo simulación** para todo lo cuantitativo: PSF escalar, espejo ideal infinito y célula esférica.
2. **Geometría conocida** por imagen. La sensibilidad de P3 a errores de calibración no se midió; la de la triangulación es de ~116 nm por grado de β y de 100 nm por píxel de recta.
3. **Ventana de P3 de ±300 nm**, y no hay corrección sin un reflejo detectado. Los candidatos espurios del detector clásico cambian la $z$ en el ~2.5 % de las imágenes sin reflejo (control A), con un costo medio pequeño.
4. **Emisores débiles** (< 2500 fotones): huecos y errores grandes. Son cuadros de información baja (para la mejor alternativa, Δχ² mediano 6.8: error pareado ideal ~10 %). Δχ² < 25 **no** implica una confusión probable, y la $z$ elegida por la red suele ser distinguible de la verdadera (mediana 16), así que **no hay un límite físico demostrado**. En el borde inferior del rango ($z < -2$ µm) la red no predice por debajo de −2.33 µm, por lo que la dirección «hacia arriba» de los errores grandes allí está **condicionada por el borde** de la ventana de predicción.
5. **$D_{\text{dif}}$ verdadero** en el tracker multi, y una $\sigma$ global común a los dos modelos.
6. **`anillos_hacia_objetivo` sin confirmar.** Yeast6_1 no tiene GT y su imagen no corresponde al modelo de emisor puntual.
7. **Dos semillas de entrenamiento:** la variabilidad entre corridas es del orden de 1–3 nm en RMSE z.
8. **Aumento de 66× nominal:** no hay una medida del tamaño de píxel en el repositorio.
9. **Constantes de P3** ($\sigma_s$, $\sigma_t$, umbrales de la unión) calibradas en el test 4; $\varepsilon_0$ y $K_{P3}$ no se barrieron.

## 13. Contribuciones del proyecto

- **Físicas:**
  - un modelo de imagen con espejo, verificado (el GT cumple $s' = -z$ a < $10^{-3}$ nm);
  - el recorte de pupila del real y del reflejo, con la calibración fotométrica de $\eta$;
  - la demostración, con controles, de que una CNN convencional no explota el reflejo para $z$ aunque la información exista.
- **Computacionales:**
  - un simulador reproducible (flujos aleatorios independientes y regresiones bit a bit);
  - una CNN 3D;
  - la inferencia de punta a punta verificada (bit a bit en GPU);
  - tres modos de tracking con su evaluación.
- **Metodológicas:**
  - un operador *physics-informed* sin parámetros entrenados propios (sobre las redes A45 y P2) que mejora el RMSE z y los errores gruesos de la red y de la fusión geométrica clásica (aunque esta tiene menor mediana de $|dz|$);
  - ablación P3 fijo frente a P3.0 (validación [val], confirmada en los tests 5 y 6);
  - controles sin reflejo y sobre los mismos emisores;
  - criterios pre-registrados;
  - separación estricta entre resultados confirmatorios y exploratorios.

## 14. Trabajo futuro

Ninguno de estos puntos está implementado.

1. **Un z-stack de perlas en el montaje** (`resultados_calibracion_espejo.md`): fijar `anillos_hacia_objetivo`, β, la recta, la reflectividad y la PSF del reflejo, y comprobar si la óptica produce una mancha por emisor puntual.
2. **La sensibilidad de P3** a errores de β, φ y $\mathbf p_0$.
3. **Estimar $D$** sin conocerlo (primer enlace y MSD).
4. **Datos experimentales con referencia axial.**
5. **Experimentos dirigidos**, con criterio previo, sobre el borde inferior del rango axial y los errores mayores que la ventana de P3.

## 15. Conclusiones

**Revisión metodológica** (`resultados/revision_metodologica_final.md` §4). Respecto de la versión anterior de este resumen:

- **se retiran:** «la mejora viene de la física, no del aprendizaje»; «sin reflejo, P3 fijo = A45» para el test completo; «Δχ² < 25 = la imagen no distingue» y cualquier «límite físico»; «~5000 imágenes» como requisito; y el banco «desde −7596 nm»;
- **se matizan:** P3 fijo frente a la fusión D (mejor RMSE y menos gruesos, pero peor mediana de $|dz|$); la ablación (validación [val]); la asociación del multi (σ_z común, este régimen); el modo single (solo sin espurias añadidas); la dirección de los errores del borde; la condición 1 de S45 (por igualdad); y single-object frente al centroide clásico con ROI;
- **se mantienen:** A45 no usa el reflejo; P3 fijo mejora la $z$ en los tests 5 y 6 con todas las métricas frente a A45; sin reflejo no hay ganancia; P3.0 no mejora a P3 fijo en los tests; S45 no se acepta; y Yeast6_1 no valida la $z$.

- **La CNN sola no usa el reflejo.** Con la PSF esférica, A45 localiza en 3D con ~21 nm de RMSE lateral y ~74 nm axial (tests 5 / 6), y no aprende a usar el reflejo aunque β esté fijo.
- **La geometría aporta información complementaria.** De las formas probadas, la que más baja el RMSE z es una **operación física fija** sin parámetros propios: P3, con $\pi = 1$, redistribuye la masa axial de A45 según la ecuación del espejo y los candidatos de P2 y del detector clásico. Baja el RMSE z de los TP a 54–58 nm, tiene menos errores gruesos que A45 y que la fusión clásica, y no gana nada con los parámetros adicionales de P3.0. La fusión clásica sigue siendo más precisa en el error típico (mediana de $|dz|$ 14–15 frente a 18 nm).
- **Hereda límites claros:** necesita un reflejo detectado, solo corrige dentro de ±300 nm y los candidatos espurios pueden empeorarla. Sin restricción, el RMSE z sigue dominado por el ~2 % de errores gruesos (~210–260 nm).
- **En el tracking multi, la mejora es de localización.** Con una σ_z común no cambia la asociación, y eso no se generaliza fuera del régimen probado. **El modo single** alcanza una cobertura comparable al oráculo solo con las detecciones naturales. Con espurias inyectadas supera mucho a las reglas ingenuas, pero su precisión de identidad (0.71) **no cumple el criterio de 0.95**.
- **El paso a datos reales sigue abierto.** El pipeline corre en Yeast6_1, pero la imagen de esa partícula no es la de un emisor puntual del modelo y la profundidad no se puede validar sin una calibración con perlas.
