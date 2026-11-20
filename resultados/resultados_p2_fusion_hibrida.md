# Fusión D con los reflejos de P2: P2 + D y el híbrido A45 + P2ref + D frente a A45 + D

Análisis sin entrenar ningún modelo y sin modificar checkpoints, datos, evaluaciones, resultados anteriores ni `fusion_espejo.py`. Continúa `resultados_p2_vs_a45.md`.

**Objetivo.** Saber si sustituir el detector clásico de reflejos por la cabeza de P2 mejora la fusión geométrica D, y separar dos efectos:
- el del **detector de reflejos** (clásico frente a P2ref);
- el del **entrenamiento multitarea sobre los reales** (red A45 frente a red P2).

## Resumen

| pregunta | respuesta (s0 / s1; imágenes 1000–1999; IC 95 % por bootstrap pareado de imágenes) |
|---|---|
| 1. ¿P2 + D supera a A45 + D? | **No globalmente.** Pierde Jaccard (−0.030 [−0.036, −0.023] / −0.027 [−0.034, −0.021]) y recall (−3.0 / −2.9 puntos), heredados de la red P2. Sobre los emisores cubiertos por las dos fusiones, sí es más precisa: 14.7 frente a 25.5 nm y 16.9 frente a 26.4 nm. |
| 2. ¿El híbrido A45 + P2ref + D supera a A45 + D? | **Sí donde D actúa; sin cambio global.** Conserva exactamente la detección de A45 (ΔJaccard ≤ 0.0003). Sobre los mismos emisores cubiertos por los dos, el RMSE z pasa de 26.0 a 14.8 nm y de 26.6 a 16.0 nm (Δ −11.2 [−12.9, −9.5] / −10.6 [−12.6, −8.6]). En global, la diferencia no es significativa: sobre todas las asociadas de A45, −0.24 [−0.61, +0.09] / +0.02 [−0.30, +0.34] nm, y en los TP del cilindro, −0.70 [−2.00, +0.57] / −0.06 [−1.18, +1.04] nm. Esos RMSE los dominan los ~2 % de errores gruesos de la red, que no tienen reflejo y ninguna fusión corrige. |
| 3. ¿Cuánto mejora la cobertura? | **+3.1 puntos**: de 53.3 % a 56.4 % y de 52.9 % a 56.0 % (+3.15 [+1.38, +4.96] / +3.07 [+1.38, +4.85]). La composición cambia mucho: con reflejo visible, de 69 % a 86 %; con reflejo en el FOV pero no visible, de 26 % a 4 %. El límite sigue siendo la visibilidad. |
| 4. ¿Cuánto baja el error axial en asociaciones correctas? | Cada sistema sobre sus propias correctas: de 27.7 a 15.7 nm (s0) y de 28.2 a 16.1 nm (s1), Δ −12.1 [−13.4, −10.8] nm. Sobre los mismos emisores, correctos en los dos: de 23.4 a 13.0 nm y de 24.3 a 13.9 nm, Δ −10.4 nm. La triangulación sola tiene σ robusta 9.2 frente a 15.2 nm, y el sesgo pasa de −7.5 a +0.6 nm. |
| 5. ¿Aumentan las asociaciones incorrectas? | **No, bajan**: de 1.48 % a 0.85 % y de 1.19 % a 0.75 % (−0.63 [−1.07, −0.22] / −0.44 [−0.85, −0.07] puntos). Pero en s0 quedan unos pocos pares incorrectos muy grandes. |
| 6. ¿Qué arquitectura usar como referencia para P3? | **El híbrido A45 + P2ref + D.** Es el mejor o empatado en todas las métricas, no paga el costo de P2 en los reales y aísla el efecto del detector. La red P2 sola como base de P3 heredaría ~3 puntos menos de recall (ver Conclusiones). |

## Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/p2_fusion_hibrida.py manifiesto regresion     # sha256 de las 67 entradas; regresión y coordenadas (~15 s)
$PY figuras/p2_fusion_hibrida.py evaluar analisis verificar   # ~55 s + ~10 s
```

**Sistemas**, por semilla: A45 s con `mejor.pt` y P2 s con `mejor_reales.pt`.

| sistema | reales | reflejos | rol |
|---|---|---|---|
| A45 | A45 | — | red sola |
| A45 + Dcl | A45 | manchas clásicas (r = 2, k = 4.5, elegidos en 0–999) | D original, la referencia |
| P2 | P2 | — | red sola |
| P2 + Dp2 | P2 | cabeza de P2 | sistema 3 |
| A45 + P2ref + D | A45 | cabeza de P2 | sistema 4, híbrido |
| P2 + Dcl | P2 | manchas clásicas | diagnóstico: completa el factorial red × detector |

**Lógica de D sin cambios.** El script importa `fusion_espejo` y llama a `preparar`, `cargar_red`, `elegir_detector`, `cargar_manchas`, `calibrar`, `brazos`, `emparejar_D`, `fusionar` y `correcto`. No importa `fusion_espejo_a45.py`, porque al importarse reescribe su manifiesto; repite su `configurar`. Lo único nuevo es la fuente de las manchas candidatas: `manchas_p2` las toma de las detecciones de la cabeza de `resultados_p2_vs_a45.md`.
- Las detecciones son las de `localizacion/datos/p2_comparacion/reflejos_P2_s*_mejor_reales_u0.1.csv.gz`, filtradas por conf ≥ 0.4, el umbral fijado antes de entrenar.
- Se aplica la misma exclusión de 2 px alrededor de las detecciones de la red de reales del sistema.
- `pid_refl` se asigna con el mismo húngaro de 150 nm. Solo se usa para evaluar y calibrar.

**Calibración (solo imágenes 0–999, por sistema), como en D:**
- σ_t, σ_red(conf), σ_tri y ρ;
- compuertas de 3σ, lado s′ < s y fusión por varianza inversa;
- la única calibración nueva: la cabeza no tiene una SNR, así que σ_tri(·) usa su **conf** como variable de calidad (tabla de 6 bins de cuantiles en los pares correctos de 0–999). Con P2ref, σ_t sale 13.7–14.0 nm frente a 21.4–21.6 nm con el clásico, y σ_tri de los pares de calibración, 11.7 frente a 19.2 nm.

**Sin GT en la inferencia.** El emparejamiento usa solo las posiciones detectadas, la z de la red y la geometría de cada muestra (β, φ, p0; el mismo supuesto de geometría calibrada que D). El GT entra solo en la calibración (0–999) y en la evaluación.

**Métricas:**
- **globales:** cilindro de 150 / 300 nm de `evaluate.py` con la z final de cada sistema;
- **de fusión:** sobre las detecciones asociadas a un emisor evaluable, la asociación de dos pasos de `fusion_espejo`:
  - **cobertura:** fracción de las asociadas que D empareja con un reflejo;
  - **incorrectas:** el reflejo emparejado no es el del emisor;
  - RMSE z sobre todas las asociadas, sobre las cubiertas y sobre las **correctas**;
  - ganancia frente a la red sola del mismo sistema;
- **mismos emisores:** clave (`video_id`, `frame`, `particle_id`).

**Bootstrap:** 2000 remuestreos de las imágenes 1000–1999, semilla 20261124. Los mismos pesos para todos los sistemas y las dos semillas, así que las diferencias son pareadas por imagen.

### Regresión y coordenadas (antes de la evaluación)

`figuras/p2_fusion_hibrida/pfh_regresion.csv`: 15 de 15 pasan.

| | comprobación | resultado |
|---|---|---|
| R1 | A45 + Dcl, z por detección, frente a `localizacion/datos/fusion_espejo_a45/detecciones_A45_s*.csv.gz` | 10 823 / 10 873 detecciones; detector elegido r = 2, k = 4.5; máx. \|Δz\| 4.5·10⁻¹³ nm; cobertura y corrección idénticas |
| R2 | `fusion_espejo_mismos.csv` (cobertura, incorrectas, RMSE e IC) | máx. diferencia 5.7·10⁻¹⁴: cobertura 0.5326 / 0.5290, incorrectas 0.0148 / 0.0119 |
| R3 | `fusion_espejo_globales.csv` (A y D) | máx. diferencia 3.6·10⁻¹⁵ |
| C1 | mismas detecciones, geometría y tamaño de píxel con los dos detectores | px = 98.4848 nm |
| C2 | pares correctos (0–999): posición de la mancha − reflejo GT en (s′, t), y z_tri − z | clásico: ds′ +7.2 / +7.1 nm, dt ≈ 0, e_tri −7.2 nm (σ robusta 19.2). P2ref: ds′ +0.7 / +0.5 nm, dt ≈ 0, e_tri −0.7 / −0.5 nm (σ 11.7). A 45°, e_tri = −ds′, como manda la convención |
| C3 | mismo reflejo GT en los dos detectores (0–999) | mediana Δx −0.1 / +0.2 nm, Δy 0.0 / −0.5 nm (n = 2676 / 2660): mismo sistema de referencia |
| C4 | triangulación con real y reflejo GT | igual a la z GT (máx. 4.1·10⁻¹² nm, 13 066 emisores): convención +z hacia el objetivo |
| C5 | `convencion_z` de los cuatro checkpoints | `hacia_objetivo` en todos |

Verificación final (`pfh_verificacion.csv`, 4 de 4):
- los reales de cada sistema son los de su red, sin cambios, y los de P2 son su `predicciones.csv` local;
- donde no empareja, D devuelve la z de la red;
- el clásico elegido en 0–999 es r = 2, k = 4.5 para las dos redes;
- las 67 entradas de solo lectura no cambiaron.

## 1. Global (cilindro de 150 / 300 nm)

Valores s0 / s1 (`pfh_metricas.csv`, bloque `global`).

| | A45 | A45 + Dcl | P2 | P2 + Dp2 | **A45 + P2ref + D** | P2 + Dcl |
|---|---|---|---|---|---|---|
| TP | 5106 / 5129 | 5105 / 5129 | 4907 / 4944 | 4910 / 4944 | 5106 / 5129 | 4909 / 4948 |
| FP | 240 / 264 | 241 / 264 | 249 / 262 | 246 / 262 | 240 / 264 | 247 / 258 |
| FN | 1344 / 1321 | 1345 / 1321 | 1543 / 1506 | 1540 / 1506 | 1344 / 1321 | 1541 / 1502 |
| recall | 0.7916 / 0.7952 | 0.7915 / 0.7952 | 0.7608 / 0.7665 | 0.7612 / 0.7665 | 0.7916 / 0.7952 | 0.7611 / 0.7671 |
| precisión | 0.9551 / 0.9510 | 0.9549 / 0.9510 | 0.9517 / 0.9497 | 0.9523 / 0.9497 | 0.9551 / 0.9510 | 0.9521 / 0.9504 |
| Jaccard | 0.7632 / 0.7639 | 0.7630 / 0.7639 | 0.7325 / 0.7366 | 0.7333 / 0.7366 | 0.7632 / 0.7639 | 0.7330 / 0.7376 |
| RMSE lateral [nm] | 21.59 / 21.87 | 21.59 / 21.88 | 21.89 / 21.60 | 21.87 / 21.60 | 21.59 / 21.88 | 21.89 / 21.65 |
| RMSE z de los TP [nm] | 73.54 / 74.56 | 65.75 / 66.54 | 74.96 / 74.66 | 66.09 / 65.81 | **65.05 / 66.48** | 66.74 / 66.29 |

**Diferencias** (IC 95 %):

| | ΔJaccard | Δrecall | ΔRMSE z de los TP [nm] |
|---|---|---|---|
| A45 + Dcl − A45 | −0.0003 / 0.0000 | −0.0002 / 0.0000 | −7.79 [−8.81, −6.81] / −8.02 [−9.00, −7.09] |
| A45 + P2ref + D − A45 | 0 / 0 | 0 / 0 | −8.49 [−9.40, −7.66] / −8.08 [−9.00, −7.20] |
| P2 + Dp2 − P2 | +0.0008 / 0.0000 | +0.0005 / 0.0000 | −8.88 [−9.98, −7.85] / −8.85 [−9.78, −7.96] |
| **P2 + Dp2 − A45 + Dcl** | **−0.0297 [−0.0362, −0.0233] / −0.0273 [−0.0342, −0.0205]** | −0.0302 / −0.0287 | +0.34 [−1.78, +2.35] / −0.73 [−2.92, +1.42] |
| **A45 + P2ref + D − A45 + Dcl** | +0.0003 [0.0000, +0.0008] / 0.0000 [−0.0008, +0.0008] | +0.0002 / 0.0000 | −0.70 [−2.00, +0.57] / −0.06 [−1.18, +1.04] |
| A45 + P2ref + D − P2 + Dp2 | +0.0300 / +0.0273 | +0.0304 / +0.0287 | −1.04 [−2.96, +1.01] / +0.67 [−1.27, +2.66] |

- D casi no cambia la detección: ninguna fusión agrega ni quita detecciones, solo mueve z, y eso cambia como mucho 4 emisores de un lado al otro del cilindro.
- El RMSE z de los TP baja 8–9 nm con cualquier fusión.
- Entre fusiones, la diferencia global en RMSE z no es significativa.
- La diferencia de Jaccard entre P2 + D y A45 + D es la de las redes (`resultados_p2_vs_a45.md`).

## 2. Fusión: cobertura, asociaciones y error axial

Sobre las asociadas de la red de cada sistema: A45 tiene 5214 / 5244 detecciones asociadas a un emisor evaluable, y P2, 5026 / 5072. Valores s0 / s1 (`pfh_metricas.csv`, bloque `fusion`).

| | A45 + Dcl | P2 + Dp2 | **A45 + P2ref + D** | P2 + Dcl |
|---|---|---|---|---|
| **cobertura** | 0.533 [0.517, 0.547] / 0.529 [0.514, 0.544] | 0.570 / 0.566 | **0.564 [0.544, 0.584] / 0.560 [0.540, 0.579]** | 0.536 / 0.538 |
| cobertura con correspondencia GT (techo del detector) | 0.591 / 0.591 | 0.617 / 0.612 | 0.611 / 0.600 | 0.597 / 0.598 |
| **asociaciones incorrectas** | 1.48 % / 1.19 % | 0.80 % / 0.87 % | **0.85 % / 0.75 %** | 1.23 % / 1.21 % |
| **RMSE z, asociaciones correctas** [nm] | 27.7 [26.5, 29.0] / 28.2 [27.1, 29.5] | 16.0 / 15.7 | **15.7 [14.9, 16.4] / 16.1 [15.4, 16.9]** | 27.1 / 27.8 |
| red sola sobre esas correctas [nm] | 54.2 / 54.9 | 50.5 / 49.7 | 48.2 / 47.7 | 55.8 / 57.6 |
| triangulación sola, correctas [nm] | 30.1 / 30.3 | 16.9 / 17.0 | 16.9 / 17.2 | 29.4 / 29.8 |
| ganancia de D, correctas [nm] | −26.5 / −26.6 | −34.6 / −33.9 | −32.5 / −31.6 | −28.7 / −29.8 |
| RMSE z, cubiertas [nm] | 45.1 [30.4, 64.5] / 31.3 | 18.3 / 19.8 | 34.9 [16.2, 56.2] / 18.9 | 31.2 / 33.1 |
| ganancia de D, cubiertas [nm] | −16.7 / −24.1 | −32.5 / −30.4 | −20.8 / −29.2 | −25.1 / −25.1 |
| RMSE z, todas las asociadas [nm] | 240.4 / 244.0 | 267.8 / 262.2 | 240.2 / 244.0 | 268.0 / 262.2 |
| ganancia de D, todas las asociadas [nm] | −1.97 / −2.25 | −2.38 / −2.28 | −2.21 / −2.23 | −2.19 / −2.35 |
| fracción con \|e\| > 300 nm (red → fusión) | 2.07 → 2.09 % / 2.19 → 2.19 % | 2.37 → 2.31 % / 2.52 → 2.52 % | 2.07 → 2.07 % / 2.19 → 2.21 % | |

**Diferencias frente a A45 + Dcl** (IC 95 %):

| | A45 + P2ref + D − A45 + Dcl | P2 + Dp2 − A45 + Dcl |
|---|---|---|
| cobertura | **+0.0315 [+0.0138, +0.0496] / +0.0307 [+0.0138, +0.0485]** | +0.0378 / +0.0375 (sobre otra base de asociadas) |
| incorrectas | **−0.0063 [−0.0107, −0.0022] / −0.0044 [−0.0085, −0.0007]** | −0.0067 [−0.0115, −0.0020] / −0.0032 [−0.0076, +0.0010] |
| RMSE z, correctas | **−12.1 [−13.4, −10.8] / −12.1 [−13.4, −10.9]** | −11.7 / −12.5 |
| triangulación sola, correctas | −13.2 / −13.0 | −13.2 / −13.3 |
| ganancia de D, todas las asociadas | −0.24 [−0.61, +0.09] / +0.02 [−0.30, +0.34] | −0.42 / −0.03 |

**Factorial red × detector.** Los efectos son casi aditivos. El cambio de detector, con la misma red, da lo mismo con A45 y con P2:
- P2 + Dp2 − P2 + Dcl: cobertura +0.035 / +0.028, incorrectas −0.42 / −0.34 puntos, RMSE de correctas −11.2 / −12.1 nm;
- es el mismo efecto que el híbrido frente a A45 + Dcl.

El cambio de red, con el mismo detector P2ref, sobre los emisores cubiertos por las dos fusiones: A45 + P2ref + D − P2 + Dp2 = −0.27 [−0.51, −0.05] / +0.05 [−0.33, +0.42] nm. **La ganancia de D la pone el detector, no la red.**

## 3. Mismos emisores

Bloques `cubiertos_ambos`, `correctos_ambos`, `asociadas_A45` y `comunes_todos`.

| conjunto | n (s0 / s1) | A45 + Dcl | A45 + P2ref + D | Δ [IC] |
|---|---|---|---|---|
| todas las asociadas de A45 (los dos sistemas tienen las mismas) | 5214 / 5244 | 240.4 / 244.0 | 240.2 / 244.0 | −0.24 [−0.61, +0.09] / +0.02 [−0.30, +0.34] |
| cubiertos por los dos | 2193 / 2194 | 26.0 / 26.6 | 14.8 / 16.0 | **−11.2 [−12.9, −9.5] / −10.6 [−12.6, −8.6]** |
| correctos en los dos | 2164 / 2174 | 23.4 / 24.3 | 13.0 / 13.9 | **−10.4 [−11.5, −9.2] / −10.4 [−11.7, −9.2]** |

| conjunto | n (s0 / s1) | A45 + Dcl | P2 + Dp2 | Δ [IC] |
|---|---|---|---|---|
| asociados por las 6 variantes (A45 y P2 con y sin D) | 4950 / 5007 | 226.4 / 228.4 | 234.8 / 243.6 | +8.4 [−7.8, +27.2] / +15.2 [−9.3, +38.6] |
| cubiertos por los dos | 2179 / 2175 | 25.5 / 26.4 | 14.7 / 16.9 | **−10.7 [−12.8, −8.5] / −9.5 [−11.8, −7.0]** |
| correctos en los dos | 2153 / 2151 | 23.2 / 24.1 | 13.0 / 13.5 | **−10.3 [−11.4, −9.0] / −10.5 [−11.8, −9.3]** |

- Sobre los emisores comunes a todas las variantes, el RMSE es de ~230 nm por los ~2 % de errores gruesos (|e| > 300 nm) de las redes. D no los corrige: casi todos están en emisores sin reflejo utilizable (`resultados_physics_informed_paso0.md`, §4.3).
- La diferencia de P2 + Dp2 en ese conjunto (+8 / +15 nm, con IC que incluyen 0) viene de más errores gruesos de la red P2: 1.90 % y 2.16 %, frente a 1.74 % y 1.78 % de A45 + Dcl.

## 4. Desgloses

`pfh_rangos.csv`; `fig_pfh_rangos`.

**Distancia al espejo.** Cobertura e incorrectas son de cada sistema sobre sus asociadas; las celdas dan s0 / s1.

| d [nm] | cobertura A45 + Dcl → híbrido | P2 + Dp2 | incorrectas A45 + Dcl → híbrido | RMSE correctas A45 + Dcl → híbrido [nm] |
|---|---|---|---|---|
| 0–500 | **0.38 → 0.65 / 0.36 → 0.67** | 0.65 / 0.67 | 1.8 → 0 % / 0 → 0 % | **43.0 → 18.4 / 43.8 → 22.4** |
| 500–1000 | 0.60 → 0.68 / 0.59 → 0.69 | 0.69 / 0.70 | 0.4 → 0.3 % / 0.4 → 0.7 % | 29.5 → 14.7 / 29.6 → 15.6 |
| 1000–1500 | 0.64 → 0.70 / 0.65 → 0.71 | 0.73 / 0.71 | 0.3 → 0.2 % / 0.2 → 0.2 % | 24.6 → 15.0 / 26.0 → 15.3 |
| 1500–2000 | 0.62 → 0.65 / 0.61 → 0.63 | 0.65 / 0.64 | 1.3 → 1.6 % / 1.1 → 1.3 % | 26.5 → 14.5 / 26.2 → 14.3 |
| 2000–3000 | 0.57 → 0.59 / 0.57 → 0.59 | 0.60 / 0.60 | 1.7 → 1.0 % / 1.5 → 0.9 % | 26.4 → 15.5 / 27.5 → 15.5 |
| 3000–4000 | 0.47 → 0.46 / 0.46 → 0.45 | 0.47 / 0.46 | 2.5 → 0.6 % / 1.9 → 0.4 % | 29.0 → 16.8 / 28.8 → 17.2 |
| 4000–6000 | 0.31 → 0.33 / 0.31 → 0.33 | 0.34 / 0.34 | 1.8 → 1.7 % / 1.8 → 1.6 % | 30.8 → 17.3 / 32.0 → 18.9 |

Cerca del espejo (< 500 nm), la cobertura casi se duplica y el error de las correctas baja a menos de la mitad. Es la zona de mayor valor geométrico, donde el clásico perdía el reflejo por la exclusión de 2 px.

**SNR del real.** Celdas s0 / s1.

| SNR | cobertura A45 + Dcl → híbrido | RMSE correctas A45 + Dcl → híbrido [nm] | Δ todas las asociadas, mismos emisores, híbrido − A45 + Dcl [nm] |
|---|---|---|---|
| < 2 | 0.13 → 0.01 / 0.13 → 0.00 | 47 / 53 → — | +0.8 / +1.9 (IC incluye 0) |
| 2–3 | 0.27 → 0.03 / 0.26 → 0.04 | 44.6 → 34.2 / 44.5 → 29.4 | **+2.7 [+1.7, +4.8] / +2.0 [+1.2, +3.4]** |
| 3–4.5 | 0.37 → 0.20 / 0.37 → 0.18 | 36.6 → 21.2 / 36.4 → 21.7 | +0.6 [−0.1, +1.3] / **+1.3 [+0.5, +2.4]** |
| 4.5–7 | 0.50 → 0.49 / 0.50 → 0.49 | 30.5 → 20.2 / 31.7 → 20.9 | −0.9 [−2.0, −0.2] / −0.5 |
| 7–10 | 0.59 → 0.71 / 0.59 → 0.72 | 23.9 → 15.2 / 24.5 → 15.8 | **−2.5 / −6.1** |
| 10–15 | 0.67 → 0.85 / 0.67 → 0.85 | 22.9 → 13.1 / 23.1 → 13.8 | **−12.2 [−14.6, −9.9] / −9.0 [−11.3, −6.9]** |
| ≥ 15 | 0.73 → 0.91 / 0.73 → 0.90 | 22.1 → 12.0 / 22.8 → 11.7 | **−8.0 / −8.1** |

**El híbrido es peor que A45 + Dcl en reales débiles** (SNR 2–4.5: +1 a +3 nm, IC que excluyen 0). Ahí el reflejo suele no ser visible: el clásico lo encontraba y la cabeza no (sección 5, D4). Con SNR ≥ 7 es entre 2.5 y 12 nm mejor.

**z del real.** Para el híbrido, la cobertura sube 4–10 puntos con z < −625 nm (por ejemplo, de 0.35 a 0.45 en z < −1875 nm), y es igual con z > 0. El RMSE de las correctas baja de 26–37 a 13–21 nm en todos los rangos. La diferencia sobre todas las asociadas, mismos emisores, va de −1.1 a +0.8 nm por rango, casi siempre con IC que incluye 0. P2 + Dp2 tiene IC muy anchos en z < −1250 nm por los errores gruesos de la red P2 en ese borde (`resultados_p2_vs_a45.md`, §2.3).

## 5. Diagnósticos

`pfh_diagnosticos.csv`; `fig_pfh_diagnosticos`.

**D1. ¿Reflejos más precisos reducen el error de triangulación?** Sí. Sobre los mismos emisores correctamente asociados por A45 + Dcl y por el híbrido (n = 2211 / 2204):

| | clásico | P2ref | Δ [IC] |
|---|---|---|---|
| RMSE z de la triangulación sola [nm] | 25.8 / 26.4 | 14.2 / 14.6 | **−11.6 [−12.9, −10.2] / −11.8 [−13.2, −10.3]** |
| σ robusta / mediana \|e\| de la triangulación [nm] | 15.2 / 11.0 | 9.2 / 6.2 | |
| sesgo de la triangulación [nm] | −7.5 / −7.8 | +0.6 / +0.6 | |
| sesgo de la mancha a lo largo de m (ds′) [nm] | +7.5 / +7.8 | −0.6 / −0.6 | |
| RMSE z de la fusión D [nm] | 23.6 / 24.3 | 13.3 / 13.9 | −10.3 / −10.4 |
| red sola en ese conjunto [nm] | 43.8 / 43.1 | | |

La mejora de la triangulación viene tanto de la dispersión (σ 15 → 9 nm) como de que desaparece el sesgo del centroide clásico (−7.5 nm). En estos pares, la triangulación pesa aún más que antes frente a la red: σ_tri 9 frente a ~40 nm de la red.

**D2. ¿Mejora la cobertura, o el límite sigue siendo la visibilidad?** Cobertura correcta según el reflejo propio del emisor:

| reflejo propio | n | A45 + Dcl | A45 + P2ref + D | techo con correspondencia GT, clásico / P2ref |
|---|---|---|---|---|
| visible | 3310 / 3315 | 0.684 / 0.685 | **0.858 / 0.860** | 0.744 / 0.929 |
| en el FOV, no visible | 1895 / 1920 | **0.249 / 0.245** | 0.040 / 0.032 | 0.327 / 0.057 |
| fuera del FOV | 9 / 9 | 0 | 0 | 0 |
| todas | 5214 / 5244 | 0.525 / 0.523 | 0.559 / 0.556 | 0.591 / 0.600 |

- La cobertura total sube poco, +3 puntos: la cabeza gana 17 puntos en los visibles y pierde 21 en los no visibles.
- **El límite sigue siendo la visibilidad del reflejo.** Con P2ref, D ya empareja el 86 % de los visibles, frente al 93 % del techo de su detector.
- El 36 % de las asociadas tiene el reflejo no visible, y ahí la cabeza casi no entrega nada.
- Mayor recall de reflejos visibles no se tradujo 1:1 en cobertura de fusión: +20 puntos de recall en la cabeza, +3 de cobertura.

**D3. Emisores que P2 + D pierde y el híbrido conserva.**
- Hay 264 / 237 emisores asociados por A45 que P2 no asocia, y 76 / 65 al revés.
- Los perdidos tienen: SNR mediana 5.0 / 3.3; 46 % / 14 % con z < −1875 nm (el borde axial de P2); el reflejo visible en el 42 % / 29 %.
- El híbrido los conserva todos, porque son detecciones de A45, y cubre con D el 33 % / 21 %.
- Su RMSE z es alto con cualquier sistema: A45 426 / 467 nm, el híbrido 426 / 465 nm. Muchos son asociaciones solo laterales (|dz| > 300 nm), así que el aporte del híbrido es **mantenerlos detectados**, no localizarlos bien en z.

**D4. Reflejos que encuentra el clásico pero no P2: ¿dan asociaciones válidas?** Sí.

| | n (s0 / s1) | correctas | reflejo visible | RMSE red → fusión, correctas [nm] |
|---|---|---|---|---|
| solo el clásico empareja (el híbrido no) | 532 / 549 | **97 %** | 18 % / 21 % | **85.4 → 40.9 / 88.0 → 40.6** |
| solo el híbrido empareja | 696 / 710 | 99 % | 96 % / 97 % | 59.9 → 20.9 / 59.4 → 21.3 |
| los dos emparejan | 2245 / 2225 | 99 % | 98 % | 43.9 → 23.6 (clásico) |

- Las asociaciones exclusivas del clásico son casi todas correctas y bajan el error de esos emisores a la mitad: son reflejos no visibles y reales débiles.
- En el 10 % de ellas, la cabeza sí detectó el reflejo, pero D no lo emparejó: la compuerta en z o la asignación lo dejó fuera.
- **El híbrido renuncia a ~540 asociaciones válidas y gana ~700 mejores.** Esto explica que el híbrido sea peor en reales débiles (sección 4) y que su ganancia global sea pequeña.

**Sensibilidad** (no son resultados principales):

| variante | qué mide | resultado |
|---|---|---|
| sin la exclusión de 2 px con P2ref | si la exclusión de D le quita reflejos a la cabeza | cobertura +0.4 / +0.2 puntos; RMSE de correctas igual. En s0 aparece un par incorrecto muy grande (RMSE de cubiertas 72 nm, IC [17, 119]). La exclusión es útil también con la cabeza |
| híbrido con umbral 0.1, elegido en 0–999 con el criterio de Jaccard del clásico (borde de la rejilla) | | cobertura 0.603 / 0.600; incorrectas 0.92 / 0.86 %; RMSE de correctas 17.7 / 18.0 nm; ganancia sobre todas las asociadas −2.54 / −2.63 nm; RMSE z de los TP 63.8 / 65.0 nm. Más cobertura a cambio de algo de precisión. No se usa como resultado principal |

## 6. Consistencia entre semillas

Todas las diferencias principales tienen el mismo signo y magnitud en s0 y s1:
- cobertura +3.15 / +3.07 puntos;
- incorrectas −0.63 / −0.44 puntos;
- RMSE de correctas −12.1 / −12.1 nm;
- mismos emisores cubiertos −11.2 / −10.6 nm;
- Jaccard de P2 + D −0.030 / −0.027.

La interacción entre semillas de (híbrido − A45 + Dcl) no es significativa: ΔJaccard +0.0003 [0.0000, +0.0008] y ΔRMSE z de los TP −0.64 [−1.71, +0.36] nm.

La diferencia entre semillas está en las colas. En s0, el híbrido conserva unos pocos pares incorrectos grandes: RMSE de cubiertas 34.9 nm [16.2, 56.2] frente a 18.9 nm en s1. A45 + Dcl s0 tenía el mismo problema (45.1 nm, nota 1 de `resultados_fusion_espejo_a45.md`).

## Conclusiones

1. **La cabeza de P2 es un mejor detector de reflejos para D.**
   - Triangulación más precisa: σ 15 → 9 nm, sin el sesgo del centroide de −7.5 nm.
   - Menos asociaciones incorrectas: 1.2–1.5 % → 0.75–0.85 %.
   - Algo más de cobertura: +3 puntos, que casi se duplica cerca del espejo.
   - Sobre las asociaciones correctas, D pasa de ~28 a ~16 nm.

   El efecto es del detector: es el mismo con la red A45 que con la red P2.
2. **P2 + D no supera a A45 + D en global**, porque la red P2 detecta ~3 puntos menos de reales. Donde D actúa, P2 + D y el híbrido son equivalentes (diferencia ≤ 0.3 nm).
3. **El híbrido A45 + P2ref + D supera a A45 + D en todo lo condicionado** (cubiertas, correctas, cerca del espejo, SNR alta) **y empata en lo global** (Jaccard idéntico; RMSE global con IC que incluyen 0).
   - El RMSE global no se mueve porque lo dominan los ~2 % de errores gruesos sin reflejo útil.
   - Además, la cabeza deja fuera los reflejos no visibles, que el clásico emparejaba correctamente y con ganancia (D4).
4. **La cobertura de la fusión no la limita el detector, sino la visibilidad del reflejo.** Con P2ref, D empareja el 86 % de los emisores con reflejo visible, cerca del techo del detector (93 %). El 36 % de las asociadas no tiene un reflejo visible y casi todos los errores gruesos están ahí.

**Referencia para P3: A45 + P2ref + D.**
- Separa limpiamente el detector (P2ref) de la red de reales (A45).
- Conserva la detección de A45.
- Es la mejor fusión explícita medida: correctas a ~16 nm, 0.75–0.85 % de incorrectas.

Implicaciones para el diseño de P3 (no implementadas; requieren discusión y aprobación):
- **El objetivo a superar es el híbrido**, no A45 + D. Una P3 que solo iguale la fusión explícita con P2ref no aporta.
- **Lo que queda por ganar no está en los emisores con reflejo visible** (correctas a ~16 nm, cerca de la cota de la triangulación). Está en:
  - los **no visibles** (36 % de las asociadas), donde el clásico aún extrae información (D4, 85 → 41 nm);
  - los **errores gruesos sin reflejo**.
- Una opción a discutir es la unión de detectores (P2ref ∪ clásico) dentro de la misma lógica D. No se probó.
- Si P3 se entrena multitarea sobre la red de reales, hay que vigilar la pérdida de recall que mostró P2 (−3 puntos). El híbrido la evita con dos redes.

## Limitaciones

- **Dos semillas por red.** La variabilidad de entrenamiento se estima con un grado de libertad.
- **El híbrido usa dos redes** (dos pasadas): A45 para los reales y P2 solo por su cabeza. Como arquitectura de referencia no es una red única.
- **σ_tri de P2ref usa la conf de la cabeza** como variable de calidad, en lugar de la SNR de la mancha, calibrada en 0–999. Es la única calibración nueva. Las demás constantes de D (compuertas de 3σ, exclusión de 2 px, lado) se mantuvieron.
- **El RMSE sobre todas las asociadas y el global lo dominan los errores gruesos** (|e| > 300 nm). Por eso las diferencias que importan para el detector aparecen en las métricas condicionadas, que son una selección (cubiertas y correctas). Se reportan siempre los dos tipos.
- **Simulación** con β = 45° exacto, geometría calibrada perfecta, espejo ideal y variante cerca. La sensibilidad a errores de calibración (~110 nm por grado de β, ~98 nm por px de línea; `resultados_fusion_espejo_a45.md`) afecta igual a todos los sistemas. No se recalculó con P2ref.
- **Por cuadro, sin tracking.**
- **La visibilidad** es la definición del simulador (SNR ≥ 3.46), no una medida experimental.

## Archivos

| archivo | contenido |
|---|---|
| `figuras/p2_fusion_hibrida.py` | este análisis: `manifiesto`, `regresion`, `evaluar`, `analisis`, `verificar` |
| `figuras/p2_fusion_hibrida/pfh_regresion.csv`, `pfh_verificacion.csv`, `pfh_entradas_sha256.json`, `pfh_meta.json` | regresión de A45 + D, coordenadas, verificación, manifiesto, parámetros |
| `figuras/p2_fusion_hibrida/pfh_sistemas.csv` | calibración de cada sistema y semilla: detector, σ_t, σ_tri de calibración, ρ, manchas |
| `figuras/p2_fusion_hibrida/pfh_metricas.csv` | global, fusión, diferencias, mismos emisores (todos los bloques con IC) |
| `figuras/p2_fusion_hibrida/pfh_rangos.csv`, `pfh_diagnosticos.csv` | desgloses (distancia, SNR, z) y diagnósticos D1–D4 |
| `figuras/p2_fusion_hibrida/fig_pfh_{sistemas,rangos,diagnosticos}.{png,pdf}` | figuras |
| `localizacion/datos/p2_fusion_hibrida/` (ignorado por git) | tabla por detección de cada sistema y semilla, y el GT del test |

![Sistemas](../figuras/p2_fusion_hibrida/fig_pfh_sistemas.png)

*`fig_pfh_sistemas`. Métricas globales (fila 1) y de fusión (filas 2–3) por sistema; círculos s0, cuadrados s1.*

![Rangos](../figuras/p2_fusion_hibrida/fig_pfh_rangos.png)

*`fig_pfh_rangos`. Cobertura, RMSE sobre todas las asociadas y diferencia frente a A45 + Dcl sobre los mismos emisores, por distancia al espejo, SNR y z.*

![Diagnósticos](../figuras/p2_fusion_hibrida/fig_pfh_diagnosticos.png)

*`fig_pfh_diagnosticos`. a) Error de la triangulación sola sobre los mismos pares correctos, con la red sola como referencia. b) Cobertura correcta según el reflejo propio. c) Asociaciones incorrectas por distancia al espejo.*
