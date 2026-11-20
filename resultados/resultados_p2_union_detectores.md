# Unión de detectores de reflejos para D: A45 + {P2ref ∪ clásico} + D

Análisis sin entrenar nada. Es la última alternativa de fusión explícita antes de P3. Continúa `resultados_p2_fusion_hibrida.md`, donde el híbrido A45 + P2ref + D mejoró mucho las asociaciones correctas pero no el RMSE axial global, y perdía las asociaciones válidas de reflejos débiles que solo encuentra el detector clásico (D4).

**Objetivo.** Conservar la precisión de los reflejos de P2 y recuperar esas asociaciones del clásico.

## Resumen

Valores s0 / s1 en las imágenes 1000–1999; IC 95 % por bootstrap pareado de imágenes.

| pregunta | respuesta |
|---|---|
| 1. ¿La unión mejora la cobertura frente a cada detector por separado? | **Sí.** 67.4 % / 67.2 %, frente a 53.3 / 52.9 % del clásico (+14.1 [+12.9, +15.4] / +14.3 [+13.1, +15.5] puntos) y 56.4 / 56.0 % de P2ref (+11.0 [+9.9, +12.1] / +11.2 [+10.2, +12.3]). Supera también el techo de cada detector por separado con correspondencia GT (59–61 %); el de la unión es 72 %. |
| 2. ¿Mantiene la precisión geométrica de P2? | **Sí, exactamente, donde P2ref ya asociaba.** Sobre los 2941 / 2935 emisores que cubre el híbrido, la unión da el mismo reflejo, la misma z y el mismo RMSE (diferencia 0): ninguna asociación del híbrido cambia ni se pierde. El RMSE sobre "sus correctas" sube de 15.7 a 21.8 nm y de 16.1 a 22.6 nm solo porque se suman las asociaciones nuevas, más difíciles (~41 nm). |
| 3. ¿Recupera los reflejos débiles que P2 no detecta? | **Sí.** 572 / 589 asociaciones nuevas, todas de origen clásico, el 95 % correctas. Solo el 8–10 % tiene el reflejo visible. Bajan el error de esos emisores de 89.7 a 52.5 nm y de 91.4 a 54.3 nm (en las correctas, de 88 a 41 nm). |
| 4. ¿Aumentan los errores de asociación? | **Sí frente al híbrido; no frente al clásico.** Incorrectas: 1.57 % / 1.36 %, frente a 0.85 / 0.75 % del híbrido (+0.72 [+0.40, +1.03] / +0.61 [+0.33, +0.92] puntos) y 1.48 / 1.19 % de A45 + Dcl (+0.09 / +0.17, IC que incluyen 0). Las 30 / 26 incorrectas nuevas frente al híbrido son todas de origen clásico. |
| 5. ¿Hay una mejora axial global estadísticamente respaldada? | **Sí, por primera vez en la fusión explícita.** RMSE z de los TP del cilindro: 60.3 / 61.7 nm, frente a 65.7 / 66.5 de A45 + Dcl (−5.48 [−6.47, −4.53] / −4.87 [−5.76, −3.97]), a 65.0 / 66.5 del híbrido (−4.78 [−5.81, −3.76] / −4.81 [−5.78, −3.92]) y a 73.5 / 74.6 de A45 sola (−13.3 / −12.9). Sobre todas las asociadas, sin quitar extremos: −1.46 [−1.88, −1.13] / −1.23 [−1.60, −0.91] nm frente a A45 + Dcl. Jaccard igual. |
| 6. Limitaciones para P3 | Los errores gruesos no cambian: 108 / 115 antes y después, y el 84–87 % no tiene reflejo visible. Las asociaciones de origen clásico son ruidosas (σ_tri ≈ 39 nm). Las incorrectas nuevas cuestan ~150 nm cada una. El sistema requiere dos redes y un detector clásico (ver Conclusiones). |

## Protocolo

```bash
PY=~/miniforge3/envs/tesis/bin/python
$PY figuras/p2_union_detectores.py manifiesto regresion          # ~20 s
$PY figuras/p2_union_detectores.py evaluar analisis verificar    # ~50 s
```

**Sistemas** (A45 s, `mejor.pt`, para todos los reales):
- A45 sola;
- A45 + Dcl, la D original;
- A45 + P2ref + D, el híbrido;
- **A45 + unión + D**, el nuevo.

`figuras/p2_union_detectores.py` importa `fusion_espejo` y `p2_fusion_hibrida`, sin modificarlos.

**Candidatos de la unión.** Ninguno usa GT.
1. **Cada fuente con su punto de operación ya fijado:**
   - cabeza de P2 con conf ≥ 0.4 (fijado antes de entrenar);
   - manchas clásicas con r = 2 y k = 4.5 (elegidos en 0–999 en `resultados_fusion_espejo_a45.md`);
   - a las dos se les quitan las detecciones a ≤ 2 px de un real de A45, la exclusión de D.
2. **Desduplicación.** En cada imagen, emparejamiento húngaro entre P2 y el clásico, con distancia lateral ≤ r_dup.
   - Si los dos detectan el mismo reflejo, el par da un candidato con la posición y la conf de P2 (origen `ambos`).
   - Lo que no se empareja conserva su fuente (origen `p2` o `clasico`).
   - Se registra el origen y los índices de las dos fuentes.
3. **Radio r_dup, calibrado en 0–999.** Es un parámetro nuevo. Se barrió de 25 a 300 nm minimizando los errores de desduplicación: pares fusionados de reflejos GT distintos, más el mismo reflejo GT visto por las dos fuentes y no fusionado. Se toma el menor radio que alcanza el mínimo. Sale **175 nm (s0) y 200 nm (s1)**, mínimos interiores de la rejilla (`pud_dedup_calibracion_s*.csv`). El valor a priori de 150 nm (la tolerancia de correspondencia) se corrió como sensibilidad.

**Incertidumbre separada por origen.** Se calibra en 0–999 con `fusion_espejo.calibrar` sobre los candidatos de cada origen:

| modelo | candidatos | σ_t | σ_tri de los pares de calibración | sesgo de la triangulación | variable de σ_tri |
|---|---|---|---|---|---|
| P2 | `ambos` y `p2` | 13.7 / 14.0 nm | 11.7 / 11.7 nm | −0.7 / −0.5 nm | conf de la cabeza |
| clásico | `clasico` | 45.3 / 45.7 nm | 39.4 / 38.4 nm | −10.3 / −10.7 nm | snr de la mancha |

Las manchas clásicas que sobreviven a la unión son las débiles, con el doble de dispersión que el clásico completo (σ_t 21.6, σ_tri 19.2 nm). Separar los modelos evita darles el peso de P2. La red usa la σ_A(conf) de D.

**Asociación y fusión.** Es `fusion_espejo.emparejar_D` generalizado a un σ_t por candidato: compuerta |dt| < 3σ_t,j y χ² con σ_t,j. Lo demás es la D validada:
- asignación húngara (`_asignar`);
- compuerta en z de 3σ combinada;
- lado s′ < s;
- fusión por varianza inversa (`fusionar`).

**Métricas e intervalos.** Las de `resultados_p2_fusion_hibrida.md`, sobre las detecciones de A45 asociadas a un emisor evaluable (las mismas 5214 / 5244 para los cuatro sistemas). Bootstrap de 2000 remuestreos de las imágenes 1000–1999 (semilla 20261125), pareado entre sistemas.

### Comprobaciones antes del análisis

`pud_regresion.csv`: 16 de 16 pasan.

| | comprobación | resultado |
|---|---|---|
| R1 | A45 + Dcl y el híbrido por la vía de `fusion_espejo` frente a sus archivos de `p2_fusion_hibrida` (y A45 + Dcl frente a `detecciones_A45` de `fusion_espejo_a45`) | máx. \|Δz\| 4.5·10⁻¹³ nm en las 10 823 / 10 873 detecciones |
| R2 | la D reimplementada (σ_t por candidato, constante, una sola fuente) frente a `fusion_espejo.brazos` | mismas asignaciones y \|Δz\| = 0 para el clásico y para P2ref |
| C1 | conservación: cada detección de cada fuente aparece una sola vez en la unión | s0: P2 6757 + clásico 8102 → 5332 `ambos`, 1425 `p2`, 2770 `clasico`. s1: 6674 + 8087 → 5316, 1358, 2771 |
| C2 | duplicados | **0 pares P2–clásico a ≤ r_dup tras la unión**. Informativo, en evaluación: 17 / 17 reflejos GT con dos candidatos a ≤ 150 nm, ninguno de fuentes distintas a ≤ r_dup |
| C3 | radio calibrado en 0–999 | 175 nm: 43 errores (41 reflejos distintos fusionados, 2 sin fusionar, de 2735 pares). 200 nm: 41 errores (41, 0, de 2726). Con 150 nm, 49 errores; con 25 nm, 839. La distancia P2–clásico de los pares tiene mediana 15 nm y p99 145–151 nm |
| C4 | coordenadas | las posiciones de la unión son las de su fuente, sin transformar; px = 98.4848 nm y la misma geometría. La equivalencia de coordenadas entre P2 y el clásico para el mismo reflejo ya se verificó: mediana Δx, Δy < 0.5 nm (`resultados_p2_fusion_hibrida.md`, C3) |

**Fusiones de reflejos distintos.** Los ~41 pares que juntan dos reflejos GT distintos (1.5 % de los `ambos`) no se pueden evitar con ningún radio: con 25 nm todavía hay 7–10. Son reflejos que se superponen.

Verificación final (`pud_verificacion.csv`, 3 de 3):
- los cuatro sistemas tienen exactamente las mismas detecciones de A45;
- las referencias coinciden con `p2_fusion_hibrida`;
- donde no hay reflejo, la z es la de A45;
- las 87 entradas de solo lectura no cambiaron.

## 1. Reales: detección y RMSE global

Valores s0 / s1 (`pud_metricas.csv`, bloque `global`).

| | A45 | A45 + Dcl | A45 + P2ref + D | **A45 + unión + D** |
|---|---|---|---|---|
| TP / FP | 5106 / 240 · 5129 / 264 | 5105 / 241 · 5129 / 264 | 5106 / 240 · 5129 / 264 | 5106 / 240 · 5130 / 263 |
| recall | 0.7916 / 0.7952 | 0.7915 / 0.7952 | 0.7916 / 0.7952 | 0.7916 / 0.7953 |
| precisión | 0.9551 / 0.9510 | 0.9549 / 0.9510 | 0.9551 / 0.9510 | 0.9551 / 0.9512 |
| Jaccard | 0.7632 / 0.7639 | 0.7630 / 0.7639 | 0.7632 / 0.7639 | 0.7632 / 0.7642 |
| **RMSE z de los TP** [nm] | 73.54 [71.00, 76.24] / 74.56 [71.95, 77.17] | 65.75 [63.29, 68.32] / 66.54 [63.98, 69.13] | 65.05 [61.97, 68.13] / 66.48 [63.49, 69.51] | **60.27 [57.58, 63.06] / 61.67 [58.81, 64.42]** |

**Diferencias del RMSE z de los TP** (IC 95 %):

| | s0 | s1 |
|---|---|---|
| unión − A45 | −13.26 [−14.43, −12.15] | −12.89 [−14.15, −11.76] |
| **unión − A45 + Dcl** | **−5.48 [−6.47, −4.53]** | **−4.87 [−5.76, −3.97]** |
| **unión − híbrido** | **−4.78 [−5.81, −3.76]** | **−4.81 [−5.78, −3.92]** |
| híbrido − A45 + Dcl (referencia) | −0.70 [−2.02, +0.65] | −0.06 [−1.24, +1.14] |

D solo mueve z, así que la detección no cambia: ΔJaccard ≤ 0.0003.

## 2. Fusión: cobertura, asociaciones y error axial

Sobre las asociadas de A45 (`pud_metricas.csv`, bloques `fusion` y `fusion_dif`).

| | A45 + Dcl | A45 + P2ref + D | **A45 + unión + D** |
|---|---|---|---|
| **cobertura** | 0.533 [0.518, 0.548] / 0.529 [0.514, 0.544] | 0.564 / 0.560 | **0.674 [0.659, 0.690] / 0.672 [0.657, 0.687]** |
| techo con correspondencia GT | 0.591 / 0.591 | 0.611 / 0.600 | 0.724 / 0.719 |
| asociaciones correctas (n) | 2736 / 2741 | 2916 / 2913 | **3458 / 3476** |
| asociaciones incorrectas (n) | 41 / 33 | 25 / 22 | 55 / 48 |
| **incorrectas (% de las cubiertas)** | 1.48 / 1.19 | **0.85 / 0.75** | 1.57 / 1.36 |
| correctas (% de las asociadas) | 52.5 / 52.3 | 55.9 / 55.6 | **66.3 / 66.3** |
| **RMSE z, asociaciones correctas** [nm] | 27.7 / 28.2 | **15.7 / 16.1** | 21.8 [20.6, 23.1] / 22.6 [21.3, 23.9] |
| red sola sobre esas correctas [nm] | 54.2 / 54.9 | 48.2 / 47.7 | 56.3 / 56.6 |
| triangulación sola, correctas [nm] | 30.1 / 30.3 | 16.9 / 17.2 | 23.5 / 23.7 |
| ganancia de D, correctas [nm] | −26.5 / −26.6 | −32.5 / −31.6 | **−34.5 / −34.1** |
| RMSE z, todas las asociadas [nm] | 240.4 / 244.0 | 240.2 / 244.0 | **239.0 / 242.8** |
| ganancia de D, todas las asociadas [nm] | −1.97 / −2.25 | −2.21 / −2.23 | **−3.42 [−4.31, −2.74] / −3.48 [−4.21, −2.92]** |
| fracción con \|e\| > 300 nm | 2.09 / 2.19 % | 2.07 / 2.21 % | 2.07 / 2.19 % |

**Diferencias de la unión** (IC 95 %):

| | frente a A45 + Dcl | frente al híbrido |
|---|---|---|
| cobertura | +0.141 [+0.129, +0.154] / +0.143 [+0.131, +0.155] | +0.110 [+0.099, +0.121] / +0.112 [+0.102, +0.123] |
| incorrectas | +0.0009 [−0.0036, +0.0053] / +0.0017 [−0.0026, +0.0059] | **+0.0072 [+0.0040, +0.0103] / +0.0061 [+0.0033, +0.0092]** |
| RMSE de las correctas (conjuntos distintos) | −5.9 / −5.7 nm | +6.2 / +6.4 nm |
| ganancia de D, correctas | −7.9 / −7.5 nm | −1.9 [−3.5, −0.4] / −2.5 [−4.3, −0.8] nm |
| **RMSE z, todas las asociadas** | **−1.46 [−1.88, −1.13] / −1.23 [−1.60, −0.91]** | **−1.21 [−1.62, −0.91] / −1.25 [−1.62, −0.93]** |

El RMSE de las correctas no se compara entre sistemas: cada uno tiene su propio conjunto. La comparación limpia es la de la sección 3.

## 3. Exactamente los mismos emisores

Los cuatro sistemas comparten las asociadas de A45 (`pud_metricas.csv`, bloque `mismos`). RMSE z en nm; las celdas dan s0 / s1.

| conjunto | n | A45 | A45 + Dcl | híbrido | **unión** | unión − A45 + Dcl | unión − híbrido |
|---|---|---|---|---|---|---|---|
| todas las asociadas | 5214 / 5244 | 242.4 / 246.3 | 240.4 / 244.0 | 240.2 / 244.0 | **239.0 / 242.8** | **−1.46 / −1.23** | **−1.21 / −1.25** |
| cubiertas por los tres D | 2245 / 2225 | 54.5 / 43.7 | 44.4 / 26.6 | 38.1 / 16.0 | 38.1 / 16.0 | −6.2 [−13.5, −3.8] / −10.6 [−12.6, −8.6] | **0 / 0** |
| correctas en los tres D | 2211 / 2204 | 43.8 / 43.1 | 23.6 / 24.3 | 13.3 / 13.9 | 13.3 / 13.9 | −10.3 / −10.4 | **0 / 0** |
| cubiertas por la unión y el híbrido | 2941 / 2935 | 55.8 / 48.0 | 48.5 / 37.4 | 34.9 / 18.9 | 34.9 / 18.9 | −13.5 / −18.5 | **0 / 0** |
| cubiertas por la unión y el clásico | 2703 / 2698 | 61.2 / 54.0 | 44.6 / 30.5 | 49.8 / 39.4 | 39.6 / 23.8 | −5.0 [−8.8, −3.3] / −6.7 [−8.1, −5.5] | −10.2 / −15.6 |
| cubiertas solo por la unión (no por el híbrido) | 572 / 589 | 89.7 / 91.4 | 60.9 / 61.8 | 89.7 / 91.4 | **52.5 / 54.3** | −8.4 [−13.9, −3.5] / −7.5 [−14.0, −1.1] | −37.2 / −37.1 |

- **Donde el híbrido asocia, la unión es idéntica a él** (diferencia exactamente 0): **conserva la precisión de P2**. Ninguna asociación del híbrido se pierde ni cambia de reflejo (`pud_origen.csv`, "frente al híbrido").
- La ganancia global de la unión viene de las 572 / 589 asociaciones nuevas.
- En esas asociaciones nuevas la unión también es mejor que A45 + Dcl (−8.4 / −7.5 nm). Para el mismo reflejo débil, el modelo de incertidumbre propio del origen clásico pondera mejor que la D original.

## 4. Por origen del reflejo emparejado

`pud_origen.csv`; valores s0 / s1.

| origen | asociaciones | correctas | reflejo visible | RMSE z red → unión [nm] | correctas: red → unión [nm] |
|---|---|---|---|---|---|
| `ambos` (posición de P2) | 2405 / 2418 | 99.1 / 99.3 % | 97.6 / 97.7 % | 54.7 → 37.2 / 45.0 → 16.7 | 44.9 → 14.1 / 44.6 → 14.7 |
| `p2` (solo la cabeza) | 536 / 517 | 99.3 / 99.0 % | 95.2 / 97.1 % | 60.6 → 21.9 / 60.4 → 26.6 | 60.7 → 21.3 / 60.2 → 21.7 |
| **`clasico` (solo el clásico)** | **572 / 589** | **94.8 / 95.6 %** | 8.4 / 9.9 % | **89.7 → 52.5 / 91.4 → 54.3** | **87.8 → 41.5 / 89.5 → 42.3** |

**Candidatos en 1000–1999:**
- `ambos`: 2597 / 2590, de los que 2595 / 2589 son un reflejo GT;
- `p2`: 732 / 686, con 721 / 680 reflejos GT;
- `clasico`: 1378 / 1379, con solo 726 / 744 reflejos GT (53 %). El resto son manchas espurias o del fondo.

Aun así, las compuertas de D emparejan casi solo las buenas: de los ~730 reflejos GT de origen clásico salen ~580 asociaciones, el 95 % correctas.

**Reflejos recuperados exclusivamente por el clásico:** 726 / 744 candidatos que son reflejos GT, y **572 / 589 asociaciones**, de las que 542 / 563 son correctas.

**Asociaciones incorrectas nuevas:**
- **frente al híbrido:** 30 / 26, todas de origen clásico, con RMSE de 146 / 168 nm. Ninguna incorrecta del híbrido se corrige ni desaparece;
- **frente a A45 + Dcl:** 36 / 31 nuevas (22 / 19 de origen clásico, 10 / 7 `ambos`, 4 / 5 `p2`), frente a 22 / 16 incorrectas de A45 + Dcl que desaparecen.

## 5. Errores axiales gruesos (|e| > 300 nm)

Sobre las asociadas de A45 en 1000–1999 (`pud_gruesos.csv`). No se quitó ningún valor extremo de ninguna métrica.

| s0 / s1 | A45 + Dcl | A45 + P2ref + D | A45 + unión + D |
|---|---|---|---|
| errores gruesos de A45 | 108 / 115 | 108 / 115 | 108 / 115 |
| cubiertos por D | 1 / 1 | 1 / 0 | 3 / 4 |
| corregidos (\|e\| ≤ 300 nm tras la fusión) | 0 / 1 | 0 / 0 | **1 / 3** |
| mejorados, pero aún > 300 nm | 0 / 0 | 0 / 0 | 0 / 0 |
| **sin cambio** (sin reflejo emparejado) | **107 / 114** | **107 / 115** | **105 / 111** |
| empeorados | 1 / 0 | 1 / 0 | 2 / 1 |
| nuevos errores gruesos | 1 / 1 | 0 / 1 | 1 / 3 |
| errores gruesos tras la fusión | 109 / 115 | 108 / 116 | 108 / 115 |
| errores gruesos sin reflejo visible | 84 % / 87 % | | |
| no gruesos: mejorados > 50 nm / empeorados > 50 nm | 415 / 66 · 424 / 62 | 470 / 7 · 471 / 13 | **630 / 25 · 650 / 37** |

- **Ningún sistema de fusión explícita toca los errores gruesos.** La unión corrige 1 / 3 y crea 1 / 3: el balance neto es 0.
- El 84–87 % de esos emisores no tiene reflejo visible. Los pocos que tienen reflejo los deja pasar la compuerta en z, que se centra en la z errónea de la red.
- Por eso el RMSE sobre todas las asociadas baja solo ~1.3 nm. La mejora de 5 nm en el RMSE de los TP viene de la cola de 50–300 nm: 630 / 650 emisores mejoran más de 50 nm, frente a 470 del híbrido y ~420 del clásico.

## 6. Desgloses

`pud_rangos.csv`; `fig_pud_rangos`. RMSE z sobre todas las asociadas, mismos emisores, unión menos cada referencia [nm, IC 95 %]; las celdas dan s0 / s1.

| SNR del real | n | cobertura: clásico / híbrido / unión | unión − A45 + Dcl | unión − híbrido |
|---|---|---|---|---|
| < 2 | 93 / 102 | 0.13 / 0.01 / 0.14 · 0.13 / 0.00 / 0.16 | 0.0 / −0.7 | −1.5 [−4.2, −0.1] / −2.2 [−5.4, −0.4] |
| 2–3 | 442 / 459 | 0.27 / 0.03 / 0.33 · 0.26 / 0.04 / 0.33 | −0.5 / −0.2 | **−3.0 [−5.0, −1.9] / −2.4 [−3.9, −1.3]** |
| 3–4.5 | 822 / 828 | 0.37 / 0.20 / 0.45 · 0.37 / 0.18 / 0.44 | −1.1 / −0.7 | −1.8 / −2.0 |
| 4.5–7 | 1116 / 1113 | 0.50 / 0.49 / 0.62 · 0.50 / 0.49 / 0.62 | −2.1 / −1.7 | −1.2 / −1.2 |
| 7–10 | 1014 / 1016 | 0.59 / 0.71 / 0.76 · 0.59 / 0.72 / 0.77 | −2.8 / −6.5 | −0.1 / −0.4 (IC incluye 0) |
| 10–15 | 1258 / 1256 | 0.67 / 0.85 / 0.87 · 0.67 / 0.85 / 0.87 | **−6.6 / −9.9** | +0.1 / +0.1 (IC incluye 0) |
| ≥ 15 | 469 / 470 | 0.73 / 0.91 / 0.92 · 0.73 / 0.90 / 0.91 | **−7.4 / −6.9** | +0.1 / −0.1 (IC incluye 0) |

- La unión corrige la debilidad del híbrido en los reales débiles. En SNR 2–3, frente al híbrido: −3.0 / −2.4 nm. Frente al clásico es igual o mejor en todos los rangos.
- En los reales brillantes conserva toda la ventaja del híbrido: −7 a −10 nm frente al clásico.

| distancia al espejo [nm] | n | cobertura: clásico / híbrido / unión | unión − A45 + Dcl | unión − híbrido |
|---|---|---|---|---|
| 0–500 | 149 / 151 | 0.38 / 0.65 / 0.68 · 0.36 / 0.67 / 0.70 | **−3.4 [−14.7, −1.3] / −4.8 [−21.2, −2.1]** | −1.0 / −0.5 |
| 500–1000 | 432 / 438 | 0.60 / 0.68 / 0.76 · 0.59 / 0.69 / 0.76 | −2.1 / −2.2 | −2.1 / −2.1 |
| 1000–1500 | 611 / 619 | 0.64 / 0.70 / 0.78 · 0.65 / 0.71 / 0.80 | −2.0 / −1.0 | −1.6 / −2.3 |
| 1500–2000 | 751 / 757 | 0.62 / 0.65 / 0.75 · 0.61 / 0.63 / 0.74 | −1.3 / −1.5 | −1.4 / −1.4 |
| 2000–3000 | 1550 / 1556 | 0.57 / 0.59 / 0.72 · 0.57 / 0.59 / 0.71 | −1.3 / −1.0 | −1.1 / −1.1 |
| 3000–4000 | 1180 / 1175 | 0.47 / 0.46 / 0.60 · 0.46 / 0.45 / 0.59 | −1.3 / −0.8 | −1.0 / −1.0 |
| 4000–6000 | 541 / 548 | 0.31 / 0.33 / 0.43 · 0.31 / 0.33 / 0.44 | −0.7 / −0.4 | −0.6 / −0.7 |

- La unión es mejor que las dos referencias en todos los rangos de distancia. Casi todos los IC excluyen 0. Las excepciones son el rango 0–500 nm frente al híbrido (s0 [−6.5, +0.0], s1 [−3.4, +0.2]) y 1000–1500 nm frente a A45 + Dcl en s1 ([−3.9, +0.6]).
- La cobertura sube 10–14 puntos frente al clásico en todas las distancias, y 2–13 frente al híbrido.
- Las incorrectas por rango están en 0–2.1 %, como el clásico (0.3–2.5 %).

## 7. Sensibilidad: r_dup = 150 nm (el valor a priori)

| r_dup = 150 frente al calibrado (175 / 200 nm) | s0 | s1 |
|---|---|---|
| cobertura | +0.0006 | +0.0015 |
| incorrectas | +0.14 [+0.03, +0.28] puntos | +0.20 [+0.08, +0.35] puntos |
| RMSE z de los TP | 60.39 frente a 60.27 nm | 61.77 frente a 61.67 nm |
| RMSE z, todas las asociadas | +0.03 nm | +0.03 nm |

La conclusión no depende del radio. El calibrado es levemente mejor en incorrectas, porque con 150 nm quedan algunos pares del mismo reflejo sin fusionar.

## 8. Consistencia entre semillas

Todos los efectos principales tienen el mismo signo y magnitud similar en s0 y s1:
- cobertura +14.1 / +14.3 puntos frente al clásico;
- RMSE de los TP −5.5 / −4.9 nm;
- todas las asociadas −1.46 / −1.23 nm;
- incorrectas frente al híbrido +0.72 / +0.61 puntos;
- asociaciones de origen clásico 572 / 589, correctas el 95 / 96 %.

La única diferencia está en las colas de s0 (RMSE de las cubiertas, 38 nm [24, 56]), que ya traían A45 + Dcl y el híbrido (`resultados_p2_fusion_hibrida.md`, §6).

## Conclusiones

1. **La unión hace lo que se buscaba.**
   - Conserva sin cambios todas las asociaciones del híbrido, con la precisión de P2: correctas a 13–14 nm sobre los mismos emisores.
   - Recupera 572 / 589 asociaciones de reflejos débiles del clásico, el 95 % correctas, que bajan el error de esos emisores de ~90 a ~53 nm.
2. **Hay una mejora axial global estadísticamente respaldada,** en las dos semillas y sin quitar extremos:
   - RMSE z de los TP, −4.9 a −5.5 nm frente a A45 + Dcl y −4.8 nm frente al híbrido;
   - todas las asociadas, −1.2 a −1.5 nm;
   - la cobertura sube de 53 % a 67 %.
3. **El costo son las asociaciones incorrectas de origen clásico:** 30 / 26 más que el híbrido, ~150 nm cada una. La tasa vuelve al nivel de la D original (1.4–1.6 %), no la empeora.
4. **El límite que queda no es la fusión explícita.** Los ~110 errores gruesos por semilla (2 % de las asociadas) no cambian con ningún sistema, y el 84–87 % no tiene reflejo visible. Es lo que domina el RMSE sobre todas las asociadas (~240 nm).

**Referencia para P3.** La mejor fusión explícita medida es **A45 + unión + D**. P3 debería compararse contra ella:
- RMSE z de los TP: 60.3 / 61.7 nm;
- cobertura: 67 %;
- correctas: 66 % de las asociadas.

## Limitaciones para P3

- **Errores gruesos sin reflejo** (~2 % de las asociadas, 84–87 % sin reflejo visible). La geometría explícita no tiene evidencia para corregirlos. Una P3 que aprenda a fusionar en el volumen tampoco tendría reflejo ahí (`resultados_physics_informed_paso0.md`, §4.3: "ausente sin ajeno"). Esos errores vienen de la red de reales.
- **Asociación cuando la red está muy equivocada.** La compuerta en z se centra en la z de la red. Los pocos errores gruesos con reflejo no se corrigen, y algunas incorrectas nuevas (origen clásico, ~150 nm) son justamente reflejos coherentes con una z errónea.
- **Reflejos débiles.** Las asociaciones de origen clásico tienen σ_tri ≈ 39 nm y sesgo de −10 nm. Hay margen si un detector aprendido localizara bien también los reflejos no visibles; la cabeza de P2 no se entrenó con ellos.
- **Complejidad del sistema.** Dos redes (A45 para los reales, P2 por su cabeza) más un detector clásico, con dos modelos de incertidumbre y un radio de desduplicación. Una P3 de una sola red tendría que igualar esto sin la pérdida de recall que mostró P2 (−3 puntos).
- **Validez externa.** Simulación con β = 45° exacto, geometría calibrada perfecta, espejo ideal, variante cerca, por cuadro y sin tracking. La sensibilidad a errores de calibración (~110 nm por grado de β, ~98 nm por px de línea) se aplica igual y no se recalculó.
- **Dos semillas.** La variabilidad de entrenamiento se estima con un grado de libertad.
- **Etiquetas solo para evaluar.** La regla de desduplicación y los modelos de incertidumbre se calibraron con GT, pero solo en 0–999. Ningún parámetro se eligió mirando 1000–1999.

## Archivos

| archivo | contenido |
|---|---|
| `figuras/p2_union_detectores.py` | este análisis: `manifiesto`, `regresion`, `evaluar`, `analisis`, `verificar` (no modifica `fusion_espejo.py` ni `p2_fusion_hibrida.py`) |
| `figuras/p2_union_detectores/pud_regresion.csv`, `pud_verificacion.csv`, `pud_entradas_sha256.json`, `pud_meta.json` | comprobaciones, manifiesto y parámetros |
| `figuras/p2_union_detectores/pud_dedup_calibracion_s{0,1}.csv`, `pud_calibracion.csv` | barrido del radio (0–999) y calibración por origen |
| `figuras/p2_union_detectores/pud_metricas.csv` | global, fusión, diferencias, mismos emisores, con IC |
| `figuras/p2_union_detectores/pud_origen.csv`, `pud_gruesos.csv`, `pud_rangos.csv` | por origen, asociaciones incorrectas nuevas, errores gruesos, desgloses |
| `figuras/p2_union_detectores/fig_pud_{sistemas,rangos,origen_gruesos}.{png,pdf}` | figuras |
| `localizacion/datos/p2_union_detectores/` (ignorado por git) | tablas por detección y candidatos de la unión con su origen |

![Sistemas](../figuras/p2_union_detectores/fig_pud_sistemas.png)

*`fig_pud_sistemas`. Cobertura, incorrectas, RMSE de las correctas (cada sistema sobre las suyas), RMSE z de los TP, RMSE sobre todas las asociadas y ganancia de D; círculos s0, cuadrados s1.*

![Rangos](../figuras/p2_union_detectores/fig_pud_rangos.png)

*`fig_pud_rangos`. Cobertura y RMSE de las correctas por SNR y distancia al espejo, y diferencia de la unión frente a cada referencia sobre los mismos emisores.*

![Origen y errores gruesos](../figuras/p2_union_detectores/fig_pud_origen_gruesos.png)

*`fig_pud_origen_gruesos`. RMSE de las asociaciones correctas por origen del reflejo emparejado (red sola frente a unión + D), y destino de los errores gruesos de A45 en cada sistema.*
