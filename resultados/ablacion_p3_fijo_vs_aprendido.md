# Ablación de P3: fusión fija frente a aprendida (2026-11-20)

**Pregunta:** ¿cuánto aporta el aprendizaje de P3.0 frente a la fusión epipolar fija con π = 1?

**Protocolo:**
- **Sin entrenar.** Se usan los checkpoints de `resultados/resultados_p3.md` sin cambios.
- **Datos:** validación (semilla 2, 2000 imágenes) en las dos semillas.
- **Igual para todas las variantes:** el volumen V de A45, los candidatos de reflejo de la unión P2 + clásico, la geometría y `postproc.detectar`.
- **IC del 95 %:** bootstrap pareado por imagen, 2000 réplicas con los mismos pesos para todas las variantes.
- **Archivos:**
  - script: `figuras/p3_ablacion.py`;
  - tablas: `figuras/p3/p3_ablacion.csv`, `p3_ablacion_diferencias.csv` y `p3_ablacion_pi.csv`;
  - detecciones: `localizacion/datos/p3/eval/ablacion/`.

**Qué distingue a P3.0 de P3-fijo.** Son dos cosas aprendidas:
1. la compuerta π = g·sigmoid(MLP);
2. los pesos de evidencia por origen, a_o(q) = softplus(α_o)·(q/q_ref)^γ_o.

En P3-fijo, a_o = 1. Para separarlas se agrega una variante de diagnóstico: **P3-fijo + a_o entrenada**, con π = 1 fijo y los α y γ del checkpoint.

## Métricas en validación (s0 / s1)

| variante | RMSE z de los TP (nm) | Jaccard | recall | precisión | gruesos \|dz\| > 300 nm |
|---|---|---|---|---|---|
| A45 | 74.77 / 74.97 | 0.7676 / 0.7625 | 0.7975 / 0.7970 | 0.9535 / 0.9463 | 243 / 262 |
| P3-fijo (π = 1) | 56.50 / 57.47 | 0.7730 / 0.7690 | 0.8011 / 0.8013 | 0.9567 / 0.9502 | 202 / 209 |
| P3-fijo + a_o entrenada | 56.46 / 57.25 | 0.7733 / 0.7690 | 0.8015 / 0.8012 | 0.9565 / 0.9502 | 203 / 209 |
| P3.0 (entrenado) | 56.46 / 57.25 | 0.7733 / 0.7690 | 0.8015 / 0.8012 | 0.9565 / 0.9502 | 203 / 209 |

Los errores gruesos se cuentan sobre los emisores evaluables asociados por la asociación de dos pasos.

**Diferencias pareadas, IC 95 % (s0 / s1)**

| | ΔRMSE z de los TP (nm) | ΔJaccard | Δgruesos |
|---|---|---|---|
| P3-fijo − A45 | −18.28 [−19.54, −17.15] / −17.50 [−18.71, −16.36] | +0.0054 / +0.0065, IC > 0 | −41 / −53 |
| P3.0 − P3-fijo | −0.03 [−0.35, +0.27] / −0.22 [−0.47, −0.02] | +0.0003 [−0.0003, 0.0008] / −0.0001 [−0.0006, 0.0005] | +1 [−2, 5] / 0 [−3, 3] |
| P3.0 − (P3-fijo + a_o entrenada) | 0.00 / 0.00 | 0 / 0 | 0 / 0 |

## Predicciones: P3.0 frente a la versión fija

**P3.0 frente a P3-fijo + a_o entrenada** (aísla la compuerta):
- las detecciones son las mismas: 10 755 de 10 755 y 10 823 de 10 823 emparejadas, ninguna sobra en ningún lado;
- máx. |Δz| = 0.004 nm (redondeo de float32) y máx. |Δxy| = 0.0008 nm;
- las métricas son idénticas.

**P3.0 frente a P3-fijo** (no son idénticas bit a bit):

| | s0 | s1 |
|---|---|---|
| detecciones | 10 755 / 10 748 | 10 823 / 10 824 |
| emparejadas (≤ 50 nm) | 10 746 | 10 819 |
| sin pareja (P3.0 / fijo) | 9 / 2 | 4 / 5 |
| \|Δz\| media / mediana | 1.32 / 0.45 nm | 1.21 / 0.43 nm |
| \|Δz\| p95 / p99 | 4.5 / 11.1 nm | 4.3 / 10.2 nm |
| fracción con \|Δz\| > 5 nm / > 10 nm | 4.1 % / 1.2 % | 4.0 % / 1.0 % |
| \|Δxy\| media | 0.07 nm | 0.06 nm |

Como escala: P3-fijo frente a A45 tiene |Δz| media de 27 nm y p95 de 106 nm. La diferencia entre P3.0 y la versión fija es unas 20 veces menor que el efecto de la fusión.

**Compuerta aprendida** (π en las columnas con masa, validación):
- **g:** terminó en 1.0 en las dos semillas.
- **Columnas con evidencia en la ventana** (M > ε0; unas 420 000 por semilla):
  - π mínimo 0.995; mediana 0.999998;
  - el 99.95 % de las columnas tiene π > 0.999.
- **Columnas sin evidencia:** π baja hasta 0.67, pero ahí w = 1 sea cual sea π, porque Ẽ = ε0/ε0 = 1. No tiene efecto.

En la práctica, la compuerta es π ≡ 1.

**Pesos de evidencia aprendidos** (s0 / s1):

| | P2 (calidad = conf) | clásico (calidad = snr) |
|---|---|---|
| softplus(α) | 1.77 / 1.81 | 0.84 / 0.94 |
| γ | +0.44 / +0.64 | −0.41 / −0.41 |

Dan más peso relativo a los candidatos de P2. Son los únicos responsables de que P3.0 difiera de P3-fijo.

## Conclusión

- **La compuerta no aprendió nada útil.** Convergió a π ≡ 1, la fusión fija: con π = 1 fijo y los mismos a_o, P3.0 da predicciones idénticas salvo el redondeo.
- **Los pesos a_o entrenados mueven z poco:** ~1 nm de media en las mismas detecciones.
- **Su efecto en las métricas es nulo o mínimo:**
  - ΔRMSE z: −0.03 nm (IC con 0) en s0 y −0.22 nm (IC de −0.47 a −0.02) en s1;
  - Jaccard, recall, precisión y errores gruesos sin diferencia;
  - todo está muy por debajo de la mejora de ~18 nm frente a A45.
- **Ese pequeño margen está sesgado a favor de P3.0,** porque la validación también se usó para elegir su época y λ.

**P3-fijo y P3.0 son equivalentes en la práctica.** La mejora procede de la operación geométrica informada por la física: la redistribución axial local conservativa según la evidencia epipolar de los reflejos. No hay evidencia de una ganancia adicional por aprender la compuerta, ni una ganancia relevante por aprender los pesos de evidencia.
