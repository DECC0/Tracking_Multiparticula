# P3 fijo (π = 1) en los tests independientes 5 y 6 (2026-11-20)

**Protocolo:**
- **Inferencia:** `localizacion/infer_p3.py --modo fijo`, sin checkpoint de P3, con las dos semillas de A45 / P2.
- **Datos:** los tests 5 y 6 completos, usando la geometría (`muestras.csv`) y la cámara (`config_simulador.json`) de cada carpeta.
- **Métricas:** imágenes 1000–1999, con los mismos criterios que `resultados/resultados_p3.md` (cilindro de 150 / 300 nm).
- **IC del 95 %:** bootstrap pareado por imagen, 2000 réplicas, con la misma semilla y los mismos pesos que la evaluación de P3.0.
- **Referencias:** las detecciones ya guardadas de A45, A45 + unión + D y P3.0.
- **Sin cambios** de umbrales, parámetros ni calibración, y sin ninguna elección hecha con los tests.

**Archivos:**
- comandos: `localizacion/datos/p3/eval/fijo/correr.sh`;
- detecciones: `localizacion/datos/p3/eval/fijo/p3fijo_test{5,6}_s{0,1}_gpu.csv` y `p3fijo_test{5,6}_s0_cpu_1000_1999.csv`;
- análisis: `figuras/p3_fijo_evaluacion.py`;
- tablas: `figuras/p3/p3_fijo_evaluacion.csv` y `p3_fijo_predicciones.csv`.

## Métricas (tests 5 s0 / 5 s1 / 6 s0 / 6 s1)

| sistema | RMSE z de los TP (nm) | Jaccard | recall | precisión | gruesos > 300 nm (mismos emisores) |
|---|---|---|---|---|---|
| A45 | 73.27 / 73.51 / 74.08 / 74.20 | 0.7785 / 0.7793 / 0.7543 / 0.7511 | 0.8073 / 0.8104 / 0.7854 / 0.7850 | 0.9562 / 0.9530 / 0.9501 / 0.9456 | 107 / 96 / 111 / 124 |
| A45 + unión + D | 60.30 / 61.78 / 62.96 / 62.87 | 0.7785 / 0.7793 / 0.7560 / 0.7516 | 0.8073 / 0.8104 / 0.7864 / 0.7853 | 0.9562 / 0.9530 / 0.9514 / 0.9460 | 107 / 96 / 105 / 122 |
| P3.0 entrenado | 54.12 / 55.59 / 57.99 / 58.10 | 0.7842 / 0.7840 / 0.7602 / 0.7564 | 0.8115 / 0.8135 / 0.7899 / 0.7885 | 0.9589 / 0.9558 / 0.9529 / 0.9489 | 92 / 85 / 99 / 106 |
| **P3 fijo** | **54.29 / 55.33 / 58.05 / 58.12** | **0.7839 / 0.7834 / 0.7602 / 0.7558** | 0.8114 / 0.8131 / 0.7899 / 0.7881 | 0.9587 / 0.9554 / 0.9529 / 0.9487 | 92 / 85 / 98 / 108 |

Los errores gruesos se cuentan sobre los mismos emisores en todos los sistemas: los 5175–5325 asociados por los cuatro. El RMSE lateral de los TP no cambia: |Δ| < 0.2 nm y todos los IC incluyen el 0.

**Diferencias pareadas de P3 fijo, IC 95 % (5 s0 / 5 s1 / 6 s0 / 6 s1)**

| frente a | ΔRMSE z de los TP (nm) | ΔJaccard | Δgruesos (mismos emisores) |
|---|---|---|---|
| A45 | −18.98 [−20.74, −17.31] / −18.18 [−19.76, −16.61] / −16.03 [−17.74, −14.37] / −16.08 [−17.73, −14.38] | +0.0054 / +0.0040 / +0.0059 / +0.0048 (todos los IC > 0) | −15 / −11 / −13 / −16 |
| A45 + unión + D | **−6.01 [−7.62, −4.50] / −6.45 [−7.83, −5.12] / −4.91 [−6.41, −3.41] / −4.75 [−6.21, −3.36]** | +0.0054 [0.0030, 0.0080] / +0.0040 [0.0019, 0.0064] / +0.0042 [0.0016, 0.0069] / +0.0042 [0.0019, 0.0068] | −15 [−24, −7] / −11 [−19, −4] / −7 [−16, 1] / −14 [−23, −5] |
| P3.0 entrenado | +0.17 [−0.23, 0.56] / −0.26 [−0.71, 0.07] / +0.05 [−0.29, 0.46] / +0.02 [−0.18, 0.23] | −0.0003 [−0.0008, 0.0003] / −0.0007 [−0.0013, −0.0001] / 0.0000 [−0.0008, 0.0008] / −0.0006 [−0.0013, 0.0001] | 0 / 0 / −1 [−3, 0] / +2 [0, 5] |

**Frente a P3.0, predicción por predicción:**
- detecciones en común: 5470 de 5473, 5504 de 5507, 5346 de 5349 y 5362 de 5365;
- |Δz| media de 1.2–1.4 nm, p99 de 10–11 nm;
- 3.4–4.7 % de las detecciones con |Δz| > 5 nm.

Es lo mismo que se vio en la ablación en validación. La única diferencia frente a P3.0 que aparece con un IC que no incluye el 0 es el Jaccard de 5 s1, −0.0007 (la precisión, −0.0004, apenas lo excluye), equivalente a 3 TP menos sobre 5254. Es irrelevante frente a la ganancia de +0.004 frente a A45 + unión + D.

## CPU frente a GPU (P3 fijo, s0, imágenes 1000–1999 de los dos tests)

| | test 5 | test 6 |
|---|---|---|
| detecciones CPU / GPU | 5472 / 5472 | 5348 / 5349 |
| \|Δz\| media / p99 / máx. | 0.045 / 0.11 / 48 nm | 0.097 / 0.13 / 154 nm |
| fracción con \|Δz\| > 5 nm | 0.07 % | 0.13 % |
| ΔRMSE z de los TP (CPU − GPU) | −0.03 [−0.13, 0.03] nm | −0.11 [−0.28, 0.00] nm |
| ΔJaccard / ΔTP / ΔFP | 0 / 0 / 0 | +0.0001 / 0 / −1 |
| RMSE z de los TP en CPU | 54.25 nm | 57.94 nm |

Los máximos de |Δz| son detecciones aisladas en las que cambia el máximo local del volumen, porque las redes corren en fp16 en GPU y en fp32 en CPU. Las diferencias en CPU son 50 veces menores que las que hay frente a A45 + unión + D, y no cambian ninguna conclusión. La CPU tarda unos 25 minutos por cada 1000 imágenes; la GPU, unos 2–2.5 minutos por cada 2000.

## Conclusión

**P3 fijo conserva el rendimiento de P3.0 entrenado** en los dos tests independientes y con las dos semillas:
- frente a A45 + unión + D mejora el RMSE z de los TP entre 4.8 y 6.5 nm, con todos los IC por debajo de −3.3 nm;
- el Jaccard sube entre 0.004 y 0.005, con todos los IC > 0;
- tiene menos errores gruesos;
- frente a P3.0, todas las diferencias son ≤ 0.26 nm o ≤ 0.0007 de Jaccard.

**Se puede congelar P3 fijo (π = 1) como modelo final.** Las limitaciones están en `resultados/modelo_final_p3.md`: solo datos sintéticos, geometría conocida y β = 45°.
