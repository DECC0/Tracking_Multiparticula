# P3.0: resultados de entrenamiento, validación y test (2026-11-20)

P3.0 envuelve a A45, que queda congelada. Con la evidencia epipolar de los candidatos de la unión P2 + clásico, sin GT, redistribuye la masa axial de su volumen en ±3 planos. Diseño: `resultados/diseno_p3_physics_informed.md`; estado y comandos: `resultados/estado_p3.md`.

## Checkpoints

| semilla | corrida (`p3.pt` = mejor época) | mejor época | g |
|---|---|---|---|
| 0 | `localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903/p3.pt` | 3 | 1.0 |
| 1 | `localizacion/corridas/p3_a45_s1_lam0.1_i0_20261120-023623/p3.pt` | 4 | 1.0 |

- **Entrenamiento:**
  - λ = 0.1, Adam con lr 0.01, 30 épocas;
  - datos: semilla 1, índices 2 000 000–2 009 999;
  - el checkpoint se elige por la menor L de validación (semilla 2, imágenes 1000–2999).
- **Selección de λ:** se hizo solo con la validación de s0. λ = 0.1 dio 56.46 nm y λ = 1.0, 59.70 nm (`figuras/p3/p3_validacion.csv`).
- **Ningún test** intervino en ninguna elección.

## Validación (postproc completo, 2000 imágenes, `figuras/p3/p3_validacion.csv`)

| semilla | sistema | RMSE z de los TP | Jaccard | recall | precisión |
|---|---|---|---|---|---|
| 0 | A45 | 74.77 nm | 0.7676 | 0.7975 | 0.9535 |
| 0 | P3.0 | **56.46 nm** | **0.7733** | 0.8015 | 0.9565 |
| 1 | A45 | 74.97 nm | 0.7625 | 0.7970 | 0.9463 |
| 1 | P3.0 | **57.25 nm** | **0.7690** | 0.8012 | 0.9502 |

## Test, imágenes 1000–1999

Bootstrap pareado por imagen: 2000 réplicas con los mismos pesos para todos los sistemas, IC del 95 %.

- **Tablas:** `figuras/p3/p3_evaluacion.csv`.
- **Datos crudos:** `localizacion/datos/p3/eval/`.
- **Tests 5 y 6:** son escenas nuevas e independientes. La unión + D de esos tests se calibró en sus propias imágenes 0–999, con el mismo protocolo que en el test 4.

**RMSE z de los TP (nm)**

| test | semilla | A45 | A45 + unión + D | P3.0 | P3.0 − (A45 + unión + D) | P3.0 − A45 |
|---|---|---|---|---|---|---|
| 4 | 0 | 73.5 | 60.3 | **55.9** | **−4.4 [−5.8, −3.1]** | −17.7 [−19.4, −15.9] |
| 4 | 1 | 74.6 | 61.7 | **57.1** | **−4.6 [−6.0, −3.1]** | −17.5 [−19.2, −15.6] |
| 5 | 0 | 73.3 | 60.3 | **54.1** | **−6.2 [−7.8, −4.6]** | −19.2 [−20.9, −17.4] |
| 5 | 1 | 73.5 | 61.8 | **55.6** | **−6.2 [−7.6, −4.8]** | −17.9 [−19.5, −16.3] |
| 6 | 0 | 74.1 | 63.0 | **58.0** | **−5.0 [−6.5, −3.5]** | −16.1 [−17.9, −14.4] |
| 6 | 1 | 74.2 | 62.9 | **58.1** | **−4.8 [−6.2, −3.4]** | −16.1 [−17.8, −14.4] |

**Detección** (P3.0 − A45 + unión + D):
- Jaccard: +0.004 a +0.006 en los seis casos, y el IC excluye el 0.
- TP: +18 a +27.
- FP: −7 a −15. En el test 6 con s0, el IC del FP incluye el 0: [−17, 3].
- RMSE lateral: sin cambio, |Δ| < 0.2 nm con el IC que incluye el 0.

**Mismos emisores** (asociación de dos pasos; incluye los errores gruesos de z):
- Errores |dz| > 300 nm: −6 a −17 respecto de A45 + unión + D.
- RMSE z: −0.8 a −3.4 nm. En el test 6 con s0 el IC incluye el 0: −0.8 [−2.4, 1.6].

**Control sin luz de reflejo** (test 4 sin reflejo, frente a A45):
- RMSE z: Δ = +0.18 [+0.05, +0.34] nm con s0 y +0.08 [−0.13, +0.28] nm con s1;
- Jaccard: 0.0000 / −0.0003;
- TP y FP: 0 / ±1.

Sin reflejos visibles, P3.0 queda prácticamente igual a A45, como se esperaba.

## Decisión

- **Objetivo cumplido:** se pedía ≥ 2 nm menos de RMSE z de los TP que A45 + unión + D. P3.0 lo cumple en los tres tests y en las dos semillas, con Δ entre −4.4 y −6.2 nm. El extremo superior de cada IC (−3.1 nm o menos) también queda por debajo de −2 nm.
- **Además:** mejora un poco la detección (Jaccard +0.005) y no degrada la precisión lateral ni el caso sin reflejo.
- **Conclusión:** en datos sintéticos, P3.0 puede ser el modelo final de esta línea.

**Limitaciones y puntos abiertos:**
- **Datos solo sintéticos.** Es la misma geometría fija β = 45° del simulador; no hay validación experimental.
- **Uso previo del test 4.** Sus imágenes 0–999 se usaron como puerta de la fusión fija durante el desarrollo, por ejemplo al detectar que el σ_t de 14 nm era demasiado estrecho. Los tests 5 y 6 son la prueba limpia, y dan el mismo resultado.
- **Aporte del MLP sin aislar.** g terminó en 1 en las dos semillas. La fusión fija con π = 1, sin aprendizaje, ya daba 55.9 nm en las imágenes 0–999 del test 4. Esta evaluación no separa cuánto aporta el MLP frente a la fusión fija. Si importa, se puede comparar P3.0 con π = 1 fijo en la validación (solo inferencia).
- **Dependencias de la evidencia.** Depende de los candidatos de la unión P2 + clásico, con r_dup fijado del test 4, y de conocer la geometría del espejo (β, φ, p0).
