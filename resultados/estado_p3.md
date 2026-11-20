# Estado de P3.0 (2026-11-20, actualizado al terminar la evaluación)

No hay procesos activos. **Evaluación completa; informe: `resultados/resultados_p3.md`.** Diseño: `resultados/diseno_p3_physics_informed.md`.

## 1. Implementado y probado

**Módulo** `localizacion/models/p3.py`:
- `P3Epipolar` envuelve a A45 congelada;
- la evidencia analítica sale de los candidatos de la unión P2 + clásico, sin GT;
- redistribuye la masa en z en una ventana de ±3 planos alrededor del máximo de cada columna, con conservación exacta de masa;
- `lectura_z` es la lectura diferenciable de z, la misma regla que `postproc.detectar`.

**Parámetros fijos:**
- σ_s = 60 / 70.7 nm (P2 / clásico);
- σ_t = 51 / 67 nm. Incluyen los ±2 vóxeles de la ventana del centro de masa: con 14 nm solo se reponderaba la columna central;
- ε0 = 0.05; K = 3.

**Cambio respecto del diseño:** la normalización de la evidencia y la conservación de masa se hacen por columna, alrededor de k_A. Con ventanas deslizantes, una evidencia fuera del soporte desplazaba la masa.

**Pruebas:**
- `localizacion/tests/test_p3.py`, 7 de 7 (registrado en `correr_tests.py`): identidad exacta con g = 0 y sin evidencia; conservación de masa y ceros; geometría frente a `GeometriaEspejo` (β = 45° y 40°, φ y p0); lado del espejo; gradcheck y gradientes finitos, incluido g = 0; lectura de z = `postproc`; evidencia fuera de la ventana y reflejos ambiguos; aprendizaje corto.
- Suite completa: 93 de 93.
- Con P3 apagado (π = 0), las detecciones de A45 coinciden bit a bit con `predicciones.csv` en el test 4, imágenes 0–999, en las dos semillas.
- La lectura en parches de entrenamiento es igual a la del volumen completo: máx. |Δz| = 0.

**Fusión fija sin aprendizaje** (puerta F5), test 4, imágenes 0–999 (`figuras/p3/p3_fusion_fija.csv`). RMSE z de los TP, s0 / s1:

| sistema | RMSE z de los TP | Jaccard |
|---|---|---|
| A45 | 74.1 / 74.1 nm | |
| A45 + unión + D | 60.8 / 60.6 nm | |
| P3 fija, π = 1, evidencia real | **55.95 / 55.88 nm** | 0.7773 / 0.7751, frente a 0.7730 / 0.7689 de A45 |
| P3 fija, evidencia ideal (solo reflejos visibles) | 61.9 / 61.1 nm | |

## 2. Rutas

| qué | ruta |
|---|---|
| módulo | `localizacion/models/p3.py` |
| precálculo | `localizacion/p3_precalcular.py` |
| datos y lotes | `localizacion/p3_datos.py` |
| entrenamiento | `localizacion/train_p3.py` |
| fusión fija | `figuras/p3_fusion_fija.py` |
| evaluación (partes `referencias`, `p3`, `analisis`, `val`) | `figuras/p3_evaluacion.py` |
| corrida s0, **seleccionada** | `localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903/` (`p3.pt`, `ultimo_p3.pt`, `log.csv`, `config_p3.json`) |
| corrida s0, descartada | `localizacion/corridas/p3_a45_s0_lam1_i0_20261120-021259/` |
| corrida s1 | `localizacion/corridas/p3_a45_s1_lam0.1_i0_20261120-023623/` |
| tests nuevos | `localizacion/datos/test_celula45fijo_b45_cerca_semilla5/` y `..._semilla6/` (`generar_espejo.py`, `celula_b45fijo.yaml`, cerca, 2000 imágenes) |
| resultados | `figuras/p3/p3_fusion_fija.csv`, `figuras/p3/p3_validacion.csv` |

## 3. Entrenamiento

- **Datos:** A45 congelada; entrenamiento con la semilla 1, índices 2 000 000–2 009 999 (no vistos por A45 ni P2); validación con la semilla 2, índices 1000–2999.
- **Pérdida:** Huber(z′ − z_GT, δ = 50 nm) sobre los TP, más λ·((z′ − z_A45)/100 nm)².
- **Optimización:** Adam, lr 0.01, 30 épocas, lotes de 1024 detecciones; selección por la menor L de validación.
- **s0, λ = 0.1:** terminado. RMSE z de los TP en validación (lectura): 57.5 nm, frente a 74.8 de A45. g = 1.
- **s1, λ = 0.1:** terminado. La mejor época es la 4, con 57.7 nm frente a 75.0 de A45. **Falta su validación con el postproc completo.**

## 4. Validación y λ elegido

Semilla 0, postproc completo, 2000 imágenes de validación (`figuras/p3/p3_validacion.csv`):

| | RMSE z de los TP | Jaccard |
|---|---|---|
| A45 | 74.77 nm | 0.7676 |
| P3, λ = 0.1 | **56.46 nm** | **0.7733** |
| P3, λ = 1.0 | 59.70 nm | 0.7694 |

**λ elegido: 0.1**, solo con la validación.

## 5. Precálculos completos

Todo en `localizacion/datos/p3/`, que git ignora: `train`, `val`, `test4`, `test4sin`, `test5` y `test6`, cada uno con `_base`, `_gt`, `_manchas`, `_s0`, `_s1` y `_s*_reflejos_p2`. El test 4 coincide con las referencias: detecciones de `evaluate.py` y candidatos de la unión.

## 6. Pendiente

Todo lo siguiente quedó hecho (2026-11-20): s1 en validación, 57.25 nm frente a 74.97 nm de A45; referencias; P3 en los 4 tests; análisis en `figuras/p3/p3_evaluacion.csv`.

1. Validación de s1 con el postproc completo.
2. `referencias`: `evaluate.py` de A45 s0 / s1 en los tests 5 y 6 (salida en `localizacion/datos/p3/eval/A45_s*_test*`), manchas r = 1, 2 y A45 + unión + D en los tests 5 y 6, calibrada en sus imágenes 0–999.
3. Detecciones de P3 en `test4`, `test5`, `test6` y `test4sin`, para las dos semillas.
4. `analisis`: bootstrap pareado en las imágenes 1000–1999 frente a A45 y A45 + unión + D; control sin reflejo.
5. Informe de resultados.

## 7. Comandos para continuar

```bash
cd "/home/decar/Proyecto de Grado"; PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
S0=localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903
S1=localizacion/corridas/p3_a45_s1_lam0.1_i0_20261120-023623
LD_PRELOAD=$LD $PY figuras/p3_evaluacion.py val $S1            # ~5 min; se agrega a p3_validacion.csv
LD_PRELOAD=$LD $PY figuras/p3_evaluacion.py referencias        # ~10 min
LD_PRELOAD=$LD $PY figuras/p3_evaluacion.py p3 $S0 $S1         # ~30 min (4 tests x 2 semillas)
$PY figuras/p3_evaluacion.py analisis $S0 $S1                  # -> figuras/p3/p3_evaluacion.csv
```

## 8. Restricciones

- No modificar A45, P2, sus checkpoints, sus evaluaciones ni ningún resultado anterior. Las evaluaciones nuevas van a `localizacion/datos/p3/eval/`.
- No seleccionar hiperparámetros ni checkpoints con ningún test: solo con el entrenamiento y la validación (semillas 1 y 2).
- Las imágenes 0–999 de cada test son solo para calibrar A45 + unión + D. Las métricas son de las 1000–1999.
- No hacer commits.
