# Modelo final: A45 con fusión epipolar axial fija (P3, π = 1) (2026-11-20)

Detalle en `resultados/resultados_p3_fijo.md` (P3 fijo en los tests 5 y 6), `resultados/resultados_p3.md` (P3.0 en los tests), `resultados/ablacion_p3_fijo_vs_aprendido.md` (fija frente a aprendida) y `resultados/diseno_p3_physics_informed.md` (diseño).

## Arquitectura

1. **A45, congelada.** Es la CNN tipo DeepSTORM3D entrenada con β = 45° fijo: de 1 cuadro a un volumen V (55 planos de 100 nm, ×2 lateral).
2. **Candidatos de reflejo, sin GT:**
   - unión desduplicada de la cabeza de reflejos de P2 (conf ≥ 0.4) y del detector clásico (r = 2, snr ≥ 4.5);
   - se excluyen los candidatos a ≤ 2 px de las detecciones de A45;
   - r_dup = 175 nm (s0) y 200 nm (s1).
3. **Evidencia epipolar analítica** por columna (u, v) y plano k: E_k = Σ_j a_o(q_j)·G(s′_k − s_j; σ_s)·G(t − t_j; σ_t)·[s > s_j].
   - **Coordenadas:** s′ = −s cos2β − z sin2β (a 45°, s′ = −z) y t′ = t, respecto de la línea del espejo.
   - **σ_s** = 60 / 70.7 nm y **σ_t** = 51 / 67 nm (P2 / clásico).
4. **Redistribución conservativa:**
   - actúa en la ventana de ±3 planos alrededor del máximo de cada columna;
   - Ẽ = (E + ε0)/(max_W E + ε0) con ε0 = 0.05;
   - V′ = V·w·ΣV/ΣVw, con w = (1 − π) + πẼ;
   - la masa se conserva exactamente; sin evidencia, V′ = V.
5. **Postproc de A45 sin cambios** (`postproc.detectar`): máximos 3D y centro de masa, que dan (x, y, z, conf).

**Parámetros aprendidos:**
- la compuerta π = g·sigmoid(MLP de 7 rasgos);
- los pesos por origen a_o(q) = softplus(α)(q/q_ref)^γ.

Son 150 en total. La ablación muestra que π converge a 1 y que los a_o cambian las métricas como mucho 0.2 nm. La operación fija con π = 1 (`P3Epipolar.pi_fijo = 1`, sin pesos entrenados) es equivalente y no necesita checkpoint propio.

## Componentes necesarios para inferencia

| componente | ruta |
|---|---|
| A45 | `localizacion/corridas/hypatia_celula45fijo_b45_cerca_s{0,1}_20261118-075106/mejor.pt` |
| P2 (cabeza de reflejos) | `localizacion/corridas/hypatia_celula45fijo_p2_b45_cerca_s{0,1}_20261119-110826/mejor_reales.pt` |
| detector clásico de manchas | `tracking/reflejos.py`, a través de `figuras/fusion_espejo.py` |
| unión y candidatos | `localizacion/p3_precalcular.py` (`union`, `excluir`) |
| módulo P3 | `localizacion/models/p3.py` (`P3Epipolar`) |
| checkpoint P3.0, s0 | `localizacion/corridas/p3_a45_s0_lam0.1_i0_20261120-015903/p3.pt` |
| checkpoint P3.0, s1 | `localizacion/corridas/p3_a45_s1_lam0.1_i0_20261120-023623/p3.pt` |
| geometría del espejo por imagen | β, φ y p0 (línea espejo / plano focal), supuesta conocida |

**Decisión (2026-11-20):**
- **Variante principal:** P3 fijo con π = 1. No usa ningún checkpoint de P3.
- **P3.0 entrenado:** queda como comparación experimental (`--modo entrenado`).
- **Checkpoints:** no se borró ninguno.

## Inferencia de punta a punta: `localizacion/infer_p3.py`

- **Entradas:** imágenes en ADU (.npy, .tif, carpetas de .tif o de `pregenerar.py` / `generar_espejo.py`) y la geometría calibrada del espejo.
- **Salida:** `<salida>.csv` con `entrada, video_id, frame, x_px, y_px, z_nm, conf`, y `<salida>.yaml` con el modo, los checkpoints y su sha256, los parámetros, la geometría, la cámara y los avisos.
- **Sin GT ni tablas precalculadas.**

```bash
PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
# modelo final (P3 fijo, semilla 0), geometria de linea de comandos y camara del simulador
LD_PRELOAD=$LD $PY localizacion/infer_p3.py imagen.tif --beta 45 --phi 162.24 --p0 63.65 51.91 \
    --camara config_simulador.json --salida pred.csv
# A45 sola (reproduce evaluate.py / infer.py de A45)
LD_PRELOAD=$LD $PY localizacion/infer_p3.py imagenes.npy --modo a45 --geometria geo.csv --salida pred_a45.csv
# P3.0 entrenado (comparacion experimental)
LD_PRELOAD=$LD $PY localizacion/infer_p3.py carpeta_pregenerar/ --modo entrenado --semilla 1 --salida pred_p3e.csv
# opciones: --semilla 0|1 (par A45/P2 y r_dup), --dispositivo cpu|cuda|auto, --procesos N (detector clasico), --batch
```

**Geometría** (obligatoria también para A45 sola, porque A45 y P2 usan el canal de distancia al espejo):
- `--beta --phi --p0 X Y`, la misma para todas las imágenes; o
- `--geometria CSV`, con 1 fila o una por imagen;
- si no se da ninguna de las dos, se toma la de la entrada (`muestras.csv` o el `config.json` junto al .tif).

**Validación:**
- Una geometría no finita, β fuera de (−90°, 90°), una geometría incompleta o un número de filas incorrecto producen un `ValueError`.
- β ≠ 45° solo genera un aviso: A45 se entrenó con β fijo.

**Cámara:** se toma de `--camara`, si no del config junto a la entrada, y si no de la de entrenamiento (con aviso).

**Dependencias de checkpoints** (semilla s):
- `localizacion/corridas/hypatia_celula45fijo_b45_cerca_s<s>_20261118-075106/mejor.pt` (A45);
- `localizacion/corridas/hypatia_celula45fijo_p2_b45_cerca_s<s>_20261119-110826/mejor_reales.pt` (P2);
- solo en `--modo entrenado`: el `p3.pt` de la corrida de esa semilla.

**Código reutilizado:**
- `infer.predecir` / `leer_entradas` / `camara_de` y `postproc.detectar` / `detectar_reflejos`;
- `tracking/reflejos.detectar_manchas`;
- `p3_precalcular.excluir` y `p2_union_detectores.unir`;
- `models/p3.P3Epipolar`.

**Verificación** (`figuras/p3_inferencia_verificar.py regresion casos`; resultados en `figuras/p3/p3_inferencia_regresion.csv` y `p3_inferencia_casos.csv`). Las imágenes existentes solo se usaron como regresión.

| prueba | resultado |
|---|---|
| validación s0 / s1 (2000 imágenes), modo fijo frente a las detecciones guardadas de P3-fijo en la ablación | **idéntico bit a bit** (10 748 / 10 824 detecciones) |
| validación s0 / s1, modo a45 frente a las detecciones de A45 del precálculo | idéntico bit a bit |
| test 4 (carpeta, por línea de comandos), modo a45 frente a `predicciones.csv` de `evaluate.py` | idéntico bit a bit (s0 y s1) |
| test 4 (carpeta, por línea de comandos), modo entrenado frente a `p3_test4_s<s>` de la evaluación de P3.0 | idéntico bit a bit (s0 y s1) |
| sin luz de reflejo (24 imágenes del test 4 sin reflejo) | a45 = `evaluate.py` bit a bit; fijo = a45 bit a bit |
| geometría o entrada inválida (β NaN, 90°, −120°; p0 infinito; sin geometría o incompleta; CSV con filas de más; imagen con NaN; arreglo sin imágenes) | `ValueError` con mensaje en los 9 casos |
| imágenes vacías (0 ADU, offset constante, offset + ruido de lectura) | sin error, 0 detecciones (fijo y a45) |
| CPU (fp32) frente a GPU (fp16), 24 imágenes nuevas del test 6 | 102 de 102 emparejadas; \|Δz\| mediana 0.017 nm, p99 0.14 nm, máx. 2.2 nm; \|Δxy\| máx. 0.0006 px (CPU: 37 s) |

**Criterios fijados de antemano:**
- En GPU con el mismo lote se esperaba identidad bit a bit, porque son las mismas operaciones en el mismo orden: los bloques se alinean con los lotes de 3 imágenes de las redes y de 8 de P3. En caso contrario se aceptaba |Δz| ≤ 1e-3 nm.
- Entre CPU y GPU se exigía ≥ 98 % de emparejadas, mediana de |Δz| ≤ 2 nm y p99 ≤ 20 nm. La razón es que las redes corren en fp16 en GPU y en fp32 en CPU.

## Resultados del modelo final: P3 fijo en los tests independientes 5 y 6

Detalle en `resultados/resultados_p3_fijo.md`. Imágenes 1000–1999, s0 / s1, IC 95 % por bootstrap pareado por imagen.

| test | RMSE z de los TP: A45 → A45 + unión + D → **P3 fijo** (P3.0) (nm) | P3 fijo − (A45 + unión + D) | P3 fijo − P3.0 | Jaccard P3 fijo (Δ frente a A45 + unión + D) |
|---|---|---|---|---|
| 5 | 73.3 → 60.3 → **54.3** (54.1) / 73.5 → 61.8 → **55.3** (55.6) | −6.0 [−7.6, −4.5] / −6.5 [−7.8, −5.1] | +0.17 [−0.23, 0.56] / −0.26 [−0.71, 0.07] | 0.7839 (+0.0054) / 0.7834 (+0.0040) |
| 6 | 74.1 → 63.0 → **58.1** (58.0) / 74.2 → 62.9 → **58.1** (58.1) | −4.9 [−6.4, −3.4] / −4.8 [−6.2, −3.4] | +0.05 [−0.29, 0.46] / +0.02 [−0.18, 0.23] | 0.7602 (+0.0042) / 0.7558 (+0.0042) |

- **Recall y precisión de P3 fijo:** 0.811–0.813 y 0.955–0.959 en el test 5; 0.788–0.790 y 0.949–0.953 en el test 6. Todos los ΔJaccard frente a A45 + unión + D tienen IC > 0.
- **Errores gruesos (mismos emisores):** 92 / 85 / 98 / 108, frente a 107 / 96 / 105 / 122 de A45 + unión + D. P3.0 tiene 92 / 85 / 99 / 106.
- **RMSE lateral:** sin cambio.
- **CPU frente a GPU** (s0, tests 5 y 6): ΔRMSE z de −0.03 y −0.11 nm; ΔJaccard 0 y +0.0001. No cambia ninguna conclusión.
- **Validación** (2000 imágenes): P3 fijo da 56.50 / 57.47 nm, frente a 74.77 / 74.97 nm de A45.

**Resultados previos de P3.0 entrenado** (`resultados/resultados_p3.md`):
- test 4: 55.9 / 57.1 nm, frente a 60.3 / 61.7 de A45 + unión + D;
- control sin luz de reflejo: P3.0 ≈ A45, con ΔRMSE z de +0.18 / +0.08 nm. En 24 imágenes de ese control, P3 fijo da exactamente lo mismo que A45.

**Estado: P3 fijo (π = 1) queda congelado como modelo final.**

**Comandos exactos de la evaluación del modelo final** (`localizacion/datos/p3/eval/fijo/correr.sh`):

```bash
cd "/home/decar/Proyecto de Grado"; PY=~/miniforge3/envs/tesis/bin/python; LD=$HOME/miniforge3/envs/tesis/lib/libstdc++.so.6
for t in 5 6; do for s in 0 1; do
  LD_PRELOAD=$LD $PY localizacion/infer_p3.py localizacion/datos/test_celula45fijo_b45_cerca_semilla$t --modo fijo --semilla $s \
      --dispositivo cuda --procesos 12 --salida localizacion/datos/p3/eval/fijo/p3fijo_test${t}_s${s}_gpu.csv
done; done
$PY figuras/p3_fijo_evaluacion.py        # -> figuras/p3/p3_fijo_evaluacion.csv, p3_fijo_predicciones.csv
```

## Limitaciones

- **Solo datos sintéticos**, del simulador con una geometría de espejo fija (β = 45°) y conocida. Falta validarlo en datos reales y medir la sensibilidad a errores de calibración de β, φ y p0.
- **Depende de que el reflejo sea visible y detectado.** Sin reflejo no mejora: queda como A45.
- **Errores de z grandes.** La ventana de ±3 planos (±300 nm) no corrige los que caen fuera de ella respecto del máximo de A45.
- **Hiperparámetros fijados a mano o heredados.** σ_s, σ_t, ε0 y K vienen del diseño y de la calibración de la unión; r_dup se calibró en las imágenes 0–999 del test 4.
- **Uso previo del test 4.** Se usó en etapas previas; la prueba independiente son los tests 5 y 6.
- **El aprendizaje no aporta.** Lo que hace funcionar el modelo es la operación geométrica fija.
- **El test 4 y el control sin reflejo completos solo se evaluaron con P3.0.** P3 fijo se evaluó directamente en validación y en los tests 5 y 6.
