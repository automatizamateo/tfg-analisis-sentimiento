# Estado del proyecto

*Actualizado: 22/12/2026 (tarde). Documento vivo: se actualiza al cerrar cada fase. Las decisiones con su motivo están en
`decisiones.md`; los informes de cada fase, en `reports/`.*

## Dónde estamos

**Vía A (estrellas):** líneas base hechas (E0, L0), primer paso del encoder hecho (E1). L1 preparado, sin ejecutar.
**Vía B (ABSA):** en espera de la taxonomía v1 y de un segundo anotador.

## Competidores (tras E1)

| | Competidor encoder | Competidor LLM |
|---|---|---|
| Plan inicial | Compuesto: RoBERTuito (es) + XLM-R (resto) | Qwen3-8B en 4 bits |
| **Actual** | **xlmt (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) ajustado, un único modelo** | **Qwen3.5-9B en 4 bits** |
| Por qué cambió | E1: el compuesto no mejora al único y cuesta el doble | L0: Qwen3.5-9B supera a Qwen3-8B con claridad |

## Fases

| Fase | Qué es | Estado | Informe |
|---|---|---|---|
| 0 | Limpieza, pseudonimización, split 70/10/20 por farmacia | ✅ 30/11 | `docs/fase0_preparacion.md` |
| E0 | Encoders sin ajustar | ✅ 21/12 | `reports/e0_l0_val.md` |
| L0 | LLM zero-shot | ✅ 21/12 | `reports/e0_l0_val.md` |
| E1 | Encoders ajustados (fine-tuning con entropía cruzada) | ✅ 22/12 | `reports/e1_val.md` |
| L1 | Prompt trabajado (3 prompts × 2 decodificaciones) | ⏳ preparado (notebook 03), sin ejecutar | — |
| E2 | Pérdida ponderada / focal para las clases raras (solo xlmt, 4 semillas) | ⏳ preparado (notebook 02, `CONFIG = "e2_encoder_estrellas"`), sin ejecutar | — |
| E3 | kNN sobre embeddings combinado con la predicción | ⬜ (embeddings de la semilla 42 guardados) | — |
| L2 | RAG: ejemplos parecidos de train en el prompt | ⬜ | — |
| L3-L4 | QLoRA (+ RAG) | ⬜ | — |
| E4 / L5 | Mejor configuración + datos sintéticos de 2★ y 3★ | ⬜ | — |
| 5 | Evaluación final en test, una sola vez, con coste | ⬜ | — |

## Mejores resultados hasta ahora (validación, 941 reseñas)

| Sistema | QWK | MAE macro | 2★ acertadas | ms/reseña |
|---|---|---|---|---|
| xlmt ajustado (E1, media de 3 semillas) | **0,934 ± 0,015** | 0,759 | 0 % | 1,7 |
| Qwen3.5-9B zero-shot (L0) | 0,918 | **0,698** | **31 %** | 183 |

Empate técnico en QWK; el encoder es ~105 veces más rápido pero no predice nunca 2★. Las clases intermedias (2★, 3★,
4★) son el problema principal de los dos.

## Siguientes pasos

1. Ejecutar L1 (notebook 03) en Kaggle.
2. Ejecutar E2 (notebook 02 con `CONFIG = "e2_encoder_estrellas"`): xlmt × {ce, ce_pesos, focal} × 4 semillas.
3. E3 (kNN) en local con los embeddings de E2 (o de `models/e1/` para una primera prueba).

Qué busca cada paso según las fortalezas y debilidades de cada competidor: `docs/notas_memoria/fortalezas_encoder_llm.md`.

## Incidencias

- 21/12: la primera ejecución completa del 01 falló porque RoBERTuito solo admite 128 tokens y la configuración pedía
  256. Corregido (cada modelo trunca a su máximo; la prueba rápida incluye las reseñas más largas) y repetido.
