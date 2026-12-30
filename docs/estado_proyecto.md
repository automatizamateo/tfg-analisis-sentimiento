# Estado del proyecto

*Actualizado: 29/12/2026. Documento vivo: se actualiza al cerrar cada fase. Las decisiones con su motivo están en
`decisiones.md`; los informes de cada fase, en `reports/`.*

## Dónde estamos

**Vía A (estrellas):** líneas base hechas (E0, L0), E0-E3 y L0-L2 hechos. Encoder cerrado salvo sintéticos (E4); LLM = L1 (rúbrica + valor esperado). L3 (QLoRA) no se adopta. Siguiente: sintéticos (E4/L5).
**Vía B (ABSA):** en espera de la taxonomía v1 y de un segundo anotador.

## Competidores (tras E2 y L1)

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
| L1 | Prompt trabajado (3 prompts × 2 decodificaciones) | ✅ 22/12: pasa p1 (rúbrica) + valor esperado | `reports/l1_val.md` |
| E2 | Pérdida ponderada / focal para las clases raras (solo xlmt, 4 semillas) | ✅ 23/12: sigue `ce` + valor esperado; ce_pesos como alternativa en E3 | `reports/e2_val.md` |
| E3 | kNN sobre embeddings combinado con la predicción | ✅ 23/12 (local): no aporta; encoder final = ce + valor esperado, sin kNN | `reports/e3_val.md` |
| L2 | RAG: ejemplos parecidos de train en el prompt (2 variantes) | ✅ 29/12: no aporta (empate con L1 y 2,6× más caro); el LLM sigue con L1 | `reports/l2_val.md` |
| L3 | QLoRA de Qwen3.5-9B (rúbrica p1) | ✅ no adoptado: QWK igual, MAE macro peor (0,64-0,73 frente a 0,55) | `reports/l3_val.md` |
| L4 | QLoRA + RAG | ❌ no se hace (dependía de que L3 funcionara) | — |
| E4 | Encoder + 600 reseñas de 2★-4★ en train: sobremuestreo / EmbSMOTE / generadas por Llama 3.1 8B | ⏳ preparado: notebook 06 (generar) y después 02 con `e4_encoder_sinteticos` | — |
| L5 | LLM + sintéticos | ❌ no se hace (L1 no se entrena; ver decisiones 29/12) | — |
| 5 | Evaluación final en test, una sola vez, con coste | ⬜ | — |

## Mejores resultados hasta ahora (validación, 941 reseñas)

| Sistema | QWK | MAE macro | 2★ acertadas | ms/reseña |
|---|---|---|---|---|
| xlmt ajustado (E1, media de 3 semillas) | 0,934 ± 0,015 | 0,759 | 0 % | 1,7 |
| **xlmt ce + valor esperado (E2, 4 semillas)** | **0,941 ± 0,006** | 0,670 | 13 % | 1,7 |
| xlmt ce_pesos + valor esperado (E2, 4 semillas) | 0,933 ± 0,005 | 0,590 | 17 % | 1,7 |
| Qwen3.5-9B zero-shot (L0) | 0,918 | 0,698 | 31 % | 183 |
| **Qwen3.5-9B con rúbrica + valor esperado (L1)** | **0,946** | **0,554** | **44 %** | 311 |

Tras L1, empate estadístico en QWK (también aplicando valor esperado al encoder: 0,932-0,948); el LLM es claramente
mejor en clases intermedias (MAE macro) y el encoder ~180 veces más rápido. Desde L1 el valor esperado se usa en los
dos competidores. Lo que queda por resolver en los dos: 4★ que acaban en 5★ y, en el LLM, 1★ rebajadas a 2★.

## Siguientes pasos

1. E4: sintéticas generadas (600, 30/12; resumen en `results/e4/sinteticas_resumen.json`, textos solo en local en `data/sinteticas/`). Falta: revisar las 30 de `revision_manual_completo.csv` y lanzar el 02 (reimportado) con `CONFIG = "e4_encoder_sinteticos"` y la salida del 06 como input.
2. Fase 5: evaluación en test de los finalistas (encoder ce + valor esperado y L1), con coste.

Qué busca cada paso según las fortalezas y debilidades de cada competidor: `docs/notas_memoria/fortalezas_encoder_llm.md`.

## Incidencias

- 21/12: la primera ejecución completa del 01 falló porque RoBERTuito solo admite 128 tokens y la configuración pedía
  256. Corregido (cada modelo trunca a su máximo; la prueba rápida incluye las reseñas más largas) y repetido.
- 22/12: el primer lanzamiento del 03 falló a los 36 s porque el notebook nuevo no tenía el dataset añadido como
  input. Añadido y relanzado sin cambios de código.
