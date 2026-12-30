# Estado del proyecto

*Actualizado: 30/12/2026. Documento vivo: se actualiza al cerrar cada fase. Las decisiones con su motivo están en
`decisiones.md`; los informes de cada fase, en `reports/`.*

## Dónde estamos

**Vía A (estrellas):** fases E0-E4 y L0-L3 hechas; los dos competidores están cerrados. Encoder = xlmt `ce` + EmbSMOTE + valor esperado. LLM = L1 (rúbrica + valor esperado). Cerrada en validación; no se hace test de estrellas (decisión 30/12).
**Vía B (ABSA):** plan propuesto en `docs/plan_absa.md` (fases B0-B5), pendiente de cerrar con el tutor (segundo anotador, uso de Opus para etiquetar).

## Competidores (tras E4 y L3)

| | Competidor encoder | Competidor LLM |
|---|---|---|
| Plan inicial | Compuesto: RoBERTuito (es) + XLM-R (resto) | Qwen3-8B en 4 bits |
| **Actual** | **xlmt (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) ajustado con `ce` + EmbSMOTE en train + valor esperado** | **Qwen3.5-9B en 4 bits, rúbrica p1 + valor esperado (L1)** |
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
| E4 | Encoder + 600 reseñas de 2★-4★ en train: sobremuestreo / EmbSMOTE / generadas por Llama 3.1 8B | ✅ 30/12: se adopta EmbSMOTE (MAE macro 0,673 → 0,586, QWK sin pérdida consistente); el LLM no aporta | `reports/e4_val.md` |
| L5 | LLM + sintéticos | ❌ no se hace (L1 no se entrena; ver decisiones 29/12) | — |
| 5 | Evaluación final en test, una sola vez, con coste | ❌ no se hace en estrellas (decisión 30/12); la Vía A se informa en validación | — |

## Mejores resultados hasta ahora (validación, 941 reseñas)

| Sistema | QWK | MAE macro | 2★ acertadas | ms/reseña |
|---|---|---|---|---|
| xlmt ajustado (E1, media de 3 semillas) | 0,934 ± 0,015 | 0,759 | 0 % | 1,7 |
| **xlmt ce + valor esperado (E2, 4 semillas)** | **0,941 ± 0,006** | 0,670 | 13 % | 1,7 |
| xlmt ce_pesos + valor esperado (E2, 4 semillas) | 0,933 ± 0,005 | 0,590 | 17 % | 1,7 |
| **xlmt ce + EmbSMOTE + valor esperado (E4, 4 semillas)** | 0,936 ± 0,006 | 0,586 | 27 % | 1,6 |
| Qwen3.5-9B zero-shot (L0) | 0,918 | 0,698 | 31 % | 183 |
| **Qwen3.5-9B con rúbrica + valor esperado (L1)** | **0,946** | **0,554** | **44 %** | 311 |

Tras L1, empate estadístico en QWK (también aplicando valor esperado al encoder: 0,932-0,948); el LLM es claramente
mejor en clases intermedias (MAE macro) y el encoder ~180 veces más rápido. Desde L1 el valor esperado se usa en los
dos competidores. Lo que queda por resolver en los dos: 4★ que acaban en 5★ y, en el LLM, 1★ rebajadas a 2★.

## Siguientes pasos

1. Cerrar con el tutor las preguntas abiertas de `docs/plan_absa.md`.
2. B0: extracción abierta sobre 300 reseñas de train y propuesta de taxonomía v1.

Qué busca cada paso según las fortalezas y debilidades de cada competidor: `docs/notas_memoria/fortalezas_encoder_llm.md`.

## Incidencias

- 21/12: la primera ejecución completa del 01 falló porque RoBERTuito solo admite 128 tokens y la configuración pedía
  256. Corregido (cada modelo trunca a su máximo; la prueba rápida incluye las reseñas más largas) y repetido.
- 22/12: el primer lanzamiento del 03 falló a los 36 s porque el notebook nuevo no tenía el dataset añadido como
  input. Añadido y relanzado sin cambios de código.
