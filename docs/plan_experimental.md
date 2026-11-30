# Plan experimental: encoder vs LLM local para estrellas y ABSA

*Cerrado el 27/11/2026. Los cambios del 30/11 están en `cambios_plan_30nov.md` y mandan sobre este documento.*

## Objetivo

Comparar uno contra uno dos sistemas sobre ~10.000 reseñas de farmacias de Canarias, cada uno en su mejor versión posible, en dos tareas:

1. **Estrellas:** predecir la valoración de 1 a 5 a partir del texto.
2. **ABSA:** detectar qué aspectos menciona cada reseña y con qué sentimiento, más señales de negocio.

La decisión final combina métrica, coste y mantenimiento. Todo se diseña para que sirva a cualquier tipo de negocio.

## Corpus

`fc_resenas_202610261028.json`: 9.967 reseñas de 305 farmacias. Idiomas: es 81 %, en 8 %, de 3 %, it 2 %, fr 1 % y cola larga. Estrellas: 5★ 73,5 %, 1★ 15,0 %, 4★ 7,5 %, 3★ 2,5 %, 2★ 1,6 %. Mediana de 15 palabras.

**Campos usados:** `TEXTO`, `ESTRELLAS`, `IDIOMA_ORIGEN`, más `GOOGLE_PLACE_ID` (agrupar) y `FECHA_PUBLICACION` (metadato). `TEXTO_ES`/`TEXTO_EN` se ignoran porque no siempre corresponden al texto actual.

## Decisiones

| Tema | Decisión |
|---|---|
| Competidor A | **Encoder compuesto:** RoBERTuito (español) + XLM-RoBERTa (resto). Control: un XLM-R único. |
| Competidor B | **LLM local:** Qwen3-8B en 4 bits (se confirma si hay alternativa mejor del mismo tamaño). |
| Verdad (estrellas) | Las estrellas tal cual. 5 clases (principal) y 3 agrupadas (1-2 / 3 / 4-5). |
| Verdad (ABSA) | Opus validado contra anotación humana (Hellwig et al., 2025). |
| Opus | Desde Claude Code por ventanas; script reanudable, mismo modelo y prompt de principio a fin. |
| Datos sintéticos | Sí, de 2★ y 3★, solo en train; se compara con y sin. |
| Privacidad | Nombres de empleados → `[EMPLEADO]` antes de enviar nada a Opus. |
| Split | 70/10/20 por farmacia, estratificado; test congelado. |
| Cómputo | Kaggle (principal), Colab (respaldo). |
| Base vectorial | `bge-m3` o `multilingual-e5` + FAISS, solo con train. |

## Fases

**Fase 0, preparación:** ver `fase0_preparacion.md`.

**Fase 1, verdad de referencia (ABSA, en espera):** taxonomía en dos capas inducida de los datos; dos anotadores humanos sobre 50 reseñas del test; F1 de pares aspecto+sentimiento y kappa de Cohen; si el acuerdo es suficiente, etiquetado completo con Opus.

**Fase 2, datos sintéticos de 2★ y 3★:** solo en train; generados a partir de reseñas reales con variedad de idioma, longitud y tono; filtro de coherencia (estrella pedida = estrella inferida); hasta un 5-10 % del train; marcados `sintetica=True`; generados con un modelo distinto de los competidores; se prueban sobre la mejor configuración con fine-tuning de cada competidor.

**Fase 3, encoder compuesto** (cada paso medido en validación):
- E0: modelos tal cual (pysentimiento, cardiffnlp, nlptown).
- E1: fine-tuning (cabeza de estrellas; cabeza ABSA cuando haya etiquetas).
- E2: pérdida ponderada o focal loss.
- E3: kNN sobre embeddings combinado con la predicción (el "RAG" de un clasificador).
- E4: mejor configuración + sintéticos. 3 semillas por configuración.

**Fase 4, LLM local:**
- L0: zero-shot. L1: prompt trabajado con JSON forzado. L2: RAG con 5-10 ejemplos de train parecidos y equilibrados.
- L3: QLoRA con Unsloth (2-3 mil reseñas). L4: fine-tuning + RAG. L5: mejor configuración + sintéticos.

**Fase 5, evaluación final (test real, una vez):**
- Estrellas: QWK (principal), MAE y MAE macro, macro-F1 a 5 y 3 clases, accuracy y accuracy ±1.
- ABSA: F1 micro de pares aspecto+sentimiento, F1 de detección por aspecto, macro-F1 de polaridad.
- Por idioma (español vs resto); IC 95 % por bootstrap y bootstrap pareado para el 1 contra 1.
- Coste y mantenimiento: € / 1.000 reseñas, latencia, memoria de GPU, tiempo de entrenamiento, esfuerzo de reentrenar.

## Justificación de los datos sintéticos

- **A favor (se adopta):** Cegin, Simko y Brusilovsky (2024), https://arxiv.org/abs/2408.16502 · Pecher et al. (2026), https://arxiv.org/abs/2601.16278
- **Limitaciones (se citan):** Li et al. (EMNLP 2023), https://arxiv.org/abs/2310.07849 · Inoshita (2026, preprint), https://arxiv.org/abs/2608.12340

## Otras referencias

- Hellwig et al. (2025): https://aclanthology.org/2025.xllm-1.15/
- Hellwig et al. (2026), LA-ABSA: https://arxiv.org/abs/2603.01778
- Baccianella, Esuli y Sebastiani: medidas de evaluación para regresión ordinal.
- Barbieri et al. (2022), XLM-T: https://arxiv.org/abs/2104.12250
- Pérez et al. (2021), RoBERTuito.
