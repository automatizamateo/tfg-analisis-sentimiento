# Registro de decisiones

| Fecha | Decisión | Motivo |
|---|---|---|
| 27/11 | 1 contra 1: encoder compuesto vs LLM local | Comparar enfoque barato y mantenible frente a uno más capaz |
| 27/11 | Solo `TEXTO`, `ESTRELLAS`, `IDIOMA_ORIGEN` (+ `place_id`, fecha) | `TEXTO_ES`/`TEXTO_EN` no siempre corresponden al texto actual |
| 27/11 | Datos sintéticos de 2★ y 3★ solo en train | Cegin et al. (2024), Pecher et al. (2026); se mide con y sin |
| 27/11 | Kaggle como cómputo principal | Cuota visible (~30 h/semana, 2×T4) y sesiones en lote sin límite de inactividad |
| 30/11 | Deduplicar por texto; estrella más frecuente, empate a la más baja | 60 grupos con estrellas contradictorias (ruido de etiquetado) |
| 30/11 | Pseudonimización NER + diccionario con filtros de precisión | La NER sola corrompía palabras de sentimiento ("Amables") |
| 30/11 | Split 70/10/20 por farmacia; retirar de train 69 casi-duplicados de val/test | Evitar fuga y medir generalización a negocios nuevos |
| 30/11 | Taxonomía en dos capas, inducida con extracción abierta (300 reseñas de train) | La v0.1 de 7 aspectos se quedaba corta |
| 30/11 | ABSA en espera; primero todo el proceso de estrellas | Falta taxonomía v1 y al menos dos anotadores humanos |
| 30/11 | Métricas de estrellas: QWK principal; IC por bootstrap **por farmacia** | Las reseñas de una farmacia no son independientes; el IC iid sería demasiado optimista (en pruebas sintéticas, 0,033 frente a 0,054) |
| 30/11 | L0 con probabilidades de los dígitos 1-5 en una sola pasada, sin generación | Determinista, más rápido y sin fallos de formato |
| 30/11 | LLM candidatos: Qwen3-8B (base segura) y Qwen3.5-9B (opcional, ID y soporte en T4 sin verificar) | Qwen3.5 y Gemma 4 son posteriores a Qwen3; se elige por validación, no por intuición. Gemma 4 E4B queda como tercer candidato posible |
| 30/11 | E0 evalúa los encoders sobre todo val y por grupo de idioma (es / otros) | Muestra dónde falla cada uno y justifica el encoder compuesto |
| 21/12 | E0 en prueba rápida (100 reseñas) no basta para justificar el encoder compuesto | Solo 21 reseñas en otros idiomas, IC solapados. Indicio: robertuito 0,89 en es y 0,46 en otros. Detalle en `reports/e0_smoke_100.md` |
| 21/12 | El encoder compuesto se justifica en E1 (compuesto ajustado frente a XLM-R único ajustado, bootstrap pareado); E0 en val completa da el primer indicio | E0 compara modelos sin ajustar y con salidas distintas (3 frente a 5 clases) |
| 21/12 | L0 a prueba de fallos: lotes de más largas a más cortas, solo logits de la última posición, lote a la mitad si falta memoria, ningún LLM detiene el notebook, salidas guardadas tras cada modelo | No perder la ejecución completa por un LLM que falle |
