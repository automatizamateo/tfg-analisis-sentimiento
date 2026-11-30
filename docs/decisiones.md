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
