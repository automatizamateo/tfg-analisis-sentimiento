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
| 21/12 | E1: RoBERTuito se entrena solo con train en español; cada multilingüe, con todo train, y hace de control de modelo único | Compuesto y control solo difieren en las reseñas en español: el bootstrap pareado aísla lo que aporta RoBERTuito y ahorra un entrenamiento por semilla |
| 21/12 | E1 entrena xlmt (XLM-R) y nlptown (mBERT) como multilingües | El que cubre los otros idiomas se elige con modelos ajustados, no con E0 (salidas distintas, sin ajustar) |
| 21/12 | E1 parte de los checkpoints de sentimiento con cabeza nueva de 5 clases (nlptown conserva la suya, ya de 1-5★) | Ya están adaptados a la tarea; con 108 reseñas de 2★ en train conviene partir de lo más cercano |
| 21/12 | E1 con 4 épocas fijas (cambiado a 3, ver abajo), sin elegir época en val; 3 semillas; se informa media ± desviación | Elegir época con val y medir en val sobreestima; la curva por época se guarda solo como diagnóstico |
| 21/12 | E2 = mismo notebook con `perdida: ce_pesos` (1/√frecuencia) o `focal` | Un solo código para E1 y E2: la única diferencia es la pérdida |
| 21/12 | Se guardan pesos (fp16) y embeddings de train y val de la semilla 42 | E3 (kNN) los reutiliza sin reentrenar |
| 21/12 | Los notebooks leen del parquet solo las columnas necesarias | No cargar nunca `texto_original` (nombres sin pseudonimizar) |
| 21/12 | El notebook 02 se reanuda: guarda tras cada modelo un `estado_*.json` con lo hecho; al relanzar (misma sesión o con la salida de la versión fallida como input) se salta lo terminado | Un corte a mitad no obliga a repetir horas de GPU. Solo reanuda si la configuración coincide, para no mezclar E1 con E2 ni prueba rápida con completo |
| 21/12 | El dataset privado de Kaggle conserva la columna `texto_original` pero ningún experimento la usa (el notebook 02 ni la carga) | Rehacer el dataset no cambia ningún resultado; queda documentado que solo se trabaja con el texto pseudonimizado |
| 21/12 | Longitud máxima por modelo limitada a lo que admite (RoBERTuito: 128 tokens); un error de GPU irrecuperable detiene el notebook en vez de seguir; la prueba rápida incluye las reseñas más largas | La ejecución completa del 01 falló: 22 reseñas de val superan 128 tokens, RoBERTuito provocó un índice fuera de rango en la GPU y eso inutilizó la sesión para los demás modelos. La prueba rápida no lo detectó porque no tenía ninguna reseña larga |
| 21/12 | E1 pasa de 4 a 3 épocas | Rango recomendado 2-4 (Devlin et al., 2019); 3 por cuota de GPU (-25 % de tiempo, y E2/E4 repiten el entrenamiento). La curva por época dirá si se queda corto. Explicación para la memoria en `docs/notas_memoria/epocas_y_semillas.md` |
| 21/12 | **Qwen3.5-9B es el LLM para L1-L4** (Qwen3-8B descartado) | En val supera a Qwen3-8B con claridad (QWK 0,918 frente a 0,876; +0,043 [0,017, 0,081] pareado por farmacia) en español y en otros idiomas, con un 22 % más de latencia. Detalle en `reports/e0_l0_val.md` |
| 21/12 | E0 no apoya todavía el encoder compuesto: RoBERTuito empata con xlmt en español y pierde en otros idiomas | E0 compara modelos sin ajustar y de 3 clases; decide E1. Si RoBERTuito tampoco aporta allí, el encoder final será un multilingüe único |
| 21/12 | L1 evaluará decodificar con el valor esperado de las probabilidades además de con la más probable | En L0 sube la QWK de Qwen3.5-9B de 0,918 a 0,927; observado en val, así que se trata como opción de L1 y no como resultado |
| 21/12 | L1 = 3 prompts (L0 tal cual, escala descrita estrella a estrella, escala + reglas para casos difíciles) × 2 decodificaciones (más probable / valor esperado), fijados antes de ver resultados | Atacar las clases intermedias (4★ confundido con 5★, 1★ suavizado a 2★) sin ajustar el prompt a val. Prompts genéricos de negocio local, no de farmacia. La mejor variante se elige en val y se informa como tal |
| 21/12 | Para estrellas no se fuerza JSON en L1 (el plan lo preveía) | Con las probabilidades de los dígitos en una sola pasada no hay formato que fallar; JSON se deja para ABSA, donde la salida sí es estructurada |
| 22/12 | **Se descarta el encoder compuesto: el competidor encoder es xlmt (XLM-R) ajustado, un único modelo multilingüe** | En E1, RoBERTuito no supera al multilingüe en español (0,935 frente a 0,948) y el compuesto es claramente peor que el único en 2 de 3 semillas (−0,019, pareado por farmacia), además de duplicar entrenamiento y mantenimiento. Detalle en `reports/e1_val.md` |
| 22/12 | nlptown y RoBERTuito dejan de entrenarse a partir de E2 | nlptown ajustado es el peor (0,877) y RoBERTuito solo tenía sentido dentro del compuesto. Ahorra ~60 % de GPU en E2-E4 |
| 22/12 | E2 mantiene 3 épocas aunque la curva de E1 sigue subiendo en la 3.ª | Para que E1 → E2 solo cambie la pérdida. Se cita como limitación (Mosbach et al., 2021) |
| 22/12 | La decodificación por valor esperado, si se adopta, se aplica a los dos competidores | Mejora a los dos (LLM L0: 0,918 → 0,927; xlmt E1: +0,003 a +0,016). Aplicarla solo a uno sesgaría la comparación |
| 22/12 | E3 se compara con E1 de la semilla 42 (la única con embeddings guardados) | Es la peor semilla de xlmt (0,916); comparar con la media de E1 sería injusto para E3. En E2 se guardarán embeddings de todas las semillas |
| 22/12 | **4 semillas (42-45) en los entrenamientos a partir de E2** | En E1 la desviación entre semillas de xlmt (0,015) es del tamaño de las mejoras que se quieren medir. Una semilla más cuesta ~3 min por configuración. La inferencia del LLM (L1, L2) es determinista y no usa semillas |
| 22/12 | E2 = xlmt × {ce, ce_pesos, focal} × 4 semillas en una sola ejecución; la ce se repite como referencia | Cada pérdida se compara con la ce de su misma semilla y mismo código. Comprueba además que E1 se reproduce y da a E1 su 4.ª semilla |
| 22/12 | Desde E2 se guardan embeddings de todas las semillas y pesos solo de la 42 | E3 (kNN) necesita embeddings de todas; para test se reentrenará la configuración elegida. Evita ~6 GB de pesos |
| 22/12 | Se informa siempre acierto por clase y MAE macro, no solo QWK | El encoder ajustado gana en QWK sin predecir nunca 2★. Ver `docs/notas_memoria/fortalezas_encoder_llm.md` |
| 22/12 | Idea para la fase final: cascada encoder → LLM solo en reseñas dudosas | Fallan en sitios distintos; podría acercar el coste al del encoder y la calidad en intermedias a la del LLM. Umbral fijado en val, medido una vez en test |
| 22/12 | **L1: pasa a L2 el prompt p1 (rúbrica) con valor esperado** | p1 y p2 empatan con valor esperado (QWK 0,000 [−0,005, 0,005]; MAE macro −0,011 [−0,074, 0,061]); p2 tarda un 58 % más. Desempate por coste, criterio fijado antes de ver resultados. Ver `reports/l1_val.md` |
| 22/12 | **Valor esperado adoptado en los dos competidores** | Mejora la MAE macro del LLM en todas las variantes (−0,07 a −0,16) y también la del encoder; se cumple la condición de aplicarlo a ambos |
