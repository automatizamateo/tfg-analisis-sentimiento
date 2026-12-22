# Técnicas que se comparan en el TFG

*Nota para la memoria. 22/12/2026. Cada competidor se mejora por pasos; esta nota explica qué técnica usa cada paso y
qué tipo de aprendizaje es. Las decisiones concretas están en `docs/decisiones.md`.*

## El mapa

| Paso | Técnica | ¿Cambian los pesos del modelo? | Tipo de aprendizaje |
|---|---|---|---|
| E0 / L0 | Usar el modelo tal cual | No | Ninguno (*zero-shot*) |
| E1 | Fine-tuning completo | Sí, todos | Supervisado |
| E2 | Fine-tuning con pérdida ponderada o focal | Sí, todos | Supervisado; cambia cuánto cuenta cada error |
| E3 | kNN sobre embeddings, combinado con la predicción | No | Basado en instancias (vecinos más cercanos) |
| L1 | Prompting: instrucciones trabajadas (escala descrita) | No | Ninguno: solo mejores instrucciones |
| L2 | RAG: ejemplos parecidos de train en el prompt | No | *In-context learning* (aprende de lo que lee, sin cambiar pesos) |
| L3 | QLoRA | Solo unas matrices pequeñas añadidas | Supervisado, eficiente en parámetros (PEFT) |
| L4 | QLoRA + RAG | Igual que L3 | Combinación de los dos |
| E4 / L5 | Datos sintéticos de 2★ y 3★ en train | Según el paso al que se añadan | Aumento de datos |

**Simetría entre competidores:** E1 ↔ L3 (ajustar el modelo con nuestras reseñas) y E3 ↔ L2 (consultar reseñas
parecidas de train en el momento de predecir). Así la comparación es entre enfoques equivalentes.

## Fine-tuning completo (E1, E2)

Se parte de un modelo ya entrenado (idioma + sentimiento), se sustituye su capa final por una de 5 salidas (1-5★) y se
sigue entrenando con las reseñas de train y sus estrellas. En cada lote de 32 reseñas se mide el error y se ajustan
**todos** los pesos un poco en la dirección que lo reduce: unas 207 veces por época y ~620 en las 3 épocas. Es posible
porque el encoder es pequeño (xlmt, ~280 millones de parámetros) y cabe entero en una GPU T4. Épocas y semillas se
explican en `epocas_y_semillas.md`.

**E2** es el mismo entrenamiento cambiando la **pérdida**, la fórmula que mide el error:
- **Ponderada (`ce_pesos`):** cada clase pesa 1/√frecuencia, así que equivocarse en una 2★ (el 1,6 % de train) cuenta
  más que equivocarse en una 5★. Corrige que el modelo ignore las clases raras.
- **Focal (`focal`):** además, reduce el peso de los ejemplos que el modelo ya acierta con seguridad y concentra el
  aprendizaje en los difíciles (Lin et al., 2017).

## kNN (E3)

**kNN = *k-Nearest Neighbors*, "k vecinos más cercanos".** Es **aprendizaje basado en instancias** (también llamado
perezoso): no entrena nada, guarda los ejemplos y, para cada caso nuevo, busca los más parecidos.

1. El encoder ajustado convierte cada reseña en un **embedding**: un vector de 768 números que resume su significado.
   Reseñas parecidas dan vectores cercanos (se mide con la similitud del coseno).
2. Para una reseña nueva se buscan las **k reseñas de train más parecidas** (por ejemplo, k = 10) y se mira qué
   estrellas tenían.
3. Se **combina** el voto de los vecinos con la predicción del modelo. Si el modelo duda entre 4★ y 5★ y 7 de los 10
   vecinos son 4★, se inclina hacia 4★.

Es el equivalente en el encoder del RAG del LLM: los dos aprovechan reseñas parecidas de train al predecir. No
necesita GPU si los embeddings ya están calculados.

## Prompting (L0, L1)

El LLM no se toca; solo cambia el texto que recibe. En L0 se le pregunta directamente cuántas estrellas puso el
cliente. En L1 se le describe qué significa cada estrella (por ejemplo, "4 = positiva con reservas") y reglas para
casos difíciles. En los dos se lee la probabilidad que da a cada dígito 1-5 en una sola pasada, sin generar texto, y
se decide con la más probable o con el valor esperado (Σ estrella × probabilidad).

## RAG (L2)

**RAG = *Retrieval-Augmented Generation*, generación aumentada con recuperación.** Antes de preguntar al LLM, se buscan
en train las reseñas más parecidas a la que hay que puntuar (con embeddings y una base vectorial, FAISS) y se ponen en
el prompt con sus estrellas reales, como ejemplos. El LLM **aprende en contexto** (*in-context learning*): imita los
ejemplos que lee, sin cambiar ningún peso. Sirve sobre todo para enseñarle cómo puntúa la gente en este corpus, que es
lo que le falta tras L0 (no sabe que casi todo es 1★ o 5★).

## QLoRA (L3, L4)

**QLoRA no es un modelo distinto: es una forma barata de ajustar el mismo Qwen3.5-9B** (Dettmers et al., 2023).

- **Por qué no se puede ajustar entero:** tiene ~9.000 millones de parámetros. Ajustarlos todos exige tener en la GPU
  los pesos, sus gradientes y el estado del optimizador: más de 100 GB. Una T4 tiene 15 GB.
- **Q de cuantizado:** el modelo se carga en 4 bits (~6 GB) y se **congela**; sus pesos originales no cambian.
- **LoRA (*Low-Rank Adaptation*, Hu et al., 2021):** junto a algunas capas se añaden unas **matrices pequeñas**, que
  son lo único que se entrena: menos del 1 % de los parámetros.
- **Resultado:** el Qwen3.5-9B original más un **adaptador** de unas decenas de MB que le enseña la tarea. Para predecir
  se cargan los dos juntos.

Comparado con el encoder: a xlmt se le cambian todos los pesos porque cabe en la GPU; a Qwen se le añade un adaptador
porque no cabe.

## Datos sintéticos (E4, L5)

Reseñas artificiales de 2★ y 3★ generadas a partir de reseñas reales (con un modelo distinto de los competidores),
filtradas para que la estrella pedida coincida con la inferida y añadidas **solo a train** (hasta un 5-10 %). Se mide
con y sin ellas sobre la mejor configuración de cada competidor. Justificación y límites en `docs/plan_experimental.md`.

## Referencias

- Dettmers, T., Pagnoni, A., Holtzman, A. y Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*.
  NeurIPS. https://arxiv.org/abs/2305.14314
- Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. https://arxiv.org/abs/2106.09685
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
  https://arxiv.org/abs/2005.11401
- Lin, T.-Y., Goyal, P., Girshick, R., He, K. y Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV.
  https://arxiv.org/abs/1708.02002
- Khandelwal, U. et al. (2020). *Generalization through Memorization: Nearest Neighbor Language Models*. ICLR.
  https://arxiv.org/abs/1911.00172 (combinar un modelo con kNN sobre sus propias representaciones)
