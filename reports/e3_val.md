# E3: kNN sobre los embeddings del encoder, combinado con su predicción (validación)

*23/12/2026. En local, sin GPU: `python -m src.encoder.knn` (código en `src/encoder/knn.py`). Usa los embeddings
guardados en E2 (`models/e2/`, 4 semillas × 2 pérdidas). Validación: 941 reseñas. Datos: `results/e3/`,
`results/preds/E3_*`.*

## Qué se probó

Para cada reseña de val:
1. Se buscan sus **k reseñas de train más parecidas**, con similitud del coseno entre los embeddings del propio xlmt
   ajustado (vector CLS de 768 números).
2. Se forma una distribución de estrellas con su voto, donde cada vecino pesa ∝ exp(similitud / 0,05).
3. Se mezcla con la del modelo: **p = (1 − λ) · p_modelo + λ · p_kNN**.
4. Se decodifica con valor esperado.

Con λ = 0 se obtiene el modelo solo (E2) y con λ = 1 el kNN solo.

- Rejilla: k ∈ {5, 10, 20, 50, 100} y λ ∈ {0; 0,1; 0,25; 0,5; 0,75; 1}. La temperatura se fijó de antemano.
- Se aplica sobre los dos encoders que quedaron tras E2: `ce` y `ce_pesos`.
- **Evaluación honesta:** elegir k y λ mirando val y medir en el mismo val sería optimista. Por eso val se parte en 5
  grupos de farmacias: k y λ se eligen con 4 grupos (mejor QWK media de las 4 semillas) y se aplican al quinto. Las
  cifras de abajo son esas, "fuera de pliegue".

## Resultados (media de 4 semillas, todos, valor esperado)

| Encoder | QWK modelo solo | QWK con kNN | MAE macro modelo solo | MAE macro con kNN | 2★ | 3★ | 4★ |
|---|---|---|---|---|---|---|---|
| ce | 0,941 ± 0,006 | 0,941 ± 0,006 | 0,670 | 0,663 | 9 % | 25 % | 19 % |
| ce_pesos | 0,933 ± 0,005 | 0,936 ± 0,006 | **0,590** | 0,640 | 9 % | 32 % | 21 % |

**Comparaciones pareadas** (bootstrap por farmacia, 2.000 réplicas, por semilla):

| | Frente al modelo solo | Frente a L1 (LLM) |
|---|---|---|
| ce + kNN | QWK: empate en 4 de 4. MAE macro: mejor con claridad en 1 de 4 (−0,007 de media) | QWK: empate en 4 de 4. MAE macro: L1 mejor en 4 de 4 |
| ce_pesos + kNN | QWK: mejor en 1 de 4 (+0,003). **MAE macro: peor con claridad en 2 de 4** (+0,05) | QWK: L1 mejor en 1 de 4. MAE macro: L1 mejor en 3 de 4 |

**k y λ elegidos:**
- `ce`: k = 20 y λ entre 0,1 y 0,5.
- `ce_pesos`: k = 50-100 y λ entre 0,5 y 1. Es decir, casi solo el kNN.

**Incluso con el mejor punto de la rejilla elegido a posteriori** (optimista), la mejora es de +0,002 de QWK y −0,017 de
MAE macro: irrelevante. Ver `results/e3/e3_rejilla_media.csv`.

**Coste:** ~6 ms por reseña en CPU para buscar entre 6.609 vectores. Es más que la propia inferencia del encoder
(1,6 ms en GPU).

## Por qué no aporta

1. **El kNN mira el mismo espacio que el clasificador.** La capa final del encoder es lineal sobre ese mismo vector
   CLS. Tras el ajuste, el espacio ya está organizado por estrellas, así que los vecinos "votan" lo mismo que el modelo.
   El kNN solo (λ = 1) da prácticamente la misma QWK que el modelo (0,934-0,942).
2. **Los vecinos traen la distribución real del corpus.** Si casi todo train es 5★, el voto de los vecinos empuja hacia
   las clases frecuentes. En `ce_pesos` eso deshace lo que la pérdida ponderada había conseguido: la MAE macro empeora
   de 0,59 a 0,64.
3. Khandelwal et al. (2020) obtienen mejoras con kNN-LM cuando la base de ejemplos aporta información que el modelo
   no ha memorizado (dominios nuevos, bases mucho mayores que el entrenamiento). Aquí la base es el mismo train con el
   que se ajustó el modelo, que ya lo ha absorbido.

## Decisión

- **E3 no se adopta.** No mejora con claridad, añade coste y complejidad.
- **El encoder final es xlmt ajustado con `ce` + valor esperado, sin kNN.** `ce_pesos` queda descartada: E3 no la
  rescata y sigue perdiendo en QWK.
- **Lección para L2:** el RAG del LLM usa un embedder **neutral** (e5), no el del competidor, y el LLM **no** ha visto
  train. Ahí los ejemplos sí traen información nueva. El riesgo del punto 2 (empujar hacia 5★) también aplica, y por eso
  L2 incluye una variante con ejemplos **equilibrados** por estrella.
