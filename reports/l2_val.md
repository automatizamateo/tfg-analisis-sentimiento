# L2: RAG para Qwen3.5-9B (validación)

*29/12/2026. Notebook `04_llm_rag_estrellas`, commit `6145072`, Kaggle 2×T4. Validación: 941 reseñas. Datos:
`results/l2/`, `results/preds/L2_*`, `reports/tablas/l2_pareado_extra.csv`.*

## Qué se probó

Este paso parte de lo elegido en L1: el prompt p1 con la rúbrica. Para cada reseña de val se buscan en train las más
parecidas y se ponen en el prompt con las estrellas reales de sus autores.

- **Embedder:** `intfloat/multilingual-e5-base`, un modelo neutral que no es ninguno de los competidores.
- **Búsqueda:** exacta por coseno con FAISS. En la base solo está train.

Hay dos variantes, fijadas antes de ver resultados:

| Variante | Ejemplos en el prompt |
|---|---|
| `r1_similares` | Las 8 reseñas de train más parecidas, con la distribución de estrellas que salga |
| `r2_equilibrados` | Las 2 más parecidas de cada estrella. Son 10 ejemplos cuando hay candidatos; si no, como mínimo 5 |

## Resultados (todos, n = 941)

| Variante | QWK | MAE macro ↓ | F1 macro | 1★ | 2★ | 3★ | 4★ | 5★ | ms/reseña |
|---|---|---|---|---|---|---|---|---|---|
| **L1 (p1, esperado), referencia** | **0,946** | **0,554** | 0,519 | 0,79 | 0,44 | 0,29 | 0,23 | 0,96 | 311 |
| r1_similares, argmax | 0,942 | 0,601 | **0,541** | **0,87** | 0,31 | 0,17 | 0,35 | 0,96 | 814 |
| r1_similares, esperado | 0,934 | 0,554 | 0,497 | 0,57 | 0,38 | 0,46 | 0,31 | 0,93 | 814 |
| r2_equilibrados, argmax | 0,916 | 0,603 | 0,478 | 0,72 | 0,38 | 0,12 | 0,48 | 0,87 | 873 |
| r2_equilibrados, esperado | 0,878 | 0,593 | 0,369 | 0,20 | 0,44 | 0,38 | 0,54 | 0,80 | 873 |
| *Solo los vecinos (voto de 8, sin LLM)* | *0,882* | *1,00* | | *0,89* | *0,00* | *0,00* | *0,03* | *1,00* | |

**Comparación pareada frente a L1** (bootstrap por farmacia):

| Variante | QWK | MAE macro |
|---|---|---|
| r1, argmax | −0,004 [−0,015; 0,011]: **empate** | +0,047 [−0,044; 0,150]: empate. En otros idiomas, L1 es mejor con claridad (+0,26) |
| r1, esperado | −0,013 [−0,023; −0,001]: **L1 mejor** | Empate |
| r2, argmax | −0,030: **L1 mejor** | Empate |
| r2, esperado | −0,069: **L1 mejor** | Empate; además F1 −0,15, L1 mejor |

**Frente al encoder** (xlmt ce + valor esperado, 4 semillas), r1 con argmax empata en QWK en las 4 semillas y es mejor
en MAE macro con claridad en 1 de 4.

## Qué ha pasado

1. **Los ejemplos corrigen lo que buscábamos, pero estropean otras cosas.** Con r1 y argmax:
   - las 1★ rebajadas a 2★ bajan de 23 a 11 (acierto en 1★ del 79 % al 87 %);
   - las 4★ acertadas suben de 15 a 23;
   - a cambio, empeoran 2★ y 3★: los vecinos casi nunca son de esas estrellas, porque solo el 1,6 % y el 2,6 % de train
     lo son;
   - y empeoran los otros idiomas, porque la mayoría de ejemplos de train están en español.

   En conjunto queda en empate con L1.
2. **El RAG le quita seguridad al modelo, y eso rompe el valor esperado.**
   - La probabilidad media de la estrella elegida baja de 0,90 (L1) a 0,85 (r1) y a 0,73 (r2); la entropía pasa de 0,30
     a 0,45 y a 0,70.
   - Con distribuciones más repartidas, el valor esperado arrastra los extremos hacia el centro: con r1, 52 reseñas de
     1★ pasan a 2★.
   - Por eso en L2, al revés que en L1, el argmax supera al valor esperado.
3. **Los ejemplos equilibrados confunden al modelo sobre cuántas reseñas de cada estrella hay.** Si ve siempre
   ejemplos de las cinco estrellas, deja de suponer que casi todo es 5★ o 1★ y lleva las predicciones hacia el centro
   (5★ acertadas: 87 % y 80 %). Es el efecto contrario al que se vio en E3 y empeora todo.
4. **La búsqueda sola sabe menos que el LLM.** El voto de los vecinos da QWK 0,88 y nunca predice 2★ ni 3★. Los
   vecinos de e5 se parecen en el tema ("Muy amables" junto a "Muy profesionales"), pero no siempre en la estrella: en
   reseñas cortas y genéricas la gente pone 4 o 5 casi al azar. La mitad de las reseñas tienen vecinos unánimes, y casi
   siempre son 5★.
5. **Cuesta más:** 814-873 ms por reseña, 2,6 veces más que L1, por los ejemplos en el prompt.

## Decisión

Se aplica el criterio de siempre: mejor QWK; si hay empate, mejor MAE macro; si sigue habiendo empate, lo más simple o
barato.

- **L2 no se adopta.** La mejor variante (r1, argmax) empata con L1 en QWK y en MAE macro, y es 2,6 veces más cara.
- **El LLM sigue con L1: rúbrica p1 + valor esperado.**
- **Para L4 (QLoRA + RAG)**, solo tendría sentido probar `r1_similares` con argmax.

## Lectura para la memoria

E3 y L2 son los dos "RAG" del estudio, y **ninguno mejora a su competidor**. La razón de fondo es la misma: el corpus es
muy desigual (73 % de 5★) y las reseñas parecidas de train traen sobre todo información sobre las clases frecuentes,
que los dos competidores ya manejan bien. La recuperación ayuda cuando aporta conocimiento que el modelo no tiene. Aquí
el problema de las clases intermedias es de escasez y de ruido de etiqueta, y eso no lo resuelve buscar ejemplos.
Apunta a los datos sintéticos (E4 / L5) o a ajustar el LLM (L3).
