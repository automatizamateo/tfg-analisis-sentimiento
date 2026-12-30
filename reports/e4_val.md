# E4: aumento de datos para las clases raras en el encoder (validación)

*30/12/2026. Notebook `02_encoder_estrellas` con `CONFIG = "e4_encoder_sinteticos"`, commit `d5722aa`, Kaggle 2×T4,
~55 min (3,2 min por entrenamiento). Validación: 941 reseñas. Datos: `results/e4/`, `results/preds/E4_*` y
`*_e4.csv`. Métricas con las dos decodificaciones en `reports/tablas/e4_metricas_decodificacion.csv`. Pareado con valor
esperado en `reports/tablas/e4_pareado_esperado.csv`. El diseño y la literatura están en
`docs/notas_memoria/datos_sinteticos.md`.*

## Qué se probó

xlmt ajustado con `ce` (3 épocas, lr 2e-5), 4 semillas (42-45) × 4 condiciones. En cada aumento se añaden a train
**200 reseñas por clase de 2★, 3★ y 4★** (600 en total, +9 %). Val y test no se tocan.

| | Condición | Qué se añade | Textos distintos (de 600) |
|---|---|---|---|
| E4-0 | `xlmt` | Nada (referencia; repite la `ce` de E2) | — |
| a | `sobremuestreo` | Copias al azar de reseñas reales de la clase | 372 |
| b | `embsmote` | Para cada punto interpolado en el espacio e5, la reseña real más cercana de la clase (Inoshita, 2026) | 345 |
| c | `llm` | Reseñas nuevas generadas por Llama 3.1 8B y filtradas (notebook 06) | 600 |

**Reproducibilidad:** E4-0 coincide con la `ce` de E2 en el 98,8-99,9 % de las predicciones, según la semilla. Su
media es QWK 0,940 y MAE macro 0,673, frente a 0,941 y 0,670 en E2.

## Resultados (media ± desviación de 4 semillas, todos, valor esperado)

| Condición | QWK | MAE macro | F1 macro | Exactitud | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|---|---|---|---|
| **xlmt (E4-0)** | **0,940 ± 0,007** | 0,673 ± 0,023 | 0,482 | **0,869** | **0,87** | 0,08 | 0,24 | 0,18 | **0,97** |
| a sobremuestreo | 0,935 ± 0,003 | 0,610 ± 0,023 | 0,493 | 0,844 | 0,80 | 0,17 | 0,34 | 0,21 | 0,95 |
| **b EmbSMOTE** | 0,936 ± 0,006 | **0,586 ± 0,030** | **0,513** | 0,842 | 0,77 | **0,27** | **0,34** | **0,27** | 0,94 |
| c LLM | 0,935 ± 0,004 | 0,655 ± 0,022 | 0,482 | 0,845 | 0,81 | 0,17 | 0,29 | 0,17 | 0,95 |
| *L1 (LLM, referencia)* | *0,946* | *0,554* | *0,519* | *0,855* | *0,79* | *0,44* | *0,29* | *0,23* | *0,96* |

**Con argmax** se ve el mismo orden: xlmt 0,931 / 0,751; sobremuestreo 0,932 / 0,633; EmbSMOTE 0,932 / 0,647;
LLM 0,930 / 0,735. Con argmax, xlmt sin aumento no acierta ninguna 2★, y los tres aumentos aciertan algunas
(9-14 %).

## Comparaciones pareadas (valor esperado, bootstrap por farmacia, 2.000 réplicas, por semilla)

Diferencia A − B (IC 95 %). En QWK, positivo = A mejor; en MAE macro, negativo = A mejor.

| A frente a B | Métrica | s42 | s43 | s44 | s45 | Resumen |
|---|---|---|---|---|---|---|
| a sobremuestreo − xlmt | QWK | +0,001 | **−0,013** [−0,024; −0,004] | **−0,012** [−0,026; −0,003] | +0,005 | peor en 2 de 4 |
| | MAE macro | **−0,090** | −0,030 | −0,037 | **−0,094** | mejor en 2 de 4 (media −0,063) |
| b EmbSMOTE − xlmt | QWK | −0,002 | **−0,016** [−0,033; −0,005] | −0,006 [−0,017; +0,000] | +0,009 | peor en 1 de 4 (media −0,004) |
| | MAE macro | **−0,114** | −0,052 | −0,043 | **−0,141** | mejor en 2 de 4 (media −0,087) |
| c LLM − xlmt | QWK | −0,004 | −0,011 | **−0,013** | +0,009 | peor en 1 de 4 |
| | MAE macro | −0,001 | −0,028 | +0,026 | **−0,069** | mejor en 1 de 4 (media −0,018) |
| **c LLM − a sobremuestreo** | QWK | −0,005 | +0,003 | −0,001 | +0,004 | empate en 4 de 4 |
| | MAE macro | **+0,089** | +0,002 | +0,063 | +0,024 | LLM peor en 1 de 4, empate en 3 (media +0,045) |
| **b EmbSMOTE − a sobremuestreo** | QWK | −0,003 | −0,003 | +0,006 | +0,004 | empate en 4 de 4 |
| | MAE macro | −0,024 | −0,022 | −0,005 | −0,048 | empate en 4 de 4 (media −0,025) |
| c LLM − b EmbSMOTE | MAE macro | **+0,113** | +0,024 | +0,069 | +0,072 | LLM peor en 1 de 4 (media +0,069) |

En negrita, las diferencias con el IC al completo de un lado del 0. Por idioma no hay ninguna diferencia clara en
"otros": son 181 reseñas, y solo 5 de 2★ y 5 de 3★.

**Frente a L1** (valor esperado, pareado):

| Condición | QWK frente a L1 | MAE macro frente a L1 |
|---|---|---|
| xlmt | empate en 4 de 4 | L1 mejor en 4 de 4 |
| sobremuestreo | L1 mejor en 1 de 4 | L1 mejor en 1 de 4, empate en 3 |
| **EmbSMOTE** | L1 mejor en 1 de 4 | **empate en 4 de 4** |
| LLM | empate en 4 de 4 | L1 mejor en 2 de 4 |

## Lectura

1. **Dar más peso a las clases raras mejora la MAE macro sin perder QWK de forma consistente.**
   - Sobremuestreo y EmbSMOTE bajan la MAE macro 0,06-0,09.
   - A cambio, la QWK baja de media 0,004-0,005. Es un empate en la mayoría de semillas, y del orden de la variación
     que hay entre ejecuciones con la misma semilla (E2).
   - Es el mismo intercambio que `ce_pesos` en E2, y algo más favorable: `ce_pesos` perdía 0,008 de QWK y era peor
     con claridad en 2 de 4 semillas.
   - Las reseñas de 1★ y 5★ que pasan a clases intermedias hacen bajar la exactitud 2,5 puntos.
2. **El texto nuevo del LLM no aporta nada sobre repetir reseñas reales (c frente a b).**
   - c empata en QWK con el sobremuestreo y es algo peor en MAE macro (+0,045 de media; con claridad en 1 de 4
     semillas). Frente a EmbSMOTE también es peor (+0,069).
   - Es lo que predecía la literatura (escrito antes de ver resultados): con 108-456 reseñas reales por clase rara, el
     LLM ya no supera a los métodos clásicos (Cegin et al., 2024).
   - Una explicación compatible con la revisión manual es que las sintéticas son más uniformes que las reales. Tienen
     un registro más formal, vocabulario de comercio genérico y longitudes más concentradas. Además, el juez rechaza
     justo las dudosas entre clases vecinas, que son las que más enseñarían.
3. **Cuáles se repiten importa poco (b frente a a).** EmbSMOTE empata con el sobremuestreo en todo y en las 4
   semillas. Va por delante en la estimación puntual de MAE macro (−0,025) y en 2★ (27 % frente a 17 %), pero sin
   que se pueda separar del azar. La ganancia viene sobre todo de añadir peso a las clases raras, no de elegir qué
   reseñas se repiten.
4. **Predicciones de la literatura:**
   - **2★ de otros idiomas:** el LLM no aporta. Con valor esperado acierta 7 de 20 (5 reseñas × 4 semillas), frente a
     4 de 20 sin aumento y 8 de 20 con EmbSMOTE. Con 5 reseñas no se puede concluir nada.
   - **4★ (Li et al., 2023):** no hay ganancia con el LLM (0,17 frente a 0,18). EmbSMOTE sube a 0,27.
5. **Coste:**
   - Inferencia: igual (1,6 ms por reseña), porque el modelo final es el mismo.
   - EmbSMOTE solo añade calcular los embeddings e5 de train una vez (segundos).
   - La generación con el LLM costó ~1 h de GPU y la revisión manual.

## Decisión

- **El encoder final es xlmt `ce` + EmbSMOTE (200 por clase de 2★-4★) + valor esperado.**
  - Criterio fijado antes: QWK, después MAE macro, después coste.
  - **QWK:** empata con la referencia en 3 de 4 semillas, con 0,004 menos de media. No llega a la regla con la que se
    descartó `ce_pesos` en E2 (peor con claridad en 2 de 4 semillas).
  - **MAE macro:** es la mejor de E4 (0,586; mejor con claridad en 2 de 4 semillas).
  - **Coste:** el mismo en inferencia.
  - **Frente a L1:** es la primera variante del encoder que empata en MAE macro en las 4 semillas.
  - El sobremuestreo queda descartado. Es peor en QWK con claridad en 2 de 4 semillas, la misma regla que en E2.
- **Las reseñas generadas por el LLM no se usan en el modelo final.**
  - El encoder final no ve ningún texto sintético. EmbSMOTE repite reseñas reales y solo usa la interpolación para
    elegir cuáles.
  - El dilema de §2 de `datos_sinteticos.md` queda resuelto en la práctica: lo que se evalúa en test se ha entrenado
    solo con reseñas reales.
- **Matices para la memoria:**
  - La elección entre los tres aumentos se hace en val. Hay algo de optimismo de ganador: EmbSMOTE no se separa del
    sobremuestreo en ninguna comparación directa.
  - La fase 5 dirá si la mejora de MAE macro se mantiene en test.
  - Pierde exactitud (0,869 → 0,842) y acierto en 1★ (0,87 → 0,77), porque lleva reseñas de los extremos al centro.
  - Esto se mide en test y se informa.
