# Datos sintéticos (E4 / L5): diseño razonado

> Diseño fijado el 29/12, antes de generar nada ni ver resultados. Código: `src/sinteticos.py`, notebook
> `06_sinteticos_llm.ipynb` (generación) y notebook 02 con `CONFIG = "e4_encoder_sinteticos"` (entrenamiento).

## 1. Por qué ahora

Tres pasos seguidos han fallado por la misma razón:
- kNN sobre embeddings (E3);
- RAG (L2);
- QLoRA (L3).

Los tres empatan en QWK y no mejoran las clases intermedias. En L3, además, ajustar el LLM lo lleva al perfil del encoder: sin aciertos en 2★ con argmax.

En train hay muy pocas reseñas de 2★, 3★ y 4★ (en val son el 1,7 %, el 2,6 % y el 6,9 %). El cuello de botella es la escasez de ejemplos, no el método. Los datos sintéticos atacan justo eso.

## 2. El dilema: si aprende con datos sintéticos, ¿cuánto vale de verdad?

La medición nunca usa sintéticos:
- **Los sintéticos van solo a train.** Validación y test son 100 % reseñas reales.
- **El test está congelado:** son farmacias que el modelo nunca ha visto, separado por farmacia, y se usa una sola vez en la fase 5.
- **Generación:** el generador solo ve reseñas de train, nunca de val ni de test.

Por tanto, cualquier mejora que se mida es una mejora sobre reseñas reales. Los sintéticos cambian **qué aprende** el modelo, no **cómo se mide**.

**Lo que sigue sin saberse** es cómo se comportará con reseñas futuras: otras farmacias, otra época u otro estilo. Pero esa incertidumbre la comparten todos los modelos del estudio, con o sin sintéticos, y se cita como limitación general.

**Lo que sí hay que vigilar** es que el modelo aprenda artefactos del generador en lugar de la clase: textos más largos, frases "de manual", vocabulario repetido. Inoshita (2026) observa justo eso: los artefactos del LLM se asocian a peor clasificación. Medir con y sin sintéticos en datos reales lo detecta.

## 3. Qué dice la literatura

| Artículo | Qué aporta | Cómo se usa aquí |
|---|---|---|
| Cegin, Simko y Brusilovsky (2024), arXiv 2408.16502 | Compara el aumento de datos con LLM frente a técnicas establecidas. El LLM solo compensa su coste cuando hay muy pocos ejemplos de partida; en muchos casos las técnicas clásicas igualan o superan | Justifica **no ir directo al LLM**: hay que compararlo con un método clásico. Nuestro caso (~100 reseñas de 2★) es el escenario de pocos ejemplos en el que el LLM sí podría compensar |
| Pecher et al. (2026), Findings of EACL 2026, arXiv 2601.16278 | Un LLM multilingüe genera datos sintéticos en 11 idiomas. Modelos pequeños ajustados con ellos superan al propio LLM generador. Conclusión: los LLM sirven mejor como "generadores (profesores)" que como clasificadores | Justifica **generar con un LLM para entrenar el encoder**, también en otros idiomas. Prueban además los sintéticos como ejemplos en el prompt (el equivalente a L5) |
| Li et al. (2023), EMNLP 2023, arXiv 2310.07849 | Cuanto más subjetiva es la tarea, peor funcionan los datos sintéticos | **Limitación:** la diferencia entre 4★ y 5★ es subjetiva, así que cabe esperar una ganancia modesta |
| Inoshita (2026), preprint, arXiv 2608.12340 | 11 métodos en clasificación desbalanceada. Generar con LLM empata con el sobremuestreo por vecinos en el espacio de embeddings o queda por debajo; la diversidad superficial no ayuda; los artefactos del LLM perjudican | Justifica incluir un **sobremuestreo** como competidor del LLM. Al ser preprint, se cita como apoyo y no como base principal |

## 4. Diseño (fijado)

Base para todas las variantes:
- el **encoder final**: xlmt ajustado con `ce` + valor esperado;
- 4 semillas cada una;
- el mismo entrenamiento que E2. Solo cambia el train.

En los tres aumentos se añade la **misma cantidad**: 200 reseñas por clase de 2★, 3★ y 4★, 600 en total.
- Es el 9 % de train, dentro del 5-10 % fijado en el plan del 27/11.
- 200 por clase es lo que usa Pecher et al. (2026).

| Variante | Qué se añade a train | Base en la literatura |
|---|---|---|
| E4-0 | Nada (se repite E2 `ce` como referencia) | — |
| E4-a `sobremuestreo` | 200 copias por clase de reseñas reales, al azar con reemplazo | Control: más peso para las clases raras, ningún texto nuevo |
| E4-b `embsmote` | 200 reseñas reales por clase elegidas por interpolación en el espacio de embeddings: se toma una reseña ancla al azar y uno de sus 5 vecinos de la misma clase, se interpola entre ambos con λ ~ U(0,1) y se añade la reseña real de la clase más cercana al punto (embedder neutral e5, como en L2) | Inoshita (2026), su recomendación para clasificación desbalanceada. SMOTE: Chawla et al. (2002) |
| E4-c `llm` | 200 reseñas generadas por clase | Pecher et al. (2026); Cegin et al. (2024) |

**Generación (E4-c)**, como Pecher et al. (2026):
- **Generador:** Llama 3.1 8B Instruct, distinto de los dos competidores (Inoshita y Cegin usan modelos Llama de ese tamaño).
- **Prompt:** 10 reseñas reales de train de la estrella pedida, al azar, y el modelo escribe 5 nuevas.
  - El idioma de cada llamada se sortea con la proporción que tiene esa clase en train, entre los que Llama 3.1 soporta: es, en, de, fr, it, pt.
  - Los ejemplos son del mismo idioma cuando los hay.
- **Muestreo:** temperatura 0,7, top_p 0,9 y penalización de repetición 1,2 (los de Pecher et al.).
- **Longitud:** se pide la del rango intercuartílico de la clase en train. En la prueba, las sintéticas de 3★ salían casi 3 veces más largas que las reales (230 frente a 85 caracteres), y Inoshita (2026) asocia ese artefacto a peor clasificación.

**Filtros**, en este orden:
1. Longitud.
2. Idioma: el pedido, comprobado con `langdetect` a partir de 40 caracteres.
3. Duplicado exacto de train o de otra sintética.
4. Casi copia: coseno (e5) con una reseña de train o sintética ya aceptada por encima del percentil 99 del vecino más parecido entre reseñas reales distintas de train (~0,984).
   - En la prueba en Kaggle, un umbral fijo de 0,95 rechazaba reseñas que no eran copias: con e5, la mitad de las reseñas reales tienen otra en train a más de 0,944.
   - Calibrado con datos reales, sin mirar ningún resultado.
5. **Juez:** el propio generador puntúa la reseña con la rúbrica de L1, como en Pecher et al. (2026), donde el generador hace de juez. Se acepta si la estrella más probable es la pedida.

Se guardan las rechazadas con el motivo y los ids de los ejemplos usados para cada aceptada.

**Revisión humana:**
- Una muestra de **30** (10 por clase), con dos preguntas: ¿parece una reseña real? ¿la estrella es razonable?
- Es un control de calidad, como en Cegin et al. (2024) y Pecher et al. (2026), que revisan a mano un subconjunto. No es una anotación.

**Decisión:**
- Criterio de siempre: QWK, después MAE macro, después coste. Cada aumento se compara con E4-0 en la misma semilla, pareado por farmacia.
- Las dos comparaciones clave para la memoria:
  - **c frente a b**: ¿aporta el texto nuevo del LLM algo más que elegir bien reseñas reales?
  - **b frente a a**: ¿importa cuáles se repiten?

**Predicciones de la literatura (escritas antes de ver resultados):**
- Tenemos 108-456 reseñas reales por clase rara.
  - Según Cegin et al. (2024), con más de 50-100 ejemplos de partida el LLM ya no supera a los métodos clásicos.
  - Según Inoshita (2026), con más de 2.000 reseñas de train EmbSMOTE gana.
  - **Lo esperable es que c no supere a b.**
- Donde el LLM sí podría aportar es en las 2★ de otros idiomas, donde hay 30. Pecher et al. ven el mayor beneficio en los idiomas con pocos datos.
- Por Li et al. (2023), cabe esperar una ganancia modesta en 4★ frente a 5★, que es la distinción más subjetiva.

**L5 (el LLM) no se hace:**
- La mejor configuración del LLM (L1) no se entrena, y L3 mostró que entrenarlo empeora.
- Los sintéticos solo podrían entrar como ejemplos en el prompt, y L2 ya mostró que los ejemplos reales no ayudan.

## 5. Referencias

- Cegin, J., Simko, J. y Brusilovsky, P. (2024). *LLMs vs Established Text Augmentation Techniques for Classification:
  When do the Benefits Outweight the Costs?* arXiv:2408.16502.
- Chawla, N. V., Bowyer, K. W., Hall, L. O. y Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling
  Technique*. Journal of Artificial Intelligence Research, 16.
- Inoshita, K. (2026). *Class-Structure Preservation Beats Diversity: A Comprehensive Benchmark of Text Augmentation
  Methods for Imbalanced Text Classification*. arXiv:2608.12340 (preprint).
- Li, Z., Zhu, H., Lu, Z. y Yin, M. (2023). *Synthetic Data Generation with Large Language Models for Text
  Classification: Potential and Limitations*. EMNLP. arXiv:2310.07849.
- Pecher, B., Cegin, J., Belanec, R., Srba, I., Simko, J. y Bielikova, M. (2026). *Better as Generators Than
  Classifiers: Leveraging LLMs and Synthetic Data for Low-Resource Multilingual Classification*. Findings of EACL.
  arXiv:2601.16278.
