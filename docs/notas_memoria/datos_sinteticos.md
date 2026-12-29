# Datos sintéticos (E4 / L5): diseño razonado

> **Borrador para revisar con la tutora (29/12).** Todavía no hay nada lanzado. Los resúmenes de los artículos salen
> de sus resúmenes en arXiv: hay que leer los artículos completos antes de fijar el diseño.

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

## 4. Diseño propuesto

Base para todas las variantes:
- el **encoder final**: xlmt ajustado con `ce` + valor esperado;
- 4 semillas cada una;
- el mismo entrenamiento que E2. Solo cambia el train.

| Variante | Qué se añade a train | Para qué |
|---|---|---|
| E4-0 | Nada (es E2 ce) | Referencia |
| E4-a | Copias de reseñas reales de 2★-4★ (sobremuestreo aleatorio) | Control: ¿basta con dar más peso a las clases raras, sin texto nuevo? (E2 con pesos ya apuntaba a que no) |
| E4-b | Método clásico/de vecinos, el que usen Cegin o Inoshita (por decidir tras leerlos) | Técnica establecida, como exige Cegin (2024) |
| E4-c | Reseñas generadas por un LLM a partir de reseñas reales de train, filtradas | El método "moderno" (Pecher et al., 2026) |

Condiciones, fijadas antes de ver resultados (del plan del 27/11, `docs/plan_experimental.md`):
- **Cantidad:** hasta un 5-10 % de train (~330-660 reseñas), repartidas entre 2★, 3★ y 4★, igual en a, b y c para que solo cambie el método.
- **Generador distinto de los competidores** (no Qwen3.5-9B). Si no, el encoder aprendería del rival y la comparación encoder frente a LLM se mezclaría con una destilación.
- **Filtro automático de coherencia:** la estrella pedida debe coincidir con la que infiere otro modelo.
- **Revisión humana de una muestra** (p. ej., 50 sintéticas): ¿parece una reseña real de farmacia? ¿la estrella es razonable?
- Cada reseña sintética queda marcada con `sintetica=True` y se guarda el prompt de generación.
- Criterio de decisión: el de siempre (QWK, luego MAE macro, luego coste), comparado con E4-0 y pareado por farmacia.

**L5 (el LLM).**
- La mejor configuración del LLM (L1) no se entrena, así que solo cabría usar los sintéticos como ejemplos en el prompt.
- L2 mostró que los ejemplos reales ya empeoran o empatan.
- **Propuesta:** no hacer L5 y justificarlo con L2 y L3. Alternativa si la tutora lo pide: L2 r1 con ejemplos sintéticos (una sola ejecución).

## 5. Preguntas para la tutora

1. ¿Qué artículos concretos comentasteis? ¿Son estos cuatro o hay otros que deba seguir?
2. ¿Vale comparar tres métodos (sobremuestreo, clásico, LLM) o prefiere uno solo bien justificado?
3. ¿Es aceptable no hacer L5 con el argumento de L2 y L3?
4. ¿Cuántas reseñas sintéticas revisadas a mano bastan para la validación humana?
