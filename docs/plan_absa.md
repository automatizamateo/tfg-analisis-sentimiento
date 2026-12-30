# Plan de la Vía B (ABSA)

*Propuesta del 30/12/2026, pendiente de cerrar con el tutor. Sustituye a la §4 de `cambios_plan_30nov.md` en cuanto
al orden. Las preguntas abiertas están al final.*

## Punto de partida

**La Vía A (estrellas) está cerrada en validación.** Las dos recetas ganadoras son:

| | Encoder | LLM |
|---|---|---|
| Modelo base | xlmt (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) | Qwen3.5-9B en 4 bits (NF4) |
| Receta ganadora en estrellas | Ajuste con `ce`, 4 semillas, más peso a las clases raras (EmbSMOTE) y valor esperado | Prompt con rúbrica (L1), sin entrenar |
| Qué no funcionó | kNN (E3), sintéticas del LLM (E4) | RAG (L2), QLoRA (L3) |

La evaluación en test de estrellas (fase 5) no se hace: decisión del 30/12. Los resultados de la Vía A se informan en
validación.

**Lo que pasa a ABSA es la receta, no el modelo entrenado.**
- La cabeza de estrellas no sirve para ABSA, porque ABSA tiene otra salida: qué aspectos menciona la reseña y con qué
  sentimiento.
- Del encoder se hereda:
  - el modelo base;
  - el ajuste con 4 semillas;
  - la idea de reforzar lo poco frecuente, aquí los aspectos raros.

  EmbSMOTE como tal no se traslada.
- Del LLM se hereda:
  - el modelo;
  - un prompt con definiciones explícitas, el equivalente de la rúbrica;
  - no entrenar, porque L3 mostró que el ajuste lo empeoraba. Por la misma razón no se repiten RAG ni QLoRA.
- Es lo que se dejó aparcado en L1: aquí la salida sí es estructurada (JSON).

**Datos:**
- Hay 8.734 reseñas aptas para ABSA (`apto_absa`):

  | train | val | test |
  |---|---|---|
  | 6.136 | 864 | 1.734 |

- Las no aptas son casi todas de una o dos palabras (mediana 2, frente a 17 en las aptas).
- Se usa el mismo split por farmacia que en estrellas.

## Lo que hace que ABSA no sea "estrellas otra vez"

1. **La verdad hay que construirla.** En estrellas venía dada; aquí hacen falta etiquetas, y es el cuello de botella
   de toda la vía.
2. **Hay dos capas.**
   - **Cerrada:** 10-12 categorías fijas. Es donde compiten los dos modelos, porque es lo único que puede predecir el
     encoder.
   - **Abierta:** emoción, intención (volverá, abandona, recomienda), gravedad de 0 a 3 y acción sugerida. Solo la
     puede hacer el LLM, y se evalúa aparte, de forma blanda, como valor añadido.
   - Resultado posible e interesante para la memoria: que empaten en la capa cerrada y el LLM aporte además
     información de negocio que el encoder no puede dar.
3. **Varias salidas por reseña.** Una reseña puede tener 0, 1 o varios aspectos, cada uno con su sentimiento.

## Fases

| Fase | Qué es | Quién | Sale de aquí |
|---|---|---|---|
| **B0. Taxonomía v1** | Extracción abierta sin lista previa sobre 300 reseñas de train (`prompts/extraccion_abierta_v1.md`). Se agrupan los términos con embeddings e5 y se proponen 10-12 categorías con su definición, más la capa abierta | Claude (Opus) propone, el autor aprueba | `src/taxonomia.py` v1 y una nota para la memoria sobre cómo se indujo |
| **B1. Validar la verdad de referencia** | Guía de anotación y hoja. Primero 5 reseñas aparte para calibrar y después 50-100 de test, anotadas de forma independiente por dos humanos. Opus anota las mismas | Autor + segundo anotador | Acuerdo humano-humano (el techo realista) y humano-Opus: kappa de Cohen y F1 de pares |
| **B2. Etiquetado completo** | Si Opus alcanza un acuerdo comparable al humano, etiqueta todas las reseñas aptas con un script que se puede retomar y siempre el mismo prompt | Claude (Opus) | Etiquetas de train, val y test |
| **B3. Encoder** | xlmt con una salida por aspecto (no mencionado / POS / NEU / NEG). 4 semillas, con y sin más peso a los aspectos raros. Se elige en val | Kaggle | Mejor variante del encoder |
| **B4. LLM** | Qwen3.5-9B con la taxonomía y sus definiciones en el prompt, salida JSON y 2-3 variantes de prompt fijadas antes de ver resultados. Se elige en val | Kaggle | Mejor variante del LLM, con capa cerrada y capa abierta |
| **B5. Test** | Los dos finalistas, una sola vez, con coste (ms por reseña, GPU, esfuerzo de reentrenar) | Kaggle | Comparación final de ABSA |

**Métricas** (las del plan original):
- F1 micro de pares aspecto+sentimiento, la principal;
- F1 de detección por aspecto;
- F1 macro de polaridad.

Todas por idioma (español frente al resto), con IC por bootstrap agrupado por farmacia y pareado en el 1 contra 1.

**Comprobación de coherencia:** el sentimiento de los aspectos debería cuadrar con las estrellas. Por ejemplo, una
reseña de 1★ sin ningún aspecto negativo es sospechosa.

**Criterio de selección** (por fijar antes de ver resultados, como en la Vía A): F1 de pares primero, después F1
macro de polaridad, después coste.

**Privacidad:**
- A Opus solo se le pasa el texto pseudonimizado, con `[EMPLEADO]`; nunca `texto_original`.
- Las etiquetas y los textos no se suben al repositorio. Solo se suben métricas y agregados.

## Preguntas abiertas para cerrar con el tutor

1. **Segundo anotador.**
   - ¿Quién puede anotar 50-100 reseñas (1-2 h)? Puede ser un compañero o el propio tutor.
   - Si no hay nadie: usar otro LLM (Gemini) como segundo anotador, informado como tal. Es una alternativa más débil.
2. **Etiquetado con Opus.**
   - ¿Le parece bien que la verdad de referencia sea Opus validado contra humanos (Hellwig et al., 2025) y que las
     reseñas pseudonimizadas pasen por Opus?
3. **Tamaño de la muestra de validación humana.** Con 50 reseñas, el IC de un acierto de 0,80 es de unos ±11
   puntos; con 100 se estrecha.
4. **Alcance de la capa abierta.** ¿Se evalúa (a mano, sobre una muestra) o solo se muestra como ejemplo de valor de
   negocio?
5. **Test de estrellas.** Se ha decidido no hacerlo. Confirmar que basta con informar la Vía A en validación, y
   reflejarlo como limitación.

## Siguiente paso

Cuando el tutor responda, se empieza por B0: la extracción abierta y la propuesta de taxonomía. B0 no depende de las
preguntas 1, 3 y 4, pero sí de la 2, porque usa Opus sobre reseñas reales.
