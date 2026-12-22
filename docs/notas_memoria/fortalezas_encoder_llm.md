# Qué hace bien y qué hace mal cada competidor (tras E1 y L0)

*Nota para la memoria y guía de los siguientes entrenamientos. 22/12/2026. Datos: validación (941 reseñas);
`reports/e0_l0_val.md` y `reports/e1_val.md`.*

## La foto

| | Encoder: xlmt ajustado (E1, media de 3 semillas) | LLM: Qwen3.5-9B sin ajustar (L0) |
|---|---|---|
| QWK global | **0,934 ± 0,015** | 0,918 |
| Acierto 1★ (148) | **96 %** | 75 % |
| Acierto 2★ (16) | **0 %**: no la predice nunca | **31 %** |
| Acierto 3★ (24) | 24 % | 17 % |
| Acierto 4★ (65) | 10 % (la mayoría van a 5★) | **17 %** |
| Acierto 5★ (688) | **98 %** | 97 % |
| MAE macro (menos es mejor) | 0,76 | **0,70** |
| Errores de 3+ estrellas | 8-17 según semilla | 13 |
| Tiempo por reseña | **1,7 ms** | 183 ms (~105 veces más) |
| Coste de prepararlo | 3 min de entrenamiento por semilla | Nada (zero-shot) |

## Lectura

**El encoder ajustado es un especialista en los extremos.** Ha aprendido muy bien a separar 1★ de 5★, que son el 89 %
de las reseñas, y por eso gana en QWK. Pero con entropía cruzada y tan pocos ejemplos de 2★ (108 en train, el 1,6 %),
le sale más rentable no predecirla nunca: se equivoca en esas pocas y acierta más en las grandes. El 4★ lo absorbe el
5★ por el mismo motivo.

**El LLM entiende la escala, pero no nuestra distribución.** Sin haber visto ni una reseña de train, usa las cinco
estrellas y reparte mejor las intermedias (menor MAE macro). A cambio no sabe que en este corpus casi todo es 1★ o 5★:
rebaja algunas 1★ a 2★ (26 de 148) y es menos preciso en los extremos.

**Ninguno resuelve las clases intermedias.** 2★, 3★ y 4★ son difíciles para los dos. Parte es ruido de etiqueta: hay
reseñas idénticas con estrellas distintas (60 grupos con estrellas contradictorias en la fase 0) y textos breves como
"Buena atención" que la gente puntúa con 4 o con 5.

## Qué hacemos con esto en los siguientes pasos

| Paso | Qué se busca a partir de esta lectura |
|---|---|
| **E2** (pérdida ponderada / focal) | Que el encoder deje de ignorar 2★ y 4★ sin perder sus extremos. Éxito: sube el acierto en 2★-4★ y baja la MAE macro, con la QWK igual o poco menor |
| **L1** (prompt con la escala descrita) | Que el LLM distinga mejor 4★ de 5★ ("positiva con reservas") y no rebaje las quejas graves a 2★ |
| **L2** (RAG con ejemplos de train) | Darle al LLM la distribución real del corpus con ejemplos parecidos, que es justo lo que le falta |
| **L3** (QLoRA) | Lo mismo que el encoder ganó al ajustarse: aprender nuestro corpus |
| **E4 / L5** (sintéticos de 2★ y 3★) | Más ejemplos de las clases raras para los dos |
| **Métricas** | No mirar solo la QWK: un modelo puede ganar en QWK ignorando 2★. Se informa siempre MAE macro y acierto por clase |

## Idea a evaluar al final: combinar los dos

Como fallan en sitios distintos, se puede probar un **sistema en cascada**: el encoder decide cuando está seguro (la
mayoría de reseñas, que son extremos claros) y solo las dudosas pasan al LLM. Si el LLM solo ve, por ejemplo, el 15 %
de las reseñas, el coste se acerca al del encoder y la calidad en las intermedias, a la del LLM. Se evaluaría como
opción extra en la fase final, con el umbral de "seguro" fijado en val y medido una sola vez en test. Encaja con el
objetivo de decidir con métrica + coste + mantenimiento.
