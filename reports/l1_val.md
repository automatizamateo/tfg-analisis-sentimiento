# L1: prompt trabajado para Qwen3.5-9B (validación)

*22/12/2026. Notebook `03_llm_estrellas`, commit `a815027`, Kaggle 2×T4. Validación: 941 reseñas (760 es, 181 otros).
Datos: `results/l1/`, `results/preds/L1_*`, `reports/tablas/l1_pareado_vs_e1.csv`.*

## Qué se probó

El mismo Qwen3.5-9B de L0, sin ajustar, con tres prompts y dos formas de leer la respuesta:

- **p0:** el prompt de L0, como control.
- **p1, rúbrica:** describe qué significa cada estrella.
- **p2, rúbrica con reglas:** la rúbrica más reglas para casos difíciles.

Las respuestas se leen de dos formas: **argmax** (la estrella más probable) y **esperado** (Σ estrella × probabilidad, redondeado).

**Control:** p0 con argmax reproduce L0 exactamente: diferencia 0 en todas las métricas y grupos. El resto de diferencias se deben al prompt, no al entorno.

## Resultados (todos, n = 941)

| Variante | QWK [IC95] | MAE macro ↓ | F1 macro | ms/reseña |
|---|---|---|---|---|
| p0, argmax (= L0) | 0.918 [0.891, 0.943] | 0.698 | 0.465 | 163 |
| p0, esperado | 0.927 [0.911, 0.941] | 0.624 | 0.473 | 163 |
| p1, argmax | 0.937 [0.918, 0.953] | 0.648 | 0.515 | 311 |
| **p1, esperado** | **0.946** [0.934, 0.957] | **0.554** | 0.519 | 311 |
| p2, argmax | 0.946 [0.930, 0.960] | 0.621 | 0.517 | 493 |
| p2, esperado | 0.946 [0.932, 0.958] | **0.542** | **0.531** | 493 |

**Por idioma** (p1, esperado): es 0.954 y otros 0.911. En L0 eran 0.930 y 0.868. La rúbrica mejora más el grupo de otros idiomas.

**Acierto por estrella:**

| Variante | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| L0 (p0, argmax) | 0.75 | 0.31 | 0.17 | 0.17 | 0.97 |
| p1, esperado | 0.79 | 0.44 | 0.29 | 0.23 | 0.96 |
| p2, esperado | 0.80 | 0.50 | 0.29 | 0.25 | 0.95 |
| *E1 xlmt (media de 3 semillas, argmax)* | *0.96* | *0.00* | *0.24* | *0.10* | *0.98* |

## Comparaciones pareadas (bootstrap por farmacia, 2.000 réplicas)

**Frente a L0:** p1 y p2 con valor esperado mejoran la QWK en **+0.028**, con IC [0.007, 0.050], y la MAE macro en **−0.14 a −0.16**. Es una mejora clara en las dos.

**p2 frente a p1:**
- **Con valor esperado, empate:** QWK 0.000 [−0.005, 0.005] y MAE macro −0.011 [−0.074, 0.061].
- Con argmax, p2 gana +0.009 en QWK.
- Las reglas extra no aportan cuando se usa el valor esperado, y p2 tarda un 58 % más (493 frente a 311 ms).

**L1 (p1, esperado) frente al encoder E1 xlmt, semilla a semilla:**

| | s42 | s43 | s44 |
|---|---|---|---|
| QWK (L1 − E1) | **+0.030** (clara) | +0.007 (empate) | +0.001 (empate) |
| MAE macro (L1 − E1) | **−0.25** (clara) | **−0.21** (clara) | **−0.16** (clara) |

Para que la comparación sea justa, el valor esperado también se aplicó al encoder: xlmt da 0.932, 0.945 y 0.948 de QWK. Con eso, la QWK queda en **empate** en las tres semillas y la MAE macro sigue siendo **claramente mejor en el LLM en 2 de 3**.

## Conclusiones

1. **La rúbrica funciona.** Es la mejora más barata del LLM hasta ahora: +0.028 de QWK sin entrenar nada. Mejora sobre todo las clases intermedias (2★ de 31 % a 44 %, 3★ de 17 % a 29 %) y el grupo de otros idiomas.
2. **El valor esperado se adopta en los dos competidores.** Mejora la MAE macro del LLM en todas las variantes y también ayuda al encoder. Se cumple la condición registrada de aplicarlo a los dos o a ninguno.
3. **Pasa a L2 la variante p1 + valor esperado.** p1 y p2 empatan en QWK y en MAE macro, y p1 es más corto y barato, que es el criterio de desempate fijado antes de ver los resultados.
4. **El LLM vuelve a estar a la par del encoder en QWK y por delante en las clases intermedias.**
   - QWK: 0.946 frente a 0.934 ± 0.015; empate estadístico.
   - MAE macro: 0.55 frente a 0.76.
   - Coste: ~180 veces más lento (311 frente a 1.7 ms por reseña). La rúbrica duplica el tiempo por reseña frente a L0 porque el prompt es más largo.
5. **Debilidades que quedan:**
   - **4★ → 5★** sigue igual: 38 de 65.
   - **El LLM sigue rebajando 1★ a 2★:** 23 de 148. La rúbrica lo ha reducido poco.
   - Ninguno de los dos se arregla con instrucciones. Es justo lo que L2 (ejemplos reales del corpus) debería atacar.
6. **Cautela.** Se eligió entre 6 variantes mirando val, así que la cifra de 0.946 puede ser algo optimista. La medida definitiva será la de test, una sola vez, en la fase final.
