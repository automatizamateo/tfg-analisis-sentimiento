# E2: pérdida ponderada y focal en el encoder (validación)

*23/12/2026. Notebook `02_encoder_estrellas` con `CONFIG = "e2_encoder_estrellas"`, commit `afd32fb`, Kaggle 2×T4,
~35 min (2,9 min por entrenamiento). Validación: 941 reseñas. Datos: `results/e2/`, `results/preds/E2_*` y
`*_e2.csv`, `reports/tablas/e2_resumen_decodificacion.csv`, `reports/tablas/e2_pareado_esperado.csv`.*

## Qué se probó

xlmt (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) ajustado 12 veces: 3 pérdidas × 4 semillas (42-45). Todo lo
demás es idéntico a E1 (3 épocas, lr 2e-5, lote 32, 128 tokens).

- **`ce`:** entropía cruzada normal, la de E1. Es la referencia.
- **`ce_pesos`:** cada clase pesa 1/√frecuencia.
- **`focal`:** γ = 2, con los mismos pesos.

## Reproducibilidad de E1

La `ce` de E2 repite E1 con las mismas semillas:

| Semilla | Misma estrella | QWK en E1 | QWK repetido |
|---|---|---|---|
| 42 | 98,8 % | 0,916 | 0,927 |
| 43 | 98,9 % | 0,939 | 0,936 |
| 44 | 99,9 % | 0,945 | 0,946 |

**Se reproduce casi exactamente pero no al 100 %.** Las operaciones de GPU no son deterministas, porque no se activó
`torch.use_deterministic_algorithms` para no ralentizar el entrenamiento. Bastan 11 reseñas distintas para mover la QWK
en 0,011. Esta variación entre ejecuciones con la misma semilla es menor que la que hay entre semillas (0,916-0,946),
pero confirma que **diferencias de ~0,01 en una sola ejecución no significan nada**. De ahí las 4 semillas y el
bootstrap pareado.

## Resultados (media de 4 semillas, todos)

| Pérdida | Decodificación | QWK (± sd) | MAE macro ↓ | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|---|---|---|
| ce | argmax | 0,933 ± 0,010 | 0,761 | 0,96 | **0,00** | 0,24 | 0,11 | 0,99 |
| **ce** | **esperado** | **0,941 ± 0,006** | 0,670 | 0,88 | 0,13 | 0,23 | 0,17 | 0,97 |
| ce_pesos | argmax | 0,931 ± 0,003 | 0,629 | 0,91 | 0,05 | 0,39 | 0,27 | 0,93 |
| ce_pesos | esperado | 0,933 ± 0,005 | 0,590 | 0,80 | 0,17 | 0,35 | 0,33 | 0,90 |
| focal | argmax | 0,928 ± 0,005 | 0,631 | 0,89 | 0,05 | 0,39 | 0,31 | 0,92 |
| focal | esperado | 0,919 ± 0,004 | **0,550** | 0,70 | **0,48** | 0,28 | **0,42** | 0,84 |
| *L1 (LLM, p1 + esperado)* | *esperado* | *0,946* | *0,554* | *0,79* | *0,44* | *0,29* | *0,23* | *0,96* |

## Comparaciones pareadas con valor esperado (bootstrap por farmacia, 2.000 réplicas, por semilla)

| | QWK | MAE macro |
|---|---|---|
| ce_pesos frente a ce | Peor con claridad en 2 de 4 semillas (−0,009 y −0,016); empate en 2 | **Mejor con claridad en 3 de 4** (−0,06 a −0,10) |
| focal frente a ce | **Peor con claridad en 4 de 4** (−0,017 a −0,025) | **Mejor con claridad en 4 de 4** (−0,09 a −0,15) |
| ce_pesos frente a focal | Mejor con claridad en 3 de 4 | Empate en 4 de 4 |
| ce frente a L1 | Empate en 4 de 4 | **L1 mejor con claridad en 4 de 4** |
| ce_pesos frente a L1 | L1 mejor con claridad en 2 de 4; empate en 2 | **Empate en 4 de 4** |
| focal frente a L1 | **L1 mejor con claridad en 4 de 4** | Empate en 4 de 4 |

Con argmax (`results/e2/e2_pareado.csv`) el patrón es el mismo: las dos pérdidas mejoran la MAE macro con claridad en
todas las semillas y la QWK se mueve dentro de ±0,01.

## Qué ha pasado

1. **Las pérdidas nuevas funcionan en lo que buscaban, pero no gratis.** Suben el acierto en 3★ (de 24 % a 39 %) y en
   4★ (de 11 % a 27-31 %) y bajan la MAE macro de 0,76 a 0,63. A cambio, el modelo duda más en los extremos: con
   ce_pesos y valor esperado, 57 reseñas de 5★ pasan a 4★, frente a 15 con ce (semilla 42). Como el 89 % de val son
   extremos, la QWK baja un poco.
2. **El 2★ sigue sin resolverse con argmax** (5 %): 108 ejemplos de train no bastan para que el modelo la elija como
   clase más probable. Con focal + valor esperado llega al 48 %, pero a costa de rebajar muchas 1★ (39 de 148 en la
   semilla 42) y 5★. Es un intercambio, no una mejora.
3. **El valor esperado da por sí solo buena parte de lo que se buscaba, sin perder QWK.** ce + valor esperado es el
   mejor encoder en QWK hasta ahora (0,941 ± 0,006, y con menos variación entre semillas) y baja la MAE macro de 0,76 a
   0,67.
4. **Frente al LLM:** ningún encoder iguala a L1 en las dos métricas a la vez. ce + valor esperado empata en QWK pero
   pierde en MAE macro. ce_pesos + valor esperado empata en MAE macro pero pierde algo de QWK. El LLM sigue siendo el
   más equilibrado; el encoder sigue siendo ~180 veces más rápido.
5. **Curvas:** con ce la QWK por época ya se aplana entre la 2.ª y la 3.ª (en E1 seguía subiendo); con las pérdidas
   ponderadas el máximo llega antes. Las 3 épocas no son una limitación importante aquí.

## Decisión

Se aplica el criterio fijado antes de L1: mejor QWK; si hay empate, mejor MAE macro; si sigue habiendo empate, la
opción más simple.

- **El encoder sigue con `ce` + valor esperado.** Tiene la mejor QWK (0,941) y ce_pesos es peor con claridad en 2 de 4
  semillas. focal queda descartada: es peor en QWK en las 4.
- **ce_pesos + valor esperado se conserva como alternativa en E3.** Es la única variante que empata con el LLM en MAE
  macro, y E3 se hace en local con los embeddings ya guardados, sin coste de GPU. La elección final del encoder se hará
  tras E3 con el mismo criterio.
