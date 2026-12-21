# E0 en prueba rápida (100 reseñas de validación), 21/12/2026

Ejecución en Kaggle (2× T4) del notebook `01_baselines_estrellas` con `SMOKE = True`, commit `42120b7`.
Muestra aleatoria de 100 reseñas de val (semilla 42): 25 farmacias, 79 en español y 21 en otros idiomas.
Estrellas: 1★ 15, 2★ 3, 3★ 5, 4★ 5, 5★ 72. Notebook con salidas: `reports/kaggle/01_baselines_smoke_2026-12-21.ipynb`.

L0 (Qwen3-8B y Qwen3.5-9B) no llegó a mostrar resultados. Qwen3-8B cargó y se pasó a Qwen3.5-9B, que
también empezó a cargar (el ID existe), pero la sesión se cortó antes de imprimir la tabla.

## Resultados

| Modelo | Grupo | n | QWK | IC 95 % (por farmacia) | MAE | MAE macro | F1 5 cl. | F1 3 cl. | acc | acc ±1 |
|---|---|---|---|---|---|---|---|---|---|---|
| robertuito | todos | 100 | 0,821 | [0,73, 0,88] | 0,420 | 0,760 | 0,372 | 0,620 | 0,760 | 0,840 |
| robertuito | es | 79 | 0,893 | [0,79, 0,96] | 0,253 | 0,669 | 0,423 | 0,710 | 0,848 | 0,924 |
| robertuito | otros | 21 | 0,464 | [-0,05, 0,67] | 1,048 | 1,083 | 0,228 | 0,364 | 0,429 | 0,524 |
| xlmt | todos | 100 | 0,793 | [0,62, 0,88] | 0,440 | 1,042 | 0,350 | 0,602 | 0,780 | 0,840 |
| xlmt | es | 79 | 0,855 | [0,72, 0,93] | 0,329 | 0,908 | 0,366 | 0,639 | 0,823 | 0,886 |
| xlmt | otros | 21 | 0,551 | [-0,21, 0,90] | 0,857 | 1,219 | 0,314 | 0,503 | 0,619 | 0,667 |
| nlptown | todos | 100 | 0,819 | [0,64, 0,92] | 0,330 | 0,634 | 0,532 | 0,820 | 0,800 | 0,940 |
| nlptown | es | 79 | 0,859 | [0,71, 0,95] | 0,278 | 0,539 | 0,525 | 0,853 | 0,810 | 0,962 |
| nlptown | otros | 21 | 0,680 | [-0,09, 0,96] | 0,524 | 0,875 | 0,437 | 0,553 | 0,762 | 0,857 |

robertuito y xlmt dan NEG/NEU/POS mapeado a 1/3/5★, lo que los penaliza en 2★ y 4★ (F1 a 5 clases y MAE).

## Qué indica (y qué no)

- **Tendencia coherente con el encoder compuesto:** robertuito es el mejor en español (QWK 0,89) y el peor
  en otros idiomas (0,46). Un modelo multilingüe (xlmt, nlptown) pierde menos fuera del español.
- **No basta para justificarlo.** En "otros" solo hay 21 reseñas: los IC van de valores negativos a 0,9 y se
  solapan por completo. Con 3 reseñas de 2★ y 5 de 3★, la F1 a 5 clases es casi aleatoria.
- **Qué falta para justificarlo:**
  1. *E0 sobre val completa* (941 reseñas: 760 es / 181 otros, 25 farmacias con reseñas en otros idiomas).
     Da una diferencia por idioma con IC útiles, aunque las clases 2★ y 3★ en "otros" siguen siendo
     muy pocas (5 y 5).
  2. *La prueba que decide es la de E1*: encoder compuesto ajustado (robertuito para es + multilingüe para
     el resto) frente al control de un XLM-R único ajustado, con bootstrap pareado por farmacia.
     E0 compara modelos sin ajustar y con salidas distintas (3 clases frente a 5), así que solo da indicios.
- **nlptown** es el más equilibrado sin ajustar (mejor F1, MAE macro y acc ±1) porque predice las 5 estrellas.
  Es candidato a cubrir los idiomas que no son español en el compuesto, junto a XLM-R.
