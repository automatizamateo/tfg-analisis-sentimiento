# Métricas, prompts y decodificación

*Nota para la memoria. 23/12/2026. Prompts en `prompts/`; métricas implementadas en `src/metrics.py`.*

## QWK (métrica principal)

**Kappa ponderada cuadrática** (*Quadratic Weighted Kappa*, Cohen, 1968). Mide el acuerdo entre las estrellas reales y
las predichas teniendo en cuenta dos cosas:

1. **Cuánto se falla:** cada error pesa según el cuadrado de la distancia. Confundir 5★ con 4★ cuesta 1; con 3★, 4; con
   1★, 16. Es la métrica adecuada para una escala ordenada, donde no es lo mismo fallar por poco que por mucho.
2. **El azar:** descuenta el acuerdo que se obtendría prediciendo al azar con las mismas proporciones de clases. Por
   eso un modelo que diga siempre 5★ (que acertaría el 73 % de val) obtiene QWK ≈ 0.

Va de −1 a 1: 1 es acuerdo perfecto, 0 es lo mismo que el azar. Por encima de 0,8 se considera acuerdo muy alto.

**Su punto débil en este corpus:** como casi todo es 1★ o 5★, la QWK la dominan los extremos. Un modelo puede tener QWK
alta sin predecir nunca 2★ (le pasa al encoder de E1). Por eso se acompaña de la MAE macro.

## MAE macro (métrica secundaria)

**Error absoluto medio, en estrellas, promediado por clase.** Se calcula para cada estrella real por separado
(cuántas estrellas se desvía de media la predicción de las reseñas que son de verdad 2★, de las que son 3★, etc.) y se
hace la media de las cinco, todas con el mismo peso. Menos es mejor; 0 sería perfecto.

La MAE normal, sin "macro", la dominaría el 5★ (73 % de las reseñas). Con la macro, las 16 reseñas de 2★ de val pesan
lo mismo que las 688 de 5★, así que mide si el modelo funciona también en las clases raras (Baccianella et al., 2009).

## Los prompts de L1

- **p0 (el de L0):** pregunta directamente cuántas estrellas puso el cliente. El LLM aplica su propia idea de la escala.
- **p1, rúbrica:** la misma pregunta más una descripción de cada estrella (1 = queja grave o "no volveré"; 2 =
  predominan las quejas; 3 = mixta o tibia; 4 = positiva con algún pero; 5 = elogia o recomienda sin reservas). Una
  rúbrica es una guía de corrección: da al modelo el mismo criterio que daríamos a un anotador humano.
- **p2, rúbrica con reglas:** la rúbrica más cuatro reglas para casos difíciles: juzgar la experiencia global y no
  palabras sueltas; si elogia al personal pero se queja del servicio, pesa más la queja; en reseñas muy breves, decidir
  por la intensidad de las palabras; la ironía se puntúa por lo que el cliente quiere decir.

## Decodificación: argmax y valor esperado

El LLM no genera texto: se lee, en una sola pasada, la probabilidad que asigna a cada dígito del 1 al 5 como respuesta.
Por ejemplo, para una reseña: 1★ 2 %, 2★ 3 %, 3★ 10 %, 4★ 45 %, 5★ 40 %.

- **argmax:** se elige la estrella más probable → 4★. Ignora que 5★ estaba casi igual de cerca.
- **Valor esperado:** se hace la media de las estrellas ponderada por su probabilidad y se redondea:
  1·0,02 + 2·0,03 + 3·0,10 + 4·0,45 + 5·0,40 = 4,18 → 4★. Usa toda la distribución: cuando el modelo duda entre dos
  estrellas, la predicción cae entre ellas, y cuando duda entre extremos opuestos, cae en el medio en vez de
  arriesgarse al extremo equivocado. Por eso reduce los errores grandes y baja la MAE macro.

El encoder también da probabilidades de las cinco clases, así que las dos formas se aplican igual a los dos
competidores.

## Referencias

- Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit.
  *Psychological Bulletin*, 70(4), 213-220.
- Baccianella, S., Esuli, A. y Sebastiani, F. (2009). Evaluation Measures for Ordinal Regression. *ISDA 2009*, 283-287.
