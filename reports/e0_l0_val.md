# E0 y L0 en validación completa: líneas base de estrellas (21/12/2026)

Modelos **sin ajustar** con nuestras reseñas, evaluados en las **941 reseñas de validación** (34 farmacias; 760 en
español y 181 en otros idiomas). Kaggle, 2× T4, notebook `01_baselines_estrellas`, commit `38bc983`. Predicciones en
`results/preds/`, filas en `results/runs.csv`. Tablas completas en `reports/tablas/e0_l0_*.csv`; se regeneran con
`src/informe_estrellas.py`.

- **E0, encoders tal cual:** robertuito (español) y xlmt (multilingüe) dan negativo/neutro/positivo, que se traduce a
  1/3/5★, así que **no pueden predecir 2★ ni 4★**. nlptown (multilingüe) predice 1-5★ directamente.
- **L0, LLM zero-shot en 4 bits:** una sola pasada; se elige el dígito 1-5 con más probabilidad, sin generar texto.

Intervalos al 95 % por bootstrap **por farmacia** (1.000 remuestreos por fila; 2.000 en las comparaciones pareadas).

*Incidencia:* la primera ejecución completa falló porque la configuración truncaba a 256 tokens y RoBERTuito solo
admite 128. Hay 22 reseñas de val más largas, y el error de índice en la GPU dejó la sesión inservible para el resto de
modelos. La prueba rápida de 100 reseñas no lo detectó porque no tenía reseñas largas. Se corrigió en `585759f` (cada
modelo trunca a su máximo y la prueba rápida incluye las reseñas más largas) y se repitió.

## 1. Resultados

| Modelo | QWK todas [IC 95 %] | QWK es | QWK otros | MAE macro | F1 macro 5 cl. | acc ±1 | ms/reseña |
|---|---|---|---|---|---|---|---|
| robertuito (E0) | 0,828 [0,785, 0,858] | 0,871 | 0,626 | 0,843 | 0,362 | 0,859 | 2,7 |
| xlmt (E0) | 0,857 [0,817, 0,882] | 0,877 | 0,770 | 0,861 | 0,375 | 0,905 | 2,6 |
| nlptown (E0) | 0,863 [0,830, 0,895] | 0,889 | 0,741 | 0,722 | **0,496** | 0,950 | 2,3 |
| Qwen3-8B (L0) | 0,876 [0,839, 0,902] | 0,895 | 0,794 | **0,666** | 0,470 | 0,911 | 150 |
| **Qwen3.5-9B (L0)** | **0,918** [0,891, 0,943] | **0,930** | **0,868** | 0,698 | 0,465 | **0,967** | 183 |

MAE macro: menos es mejor. Es el error medio calculado por clase, así que cada estrella pesa lo mismo aunque haya
pocas reseñas.

## 2. Comparaciones pareadas (QWK, mismas reseñas)

| A frente a B | Grupo | Diferencia A − B | IC 95 % | ¿Clara? |
|---|---|---|---|---|
| Qwen3.5-9B − Qwen3-8B | todas | +0,043 | [0,017, 0,081] | **Sí**, gana Qwen3.5 |
| | es / otros | +0,035 / +0,074 | [0,005, 0,079] / [0,002, 0,152] | **Sí** en ambos |
| Qwen3.5-9B − nlptown | todas | +0,055 | [0,021, 0,094] | **Sí**, gana Qwen3.5 |
| | es / otros | +0,041 / +0,127 | [0,017, 0,068] / [−0,005, 0,226] | Sí / casi |
| Qwen3-8B − nlptown | todas | +0,012 | [−0,031, 0,046] | No: empate |
| robertuito − xlmt | **es** | −0,006 | [−0,041, 0,038] | No: empate |
| robertuito − xlmt | otros | −0,145 | [−0,269, −0,073] | **Sí**, gana xlmt |
| nlptown − xlmt | todas | +0,006 | [−0,038, 0,060] | No: empate |

En MAE macro y F1 macro a 5 clases ninguna comparación entre los LLM y nlptown es clara: los intervalos son muy
anchos porque en val solo hay 16 reseñas de 2★ y 24 de 3★. nlptown sí supera claramente a xlmt en esas dos métricas
(F1 +0,12), lo esperable: xlmt no puede predecir 2★ ni 4★.

## 3. Acierto por clase (todas las reseñas)

| Estrella real (n) | robertuito | xlmt | nlptown | Qwen3-8B | Qwen3.5-9B |
|---|---|---|---|---|---|
| 1★ (148) | 0,84 | **0,91** | 0,73 | 0,90 | 0,75 |
| 2★ (16) | 0 | 0 | 0,19 | 0,25 | **0,31** |
| 3★ (24) | 0,33 | 0,25 | **0,46** | 0,42 | 0,17 |
| 4★ (65) | 0 | 0 | **0,29** | 0,15 | 0,17 |
| 5★ (688) | 0,87 | 0,93 | 0,89 | 0,85 | **0,97** |

Matriz de confusión de Qwen3.5-9B (filas: real; columnas: predicha):

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **1★** | 111 | 26 | 8 | 1 | 2 |
| **2★** | 4 | 5 | 4 | 1 | 2 |
| **3★** | 3 | 7 | 4 | 8 | 2 |
| **4★** | 6 | 2 | 3 | 11 | 43 |
| **5★** | 2 | 0 | 2 | 19 | 665 |

Errores graves (3 o más estrellas de diferencia): robertuito 15, xlmt 22, nlptown 29, Qwen3-8B 12, Qwen3.5-9B 13.
Reseñas de 5★ predichas como 1★: 8, 13, 6, 2 y 2 respectivamente.

## 4. Conclusiones

1. **Qwen3.5-9B es el LLM que sigue a L1-L4.** Supera a Qwen3-8B con claridad en todas las reseñas, en español y en
   otros idiomas (+0,043 de QWK), a cambio de un 22 % más de latencia (183 frente a 150 ms por reseña). El ID
   `Qwen/Qwen3.5-9B`, que estaba sin verificar, funciona en 4 bits en una T4.
2. **Sin ajustar, el LLM ya supera al mejor encoder** (+0,055 de QWK frente a nlptown, intervalo claro). La ventaja
   viene de acertar mejor las clases grandes y de cometer menos errores graves, **no de las clases raras**: en MAE macro
   y F1 a 5 clases no hay diferencia clara.
3. **Las clases intermedias son el problema de todos.** Ningún modelo pasa del 46 % en 3★ ni del 31 % en 2★, y el 4★
   se confunde sobre todo con 5★ (Qwen3.5 manda 43 de 65 a 5★). Qwen3.5 además "suaviza" el 1★: predice 2★ en 26 de 148.
   Es lo que deben atacar E2 (pérdida ponderada), L1 (prompt con una descripción de cada estrella) y los datos sintéticos.
4. **E0 no apoya todavía el encoder compuesto.** RoBERTuito no supera a xlmt en español (empate, −0,006) y es claramente
   peor en otros idiomas (en alemán acierta el 8 %). Pero E0 compara modelos sin ajustar y con salidas de 3 clases: la
   prueba que decide es **E1** (compuesto ajustado frente a modelo único ajustado). Si en E1 RoBERTuito tampoco aporta en
   español, el encoder final será un multilingüe único, que además es más simple de mantener.
5. **Coste:** los encoders tardan ~2,5 ms por reseña y los LLM 150-183 ms, **entre 55 y 80 veces más**. Con la misma GPU,
   eso es lo que habrá que poner frente a la diferencia de calidad al final.
6. **Mejora casi gratuita para L1:** usar el **valor esperado** de las probabilidades (Σ estrella × probabilidad,
   redondeado) en vez de la estrella más probable sube la QWK de Qwen3.5-9B de 0,918 a 0,927 (y de Qwen3-8B de 0,876 a
   0,884). Se ha observado en val, así que en L1 se trata como una opción más a evaluar, no como un resultado.

## 5. Limitaciones

- Con 16 reseñas de 2★ y 24 de 3★ en val, las métricas por clase y las macro tienen intervalos muy anchos. Las
  conclusiones se apoyan sobre todo en la QWK.
- "Otros idiomas" mezcla 17 idiomas (88 en inglés, 29 en italiano, 24 en alemán, 10 en francés y una cola de reseñas
  sueltas). Por idioma solo se puede mirar inglés, italiano y alemán, y con cautela.
- El coste en euros (`coste_eur_1k`) está a 0 porque es GPU gratuita de Kaggle. Para la comparación final se calculará
  con un precio de referencia por hora de GPU.
