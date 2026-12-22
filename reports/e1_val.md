# E1 en validación: fine-tuning de encoders para estrellas (22/12/2026)

Fine-tuning completo con train (entropía cruzada, 3 épocas fijas, lr 2·10⁻⁵, lotes de 32, 128 tokens) y evaluación en
las **941 reseñas de validación** (760 en español y 181 en otros idiomas). **3 semillas** (42, 43, 44): se da media ±
desviación. Kaggle, 2× T4, notebook `02_encoder_estrellas`, commit `7294057`. Sin fallos.

- **RoBERTuito** se entrena solo con el train en español (5.377 reseñas).
- **xlmt** (XLM-R) y **nlptown** (mBERT) se entrenan con todo train (6.609). Cada uno es a la vez el control de
  modelo único y la parte de otros idiomas del compuesto, así que compuesto y control solo difieren en el español.

Datos: `results/runs.csv`, `results/preds/E1_*`, `results/e1/` (métricas, resumen, comparación pareada, curvas).
Tablas extra en `reports/tablas/e1_*`. Pesos y embeddings de la semilla 42 en `models/e1/` (local, fuera de git) y en
la salida de la versión de Kaggle.

## 1. Resultados (QWK, media ± desviación entre semillas)

| Modelo | Todas | Español | Otros | MAE macro | F1 macro 5 cl. | acc ±1 | ms/reseña | Entrenar (min/semilla) |
|---|---|---|---|---|---|---|---|---|
| **xlmt ajustado (único)** | **0,934 ± 0,015** | **0,948 ± 0,016** | **0,871 ± 0,015** | 0,759 | 0,459 | 0,968 | 1,7 | 3,1 |
| Compuesto RoBERTuito + xlmt | 0,923 ± 0,004 | 0,935 ± 0,006 | 0,871 ± 0,015 | 0,837 | 0,447 | 0,958 | 1,8 | 4,9 |
| Compuesto RoBERTuito + nlptown | 0,898 ± 0,007 | 0,935 ± 0,006 | 0,719 ± 0,015 | 0,896 | 0,442 | 0,949 | 1,9 | 4,4 |
| nlptown ajustado (único) | 0,877 ± 0,004 | 0,909 ± 0,001 | 0,719 ± 0,015 | 0,824 | 0,476 | 0,949 | 1,9 | 2,6 |
| *Referencia: xlmt sin ajustar (E0)* | *0,857* | *0,877* | *0,770* | *0,861* | *0,375* | *0,905* | *2,6* | — |
| *Referencia: Qwen3.5-9B zero-shot (L0)* | *0,918* | *0,930* | *0,868* | *0,698* | *0,465* | *0,967* | *183* | — |

Por semilla, xlmt ajustado da 0,916 / 0,939 / 0,945. La semilla 42 es claramente la peor.

## 2. Comparaciones pareadas (QWK, mismas reseñas, bootstrap por farmacia)

| A frente a B | Semilla 42 | Semilla 43 | Semilla 44 |
|---|---|---|---|
| **Compuesto (RoBERTuito + xlmt) − xlmt único** | +0,007 [−0,010, 0,029] | **−0,019** [−0,037, −0,004] | **−0,019** [−0,029, −0,008] |
| xlmt ajustado (E1) − xlmt sin ajustar (E0) | **+0,060** [0,042, 0,081] | **+0,082** [0,059, 0,115] | **+0,089** [0,068, 0,121] |
| xlmt ajustado (E1) − Qwen3.5-9B (L0) | −0,002 [−0,043, 0,027] | +0,021 [−0,008, 0,048] | +0,027 [0,000, 0,051] |

## 3. Acierto por clase (media de las 3 semillas)

| Estrella real (n en val) | 1★ (148) | 2★ (16) | 3★ (24) | 4★ (65) | 5★ (688) |
|---|---|---|---|---|---|
| xlmt ajustado (E1) | **0,96** | **0,00** | 0,24 | 0,10 | **0,98** |
| Compuesto RoBERTuito + xlmt (E1) | 0,95 | 0,00 | 0,15 | 0,14 | 0,98 |
| nlptown ajustado (E1) | 0,86 | 0,10 | 0,25 | 0,12 | 0,98 |
| nlptown sin ajustar (E0) | 0,73 | 0,19 | **0,46** | **0,29** | 0,89 |
| Qwen3.5-9B (L0) | 0,75 | **0,31** | 0,17 | 0,17 | 0,97 |

xlmt ajustado **no predice 2★ nunca** en ninguna semilla (0 predicciones). En la semilla 43, 53 de las 65 reseñas de 4★
salen como 5★, y las 16 de 2★ se reparten entre 1★ (9), 3★ (3), 4★ (2) y 5★ (2).

## 4. Curvas por época (QWK en val, solo diagnóstico)

| Modelo | Semilla 42 | Semilla 43 | Semilla 44 |
|---|---|---|---|
| RoBERTuito (es) | 0,923 → 0,930 → **0,939** | 0,915 → 0,924 → **0,928** | 0,902 → 0,929 → **0,937** |
| xlmt | 0,915 → **0,922** → 0,916 | 0,879 → 0,930 → **0,939** | 0,908 → 0,936 → **0,945** |
| nlptown | **0,882** → 0,874 → 0,877 | 0,861 → **0,879** → 0,873 | 0,874 → 0,861 → **0,880** |

En 5 de las 6 curvas de RoBERTuito y xlmt la QWK sigue subiendo en la 3.ª época. nlptown se estanca desde la 1.ª.

## 5. Conclusiones

1. **Ajustar funciona.** xlmt mejora entre 0,06 y 0,09 de QWK respecto a E0, con claridad en las 3 semillas, tanto en
   español como en otros idiomas.
2. **El encoder compuesto no se justifica.** Con modelos ajustados, RoBERTuito no supera al multilingüe en español
   (0,935 frente a 0,948). El compuesto empata con el único en una semilla y es **claramente peor en las otras dos**
   (−0,019). Además cuesta más: dos modelos que entrenar, mantener y servir. **El competidor encoder pasa a ser xlmt
   ajustado, un único modelo multilingüe** (el que el plan llamaba "control").
3. **Encoder ajustado frente a LLM sin ajustar: empate técnico en QWK** (0,934 ± 0,015 frente a 0,918). Solo en una
   semilla la ventaja del encoder es clara. Pero el encoder tarda **~1,7 ms por reseña frente a 183 ms**, unas **105
   veces menos**, y se entrena en 3 minutos.
4. **El fine-tuning con entropía cruzada abandona las clases raras.** xlmt ajustado acierta casi todo en 1★ y 5★, pero
   nunca predice 2★ y solo acierta el 10 % de 4★. Por eso su MAE macro (0,76) es peor que la del LLM (0,70); en la
   semilla 42 la diferencia es clara. El LLM, sin entrenar, reparte mejor (2★: 31 %). **Es exactamente lo que debe
   corregir E2** (pérdida ponderada o focal).
5. **La semilla importa** (0,916 a 0,945 en xlmt): justifica haber usado 3 y no una (ver
   `docs/notas_memoria/epocas_y_semillas.md`). Los pesos guardados para E3 son los de la semilla 42, la peor; E3
   deberá compararse con E1 de esa misma semilla.
6. **3 épocas probablemente se quedan algo cortas** para xlmt y RoBERTuito (la curva sigue subiendo; Mosbach et al.,
   2021). Se mantienen las 3 en E2 para que la comparación E1 → E2 solo cambie la pérdida; se cita como limitación.
7. **El valor esperado también ayuda al encoder** (xlmt: 0,916 → 0,932, 0,939 → 0,945, 0,945 → 0,948), igual que al LLM
   en L0. Si se adopta, debe aplicarse a los dos competidores por igual.

## 6. Limitaciones

- 16 reseñas de 2★ y 24 de 3★ en val: el acierto por clase y las métricas macro tienen mucha incertidumbre.
- La comparación con el LLM es todavía desigual (encoder ajustado frente a LLM sin ajustar); la justa llegará con L3
  (QLoRA) y en test.
