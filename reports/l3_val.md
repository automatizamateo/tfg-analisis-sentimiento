# L3 — QLoRA de Qwen3.5-9B (estrellas, validación)

Notebook `05_llm_qlora_estrellas.ipynb`, `FASE = "completo"`, commit `621aed1`, 2×T4 en Kaggle. Test sin tocar.

**Configuración** (fijada tras la viabilidad, ver `results/l3/l3_viabilidad.json`):
- Qwen3.5-9B en 4 bits (NF4), congelado; LoRA r = 16, α = 32, dropout 0,05 en todas las capas lineales.
- Mismo prompt que L1 (rúbrica p1). Pérdida = entropía cruzada sobre los 5 dígitos en la última posición.
- 2.000 reseñas de train (estratificadas por estrellas), 2 épocas, lote efectivo 16, lr 1e-4.
- Semillas 42 y 43; 97 min de entrenamiento por semilla.

## Resultado (val, 941 reseñas)

| Variante | QWK | MAE macro | ms/reseña |
|---|---|---|---|
| **L1** (rúbrica p1 + valor esperado, referencia) | **0,946** | **0,554** | 311 |
| L3 s42 valor esperado | 0,946 | 0,644 | 345 |
| L3 s43 valor esperado | 0,941 | 0,732 | 344 |
| L3 s42 argmax | 0,934 | 0,741 | 345 |
| L3 s43 argmax | 0,938 | 0,779 | 344 |

Pareado por farmacia frente a L1 (valor esperado):

| Semilla | Diferencia en QWK | Diferencia en MAE macro (positivo = peor) |
|---|---|---|
| s42 | −0,000 [−0,010; 0,013] | +0,091 [0,020; 0,166] |
| s43 | −0,006 [−0,017; 0,006] | +0,178 [0,118; 0,258] |

- **QWK:** empata en las dos semillas.
- **MAE macro:** **claramente peor** en las dos semillas.
- **Por idioma:** "otros" empeora más (QWK −0,016 / −0,024; MAE macro +0,17 / +0,30).

## Acierto por clase

| | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| L1 (esperado) | 0,79 | 0,44 | 0,29 | 0,23 | 0,96 |
| L3 s42 esperado | 0,91 | 0,38 | 0,12 | 0,17 | 0,99 |
| L3 s43 esperado | 0,91 | 0,19 | 0,12 | 0,18 | 0,99 |
| L3 s43 argmax | 0,96 | 0,00 | 0,21 | 0,14 | 0,99 |
| *Encoder xlmt ce argmax (E2)* | *0,96* | *0,00* | *0,24* | *0,11* | *0,99* |

## Lectura

1. **Ajustar el LLM lo convierte en el encoder.**
   - Las clases mayoritarias (1★, 5★) suben y las intermedias (2★-4★) bajan.
   - Con argmax, el perfil por clase es casi idéntico al de xlmt ajustado con `ce`, incluido no acertar ninguna 2★.
   - L3 coincide más con el encoder (92,7 % de predicciones iguales) que con L1 (92,3 % / 91,0 %), y L1 y el encoder solo coinciden en el 89,7 %.
   - Con entropía cruzada sin pesos y un 73 % de 5★, lo que se aprende de 2.000 reseñas es sobre todo la distribución del corpus. La ventaja del LLM (su criterio previo sobre las clases intermedias) se pierde.
2. **No es falta de entrenamiento.**
   - La 2.ª época sube la QWK (s42 0,938 → 0,946; s43 0,936 → 0,941), pero no mejora la MAE macro (s43 0,680 → 0,732).
   - Más épocas o más reseñas reforzarían la misma tendencia.
3. **Las semillas varían mucho en las clases pequeñas.** La 2★ va de 0,38 a 0,19; son 16 reseñas en val.
4. **Coste.**
   - Entrenamiento: ~1,6 h de GPU por semilla.
   - Inferencia: algo más lenta que L1 (345 frente a 311 ms, por los adaptadores sin fusionar).
   - No aporta nada a cambio.

## Decisión

- **L3 no se adopta. El LLM sigue siendo L1.**
- No se lanzan las semillas 44-45: con dos semillas claramente peores en MAE macro, otras dos no cambian la conclusión.
- L4 (QLoRA + RAG) estaba condicionado a que L3 funcionara, así que no se hace.
- Junto con E3 y L2, confirma que el límite está en la escasez de 2★-4★ y no en el método. Eso motiva los sintéticos (E4/L5).

Archivos: `results/l3/` (métricas, curvas, pareado, acierto por clase); predicciones `results/preds/L3_*`; adaptador de s42 en `models/l3/` (no versionado, 173 MB).
