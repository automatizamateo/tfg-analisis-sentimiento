# Épocas y semillas en el fine-tuning de los encoders (E1-E2)

*Nota para la memoria. 21/12/2026. Configuración en `configs/e1_encoder_estrellas.yaml`.*

## Qué es el entrenamiento de E1

Fine-tuning **completo y supervisado**: se parte de un modelo ya entrenado (idioma + sentimiento), se sustituye su capa
final por una de 5 salidas (1-5★) y se sigue entrenando con las reseñas de train y sus estrellas. En cada lote de 32
reseñas el modelo da 5 probabilidades, se mide el error frente a la estrella real (entropía cruzada) y se ajustan
**todos** sus pesos un poco en la dirección que lo reduce.

## Época

Una **época** es una pasada completa por todo el conjunto de entrenamiento. Con 6.609 reseñas y lotes de 32 son unos
207 pasos por época; con 3 épocas, el modelo ve cada reseña 3 veces, en un orden distinto cada vez.

**Por qué 3:**
- Para el fine-tuning de BERT se recomiendan **2, 3 o 4 épocas** (Devlin et al., 2019, apéndice A.3), y es la práctica
  habitual con RoBERTa y XLM-R.
- Con pocas épocas el modelo aprende poco (subajuste), sobre todo de las clases raras: en train solo hay 108 reseñas de
  2★ y 163 de 3★. Con muchas memoriza train y empeora con reseñas nuevas (sobreajuste).
- Se eligió **3**, el centro del rango, por **cuota de GPU** (Kaggle, ~30 h/semana): 4 épocas costarían un 33 % más en
  cada modelo y semilla, y E2 y E4 repiten el mismo entrenamiento.
- **Limitación a citar:** Mosbach et al. (2021) muestran que, con pocos datos, entrenar más pasos hace el fine-tuning
  más estable. Por eso se guarda la curva de validación por época (`e1_curvas.csv`): si la QWK sigue subiendo en la 3.ª
  época, el modelo se habría beneficiado de más; si alcanza el máximo antes, 3 son suficientes.

**Por qué un número fijo y no "la mejor época en validación":** elegir la época que mejor sale en validación y medir
después en esa misma validación infla el resultado, porque se ha escogido justo la configuración a la que más
favorece el azar de ese conjunto. La curva por época se usa solo como diagnóstico.

## Semilla

La **semilla** es el número que inicializa el generador de números aleatorios. Fija las tres fuentes de azar del
entrenamiento:

1. **Los pesos iniciales de la capa nueva** de 5 salidas, que empiezan al azar. El resto del modelo parte siempre de los
   mismos pesos preentrenados; eso no depende de la semilla.
2. **El orden de las reseñas**: cómo se barajan y agrupan en lotes en cada época.
3. **El dropout**: en cada paso de entrenamiento (cada lote, no cada época) se "apagan" al azar algunas neuronas para que
   el modelo no dependa de unas pocas. Solo actúa al entrenar; al predecir está desactivado.

Con la misma semilla el entrenamiento es reproducible (se comprobó: mismas probabilidades en dos ejecuciones). Con otra
semilla, **mismos datos y misma configuración dan un modelo algo distinto**. Dodge et al. (2020) muestran que solo la
inicialización de la capa nueva y el orden de los datos ya producen diferencias notables entre ejecuciones del
fine-tuning, sobre todo con conjuntos pequeños.

**La semilla no es una forma de validar**, sino de **medir cuánto depende el resultado del azar del entrenamiento**. La
validación es medir en reseñas que el modelo no ha visto (val). Repetir con varias semillas responde a otra pregunta:
*si vuelvo a entrenar, ¿saldría lo mismo?*

**Por qué 3 semillas (42, 43, 44):**
- Con nuestros datos el azar pesa: en validación hay solo 16 reseñas de 2★ y 24 de 3★, y acertar unas pocas más o
  menos por suerte mueve bastante métricas como la F1 macro.
- Con una sola semilla no se puede distinguir una mejora real de una ejecución afortunada. Con 3 se informa **media ±
  desviación típica**, y una diferencia entre modelos mucho mayor que esa desviación es creíble.
- 3 es el mínimo habitual y un equilibrio con el coste: cada semilla multiplica el tiempo de GPU.
- Los valores 42, 43 y 44 son arbitrarios; lo importante es que estén fijados y publicados para poder repetirlo.

## Dos fuentes de incertidumbre distintas

| | Pregunta que responde | Cómo se mide |
|---|---|---|
| **Semillas** | ¿Y si vuelvo a entrenar? (azar del entrenamiento) | Media ± desviación entre las 3 semillas |
| **Bootstrap por farmacia** | ¿Y si hubieran tocado otras farmacias en validación? (azar de la muestra) | Intervalo de confianza del 95 % |

En la memoria conviene dar las dos: la desviación entre semillas y el intervalo del bootstrap. Para comparar el encoder
compuesto con el modelo único se usa el **bootstrap pareado** (mismas reseñas remuestreadas para los dos), por semilla.

## Referencias

- Devlin, J., Chang, M.-W., Lee, K. y Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding*. NAACL. https://arxiv.org/abs/1810.04805
- Dodge, J., Ilharco, G., Schwartz, R., Farhadi, A., Hajishirzi, H. y Smith, N. (2020). *Fine-Tuning Pretrained Language
  Models: Weight Initializations, Data Orders, and Early Stopping*. https://arxiv.org/abs/2002.06305
- Mosbach, M., Andriushchenko, M. y Klakow, D. (2021). *On the Stability of Fine-tuning BERT: Misconceptions,
  Explanations, and Strong Baselines*. ICLR. https://arxiv.org/abs/2006.04884
