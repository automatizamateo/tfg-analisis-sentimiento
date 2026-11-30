# Cambios al plan experimental (30/11/2026)

Complementa a `plan_experimental.md`. Donde haya diferencias, manda este documento.

## 1. Se divide el trabajo en dos vías
- **Vía A, estrellas (ahora):** todo el proceso solo con estrellas como verdad de referencia. No necesita anotación manual. Incluye E0-E3 del encoder, L0-L4 del LLM, los datos sintéticos de 2★ y 3★, la evaluación y el análisis de coste.
- **Vía B, ABSA (en espera hasta la semana que viene):** taxonomía, anotación humana, validación de Opus y etiquetado completo.

## 2. Taxonomía en dos capas (sustituye a la v0.1 de 7 aspectos)
- **Capa cerrada (se evalúa en el 1 contra 1):** unas 10-12 categorías genéricas con jerarquía. Es la única que puede predecir el encoder.
- **Capa abierta (valor de negocio, evaluación blanda):** por cada aspecto, palabra clave libre, emoción, intención (abandono, recomienda, volverá), gravedad 0-3 y acción sugerida. Las palabras clave se agrupan con embeddings para descubrir temas nuevos y refinar la taxonomía.
- **Las categorías no se inventan:** se inducen con una extracción abierta de Opus sobre 300 reseñas de train, en una sola pasada (`prompts/extraccion_abierta_v1.md`).
- Huecos detectados en la v0.1: canal online, servicios adicionales (dermoanálisis, óptica), gestión administrativa (recetas, tickets), transparencia de precios y señales de abandono.

## 3. Anotación manual con al menos dos humanos
- Motivo: validar a Opus como verdad de referencia y medir el acuerdo entre humanos, que es el techo realista.
- Dos anotadores independientes sobre las mismas 50 reseñas (test), tras calibrar con 5 aparte. Alternativa más débil si no hay segunda persona: Gemini como segundo anotador, reportado como tal.
- Con 50 reseñas el intervalo del 95 % ronda ±11 puntos para un acierto de 0,80. Ampliar a 100 lo estrecha.
- El Excel de anotación con la taxonomía v0.1 queda **obsoleto**: se regenera con la v1.

## 4. Pendiente para la Vía B
1. Extracción abierta con Opus (300 reseñas de train) y agrupación de palabras clave.
2. Fijar la taxonomía v1 (capa cerrada y capa abierta).
3. Conseguir al menos un segundo anotador.
4. Regenerar el Excel, anotar de forma independiente y calcular acuerdos (humano-humano y humano-Opus).
5. Etiquetado completo con Opus (por ventanas, con un script que se puede retomar) y evaluación ABSA.
