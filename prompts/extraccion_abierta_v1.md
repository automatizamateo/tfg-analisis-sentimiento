# Tarea: extracción ABIERTA de aspectos (exploratoria, UNA sola pasada)

Contexto: TFG sobre reseñas de Google de farmacias de Canarias (válido para cualquier negocio). Queremos descubrir
qué temas mencionan realmente los clientes, SIN taxonomía previa, para después fijar una taxonomía cerrada.

Entrada: `input_300.jsonl` (300 líneas con `id`, `idioma`, `texto`). No hay estrellas a propósito. Los nombres de
empleados aparecen como `[EMPLEADO]`. Lee el archivo completo y procesa las 300 reseñas en una sola pasada, sin iterar ni preguntar.

Salida: `output_300.jsonl`, una línea JSON por reseña, en el mismo orden, con exactamente estas claves:
{
  "id": "...",
  "aspectos": [
    {
      "termino": "aspecto en español, 1-4 palabras, lo más específico posible (p. ej. 'cola en caja', 'perros en el local')",
      "cita": "fragmento literal corto del texto que lo respalda",
      "sentimiento": "POS" | "NEU" | "NEG",
      "emocion": "una palabra libre (p. ej. enfado, decepción, gratitud, confianza, indiferencia, alivio...)",
      "categoria_sugerida": "etiqueta general libre de 1-3 palabras (la que tú elegirías sin lista previa)"
    }
  ],
  "intencion": "abandono" | "volvera" | "recomienda" | "no_recomienda" | "ninguna",
  "gravedad": 0 | 1 | 2 | 3,        // 0 = sin problema; 3 = problema serio (salud, trato humillante, pérdida del cliente)
  "accion_sugerida": "una frase corta para el negocio, o '' si no procede",
  "tema_atipico": true | false      // true si habla de algo que no es atención/precio/producto/tiempo/instalaciones/horario
}

Reglas:
- Solo aspectos que el texto menciona. No inventes. Una reseña puede tener 0 aspectos (p. ej. solo "Buena").
- Si hay idiomas distintos del español, escribe los campos en español pero deja `cita` en el idioma original.
- No uses ninguna lista cerrada de categorías: queremos ver qué surge.
- Al terminar, imprime un recuento de las 15 `categoria_sugerida` más frecuentes y una lista de los `tema_atipico` con su `termino`.
