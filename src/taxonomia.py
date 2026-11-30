"""Taxonomía ABSA genérica (propuesta v0.1, pendiente de validar). Se reutiliza en anotación, Opus, encoder y LLM."""
ASPECTOS = {
    "atencion_trato":          "Amabilidad, simpatía, educación y trato del personal.",
    "profesionalidad":         "Conocimiento, asesoramiento y consejo del personal; resolución del problema.",
    "tiempo_espera":           "Colas, rapidez o lentitud del servicio.",
    "precio":                  "Precios, ofertas, descuentos, cobros.",
    "producto_disponibilidad": "Stock, variedad, falta de un producto, encargos.",
    "instalaciones_limpieza":  "Local, limpieza, orden, accesibilidad, ambiente.",
    "ubicacion_horario":       "Situación, aparcamiento, horarios, guardias.",
}
POLARIDADES = ["POS", "NEU", "NEG"]            # vacío = el aspecto no se menciona
COMPORTAMIENTOS = {
    "recomienda":         "El cliente recomienda explícitamente el negocio.",
    "volveria":           "Dice que volverá / seguirá siendo cliente (o que NO volverá).",
    "queja_explicita":    "Presenta una queja o reclamación concreta.",
    "menciona_empleado":  "Menciona a un empleado concreto (aparece como [EMPLEADO] o por su cargo).",
}
