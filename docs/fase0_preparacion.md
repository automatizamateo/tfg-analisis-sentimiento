# Fase 0: preparación de datos (30/11/2026)

## Pipeline (`src/data/`)
1. `clean.py`: carga el JSON, se queda con `TEXTO`, `ESTRELLAS`, `IDIOMA_ORIGEN`, `GOOGLE_PLACE_ID` y `FECHA_PUBLICACION`; normaliza espacios y deduplica por texto en minúsculas.
2. `pseudonimizar.py`: sustituye nombres de persona por `[EMPLEADO]`.
3. `split.py`: split 70/10/20 por farmacia, estratificado por estrellas x (español / resto), semilla 42.
4. `auditar_pseudo.py`: auditoría de nombres que quedan sin sustituir.

## Cifras
| Paso | Reseñas |
|---|---|
| Corpus original | 9.967 |
| Tras deduplicar textos (minúsculas) | 9.491 (-476) |
| Tras retirar casi-duplicados de train respecto a val/test | 9.422 (-69) |

- 136 grupos de textos duplicados; **60 con estrellas contradictorias** (p. ej. "Muy buena atención": 1★ ×1, 4★ ×3, 5★ ×31). Ruido de etiquetado que se cita como limitación de usar estrellas como verdad.
- Para cada texto duplicado se conserva la estrella más frecuente (en empate, la más baja).

| Split | Reseñas | Farmacias | ABSA (>=4 palabras) |
|---|---|---|---|
| train | 6.609 | 209 | 6.136 |
| val | 941 | 34 | 864 |
| test | 1.872 | 62 | 1.734 |

Estrellas e idiomas con el mismo porcentaje en los tres conjuntos (5★ ~73 %, 1★ ~16 %, 2★ ~1,7 %, 3★ ~2,5 %; español ~81 %). Soporte minoritario: 2★ = 108 / 16 / 31 y 3★ = 163 / 24 / 46 (train / val / test). Detalle en `reports/split_report.md`.

## Pseudonimización
- 862 reseñas (9,1 %) con 1.041 nombres sustituidos.
- NER de spaCy (`es_core_news_md` para es/ca/pt/gl, `xx_ent_wiki_sm` para el resto) + diccionario de nombres de pila (gender-guesser) con filtros de precisión: palabras comunes (>=3 apariciones en minúscula), nombres de negocio ("Farmacia X"), santos ("San Miguel"), adverbios y cadenas con símbolos o dígitos. En alemán y similares solo se aceptan nombres del diccionario.
- **Limitaciones:** <1 % de nombres sin sustituir (sobre todo islandés, rumano, ruso, alemán) y algunos falsos positivos en marcas y topónimos (Avene, Strepsils, Güimar) que no afectan al sentimiento.
- Primera versión descartada: la NER sola corrompía palabras con mayúscula inicial ("Amables", "Difficult").
