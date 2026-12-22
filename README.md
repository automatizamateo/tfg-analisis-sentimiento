# TFG: análisis de sentimiento de reseñas de negocios locales

Comparación 1 contra 1 entre un **encoder** (XLM-RoBERTa ajustado; el plan inicial era un compuesto RoBERTuito + XLM-R,
descartado en E1) y un **LLM local** (Qwen3.5-9B, 4 bits; elegido frente a Qwen3-8B en L0) sobre ~9.400 reseñas de Google de 305 farmacias de Canarias, en dos tareas:

1. **Estrellas** (1-5) a partir del texto. *En curso: ver `docs/estado_proyecto.md`.*
2. **ABSA**: aspectos, sentimiento y señales de negocio. *En espera de la taxonomía v1 y de los anotadores.*

Cada competidor se mejora por pasos (tal cual, prompt, RAG, fine-tuning, datos sintéticos) y se decide con métrica + coste + mantenimiento.

## Estructura

| Carpeta | Contenido |
|---|---|
| `src/data/` | limpieza, pseudonimización y split por farmacia |
| `src/encoder/`, `src/llm/`, `src/retrieval/` | competidores y base vectorial (FAISS) |
| `src/taxonomia.py` | taxonomía ABSA compartida |
| `notebooks/` | `00_preparacion` … `05_evaluacion` (Kaggle); llaman a `src/` |
| `prompts/` | prompts versionados |
| `configs/` | un YAML por experimento (semillas, hiperparámetros) |
| `results/runs.csv` | una fila por experimento, con el hash del commit |
| `reports/` | tablas y figuras para la memoria |
| `docs/` | plan experimental y registro de decisiones |
| `data/` | **no versionado** (ver `data/README.md`) |

## Reproducir la fase 0

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_md && python -m spacy download xx_ent_wiki_sm
python src/data/clean.py data/raw/fc_resenas_202610261028.json data/interim/clean.parquet
python src/data/pseudonimizar.py data/interim/clean.parquet data/interim/pseudo.parquet
python src/data/split.py data/interim/pseudo.parquet      # escribe data/processed/ y reports/split_report.md
```

Semilla 42. Resultado: 6.609 train / 941 val / 1.872 test, sin farmacias compartidas entre conjuntos.
