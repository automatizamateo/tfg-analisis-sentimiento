"""Datos sintéticos para las clases raras (E4). Tres formas de añadir reseñas de 2★-4★ a train, misma cantidad:

- `sobremuestreo`: copias al azar de reseñas reales de la clase (control: más peso, ningún texto nuevo).
- `embsmote`: sobremuestreo por recuperación (Inoshita, 2026): se interpola entre dos reseñas de la clase en el espacio
  de embeddings y se toma la reseña real de la clase más cercana al punto interpolado. Solo devuelve textos reales.
- `llm`: reseñas generadas por un LLM a partir de 10 reseñas reales de la clase (Pecher et al., 2026), filtradas
  (notebook 06). Aquí solo se leen.

Todo sale de train: validación y test no se tocan.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

COLUMNAS = ["id", "texto", "idioma", "estrellas"]


def sobremuestreo(train: pd.DataFrame, n_por_clase: dict, seed: int) -> pd.DataFrame:
    """n reseñas reales de cada clase, al azar con reemplazo."""
    rng = np.random.default_rng(seed)
    partes = []
    for clase, n in n_por_clase.items():
        pool = train[train.estrellas == int(clase)]
        partes.append(pool.iloc[rng.integers(0, len(pool), int(n))])
    return pd.concat(partes)[COLUMNAS].reset_index(drop=True)


def embsmote(train: pd.DataFrame, emb: np.ndarray, n_por_clase: dict, seed: int, k: int = 5) -> pd.DataFrame:
    """Inoshita (2026): ancla a al azar en la clase, vecino b al azar entre sus k más cercanos de la clase,
    z = a + λ(b − a) con λ ~ U(0, 1), y se devuelve la reseña real de la clase más cercana a z (coseno).
    `emb`: embeddings normalizados de train, en el mismo orden que `train`."""
    rng = np.random.default_rng(seed)
    partes = []
    for clase, n in n_por_clase.items():
        pos = np.flatnonzero(train.estrellas.values == int(clase))
        e = emb[pos]
        sim = e @ e.T
        np.fill_diagonal(sim, -np.inf)
        vecinos = np.argsort(-sim, axis=1)[:, :min(k, len(pos) - 1)]
        elegidos = []
        for _ in range(int(n)):
            a = rng.integers(len(pos))
            b = vecinos[a, rng.integers(vecinos.shape[1])]
            z = e[a] + rng.random() * (e[b] - e[a])
            elegidos.append(pos[int(np.argmax(e @ z))])
        partes.append(train.iloc[elegidos])
    return pd.concat(partes)[COLUMNAS].reset_index(drop=True)


def huella_tabla(d: pd.DataFrame) -> str:
    """Huella corta del contenido (para que la reanudación no mezcle conjuntos sintéticos distintos)."""
    h = hashlib.sha1("\n".join(d.id.astype(str) + "|" + d.estrellas.astype(str) + "|" + d.texto.astype(str)).encode())
    return h.hexdigest()[:10]


def preparar_aumentos(train: pd.DataFrame, aumentos: list, n_por_clase: dict, seed: int, sinteticas=None,
                      embedder: str = "intfloat/multilingual-e5-base", k: int = 5, log=print):
    """Devuelve ({aumento: filas a añadir a train}, info). La cantidad por clase es la misma en todos los aumentos:
    si el LLM no llegó a la pedida en alguna clase, los demás se recortan a lo que haya."""
    n = {int(c): int(v) for c, v in n_por_clase.items()}
    if "llm" in aumentos:
        assert sinteticas is not None, "Falta sinteticas_llm.parquet (salida del notebook 06): añádela como input."
        disp = sinteticas.estrellas.value_counts()
        n = {c: min(v, int(disp.get(c, 0))) for c, v in n.items()}
    extra, info = {}, {"n_por_clase": n}
    for a in aumentos:
        if a == "ninguno":
            extra[a] = train.iloc[:0][COLUMNAS]
        elif a == "sobremuestreo":
            extra[a] = sobremuestreo(train, n, seed)
        elif a == "embsmote":
            from src.retrieval.indice import embeber
            log(f"EmbSMOTE: embeddings de train con {embedder}")
            extra[a] = embsmote(train, embeber(train.texto.tolist(), model_id=embedder, log=log), n, seed, k)
        elif a == "llm":
            extra[a] = (pd.concat([sinteticas[sinteticas.estrellas == c].head(v) for c, v in n.items()])
                        [COLUMNAS].reset_index(drop=True))
        else:
            raise ValueError(f"Aumento desconocido: {a}")
        info[a] = {"n": len(extra[a]), "unicas": int(extra[a].id.nunique()), "huella": huella_tabla(extra[a])}
        log(f"  {a}: {len(extra[a])} filas ({info[a]['unicas']} distintas) {extra[a].estrellas.value_counts().sort_index().to_dict()}")
    return extra, info


# ---------- Generación con LLM (notebook 06) ----------

NOMBRES_IDIOMA = {"es": "español", "en": "inglés", "de": "alemán", "fr": "francés", "it": "italiano", "pt": "portugués"}

PLANTILLA_GENERAR = """Estas son reseñas reales de Google de farmacias, todas de {estrellas} estrella{s} (escala de 1 a 5):

{ejemplos}

Escribe {n} reseñas NUEVAS de farmacias que un cliente real pondría con {estrellas} estrella{s}.
- Escríbelas en {idioma}.
- Que sean distintas entre sí y de los ejemplos (otras situaciones, otras palabras), sin copiar frases.
- Con el tono y la forma de escribir de una reseña de Google real (pueden ser cortas e informales).
- Longitud: la mayoría entre {largo_min} y {largo_max} caracteres, como suelen ser las de {estrellas} estrella{s}.
- No inventes nombres propios de personas ni de farmacias.
Devuelve SOLO una lista numerada (1. ... 2. ...), una reseña por número, sin comentarios."""


def prompt_generar(ejemplos: list[str], estrellas: int, idioma: str, n: int, largo: tuple, max_chars: int = 400) -> str:
    """`largo`: (mín, máx) de caracteres que se piden; en el notebook 06, el rango intercuartílico de la clase en train
    (los LLM tienden a escribir más largo que las reseñas reales, un artefacto que perjudica según Inoshita, 2026)."""
    bloque = "\n".join(f"- {str(t)[:max_chars].strip()}".replace("\n", " ") for t in ejemplos)
    return PLANTILLA_GENERAR.format(ejemplos=bloque, estrellas=estrellas, s="" if estrellas == 1 else "s",
                                    idioma=NOMBRES_IDIOMA[idioma], n=n, largo_min=int(largo[0]), largo_max=int(largo[1]))


def parsear_lista(salida: str) -> list[str]:
    """Reseñas de una lista numerada ("1. texto", "2) texto"...); quita comillas sueltas."""
    partes = re.split(r"(?m)^\s*\d{1,2}[.)]\s+", salida)
    out = []
    for p in partes[1:]:
        t = re.sub(r"\s+", " ", p).strip().strip('"“”«»').strip()
        if t:
            out.append(t)
    return out


def normalizar(t: str) -> str:
    return re.sub(r"[^\w]+", " ", str(t).lower()).strip()
