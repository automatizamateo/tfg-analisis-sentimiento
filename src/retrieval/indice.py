"""Base vectorial para L2 (RAG): embeddings de un modelo neutral (no es ninguno de los competidores) y búsqueda exacta
por similitud del coseno. Solo se indexa train: val y test nunca entran en la base.

Modelo por defecto: intfloat/multilingual-e5-base (Wang et al., 2024), multilingüe, 278 M parámetros. Pide el prefijo
"query: " en tareas simétricas (comparar reseña con reseña).
"""
from __future__ import annotations

import numpy as np
import torch

E5_PREFIJO = "query: "


@torch.no_grad()
def embeber(textos, model_id: str = "intfloat/multilingual-e5-base", batch: int = 64, max_tokens: int = 256,
            device: str | None = None, prefijo: str = E5_PREFIJO, log=print) -> np.ndarray:
    """Embeddings normalizados (n × d, float32) con media de los tokens (mean pooling), como recomienda e5."""
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id).to(device).eval()
    if device == "cuda":
        mod = mod.half()
    textos = [prefijo + str(t) for t in textos]
    orden = np.argsort([-len(t) for t in textos])
    out = np.zeros((len(textos), mod.config.hidden_size), dtype=np.float32)
    for i in range(0, len(orden), batch):
        idx = orden[i:i + batch]
        b = tok([textos[j] for j in idx], padding=True, truncation=True, max_length=max_tokens,
                return_tensors="pt").to(device)
        h = mod(**b).last_hidden_state.float()
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out[idx] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        if (i // batch) % 20 == 0:
            log(f"  embeddings {min(i + batch, len(orden))}/{len(orden)}")
    del mod
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def buscar(consultas: np.ndarray, base: np.ndarray, k: int):
    """k vecinos más parecidos de `base` para cada consulta (búsqueda exacta, producto interno sobre vectores
    normalizados = coseno). Usa FAISS si está instalado; si no, numpy, con el mismo resultado."""
    try:
        import faiss
        indice = faiss.IndexFlatIP(base.shape[1])
        indice.add(np.ascontiguousarray(base, dtype=np.float32))
        sim, idx = indice.search(np.ascontiguousarray(consultas, dtype=np.float32), k)
        return idx, sim
    except ImportError:
        s = consultas @ base.T
        idx = np.argsort(-s, axis=1)[:, :k]
        return idx, np.take_along_axis(s, idx, axis=1)


def elegir_ejemplos(idx, sim, y_base, modo: str, n: int, por_clase: int = 2):
    """Para cada consulta, posiciones (en la base) de los ejemplos que irán en el prompt, del menos al más parecido
    (el más parecido queda justo antes de la reseña a puntuar).

    - "similares": los n más parecidos, con la distribución de estrellas que salga (la natural del corpus).
    - "equilibrados": los `por_clase` más parecidos de cada estrella (5 × por_clase ejemplos), para que el modelo vea
      siempre las cinco estrellas. Requiere que `idx` traiga suficientes candidatos.
    """
    elegidos = []
    for fila_idx, fila_sim in zip(idx, sim):
        if modo == "similares":
            sel = list(fila_idx[:n])
        elif modo == "equilibrados":
            sel, cuenta = [], {c: 0 for c in range(1, 6)}
            for j in fila_idx:
                c = int(y_base[j])
                if cuenta[c] < por_clase:
                    sel.append(j)
                    cuenta[c] += 1
                if len(sel) == 5 * por_clase:
                    break
        else:
            raise ValueError(f"Modo de ejemplos desconocido: {modo}")
        elegidos.append(sel[::-1])
    return elegidos


def formatear_ejemplos(textos, estrellas, max_chars: int = 400) -> str:
    """Bloque de texto con los ejemplos, uno por línea doble."""
    partes = []
    for t, e in zip(textos, estrellas):
        t = " ".join(str(t).split())
        if len(t) > max_chars:
            t = t[:max_chars].rsplit(" ", 1)[0] + "…"
        partes.append(f'Reseña: """{t}"""\nEstrellas: {int(e)}')
    return "\n\n".join(partes)
