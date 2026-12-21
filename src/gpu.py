"""Utilidades de GPU compartidas por los notebooks."""
from __future__ import annotations


def error_cuda_irrecuperable(e: BaseException) -> bool:
    """Tras un 'device-side assert' o un acceso ilegal, el contexto CUDA queda inutilizable: toda operación
    posterior falla con el mismo error. Seguir con el siguiente modelo no sirve; hay que reiniciar el kernel."""
    s = f"{type(e).__name__}: {e}"
    return "device-side assert" in s or "illegal memory access" in s


def limite_tokens(modelo, pedido: int) -> int:
    """Longitud máxima que admite el modelo, sin pasar de la pedida. RoBERTa/XLM-R reservan 2 posiciones
    (padding_idx + 1), así que RoBERTuito (130 posiciones) admite 128 tokens. Pasarse provoca un índice fuera de
    rango en la GPU que inutiliza la sesión."""
    c = modelo.config
    n = getattr(c, "max_position_embeddings", None)
    if not n:
        return pedido
    if c.model_type in ("roberta", "xlm-roberta", "camembert"):
        n -= 2
    return min(pedido, n)
