"""LLM para estrellas: probabilidades de los dígitos 1-5 en una sola pasada, sin generar texto.

Se usa desde L1 en adelante (L2 añade ejemplos al prompt; L3 carga un adaptador QLoRA sobre el mismo modelo).
"""
from __future__ import annotations

import time

import numpy as np
import torch

DIGITOS = [str(d) for d in range(1, 6)]


def cargar_llm(model_id: str):
    """Modelo en 4 bits NF4 con cómputo en fp16 (la T4 no tiene bf16), repartido entre las GPU disponibles."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"                      # la última posición de cada fila es la que se puntúa
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    mod = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto").eval()
    return tok, mod


def ids_digitos(tok) -> list[int]:
    ids = [tok.encode(d, add_special_tokens=False) for d in DIGITOS]
    assert all(len(i) == 1 for i in ids), f"Algún dígito no es un único token: {ids}"
    return [i[0] for i in ids]


def construir_prompts(tok, textos, sistema: str, plantilla: str, max_chars: int = 1500, ejemplos=None) -> list[str]:
    """`plantilla` lleva {texto} y, en L2, {ejemplos} (un bloque por reseña, en la lista `ejemplos`). Se sustituyen en
    una sola pasada con re.sub (no format): ni las llaves de una reseña ni un "{texto}" escrito dentro de un ejemplo
    se interpretan como marcadores."""
    import re

    prompts = []
    for i, t in enumerate(textos):
        valores = {"texto": str(t)[:max_chars], "ejemplos": "" if ejemplos is None else ejemplos[i]}
        contenido = re.sub(r"\{(texto|ejemplos)\}", lambda m: valores[m.group(1)], plantilla)
        msgs = [{"role": "system", "content": sistema},
                {"role": "user", "content": contenido}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return prompts


def ultimos_logits(mod, b):
    """Solo los logits de la última posición: calcularlos para todas (vocabulario de ~150k) gasta GB con textos largos."""
    try:
        return mod(**b, logits_to_keep=1).logits[:, -1, :]
    except TypeError:                              # versiones de transformers sin logits_to_keep
        return mod(**b).logits[:, -1, :]


@torch.no_grad()
def probs_digitos(tok, mod, prompts, batch: int = 16, nombre: str = "", log=print):
    """Probabilidades (n×5) de los dígitos 1-5 tras cada prompt, renormalizadas entre esos 5, y latencia en ms/reseña.
    Lotes de más largo a más corto (menos relleno; un fallo de memoria sale al principio) y lote a la mitad si falta."""
    ids = ids_digitos(tok)
    orden = np.argsort([-len(p) for p in prompts])
    probs = np.zeros((len(prompts), 5), dtype=np.float32)
    bs, i, n_lotes, t0 = batch, 0, 0, time.time()
    while i < len(orden):
        idx = orden[i:i + bs]
        oom = False
        try:
            b = tok([prompts[j] for j in idx], return_tensors="pt", padding=True).to(mod.device)
            logits = ultimos_logits(mod, b)[:, ids].float()
        except torch.cuda.OutOfMemoryError:
            oom = True                             # se libera fuera del except: dentro, la traza aún retiene los tensores
        if oom:
            b = None
            torch.cuda.empty_cache()
            if bs == 1:
                raise RuntimeError("sin memoria incluso con lote 1")
            bs = max(1, bs // 2)
            log(f"  [{nombre}] sin memoria: lote reducido a {bs}")
            continue
        probs[idx] = torch.softmax(logits, -1).cpu().numpy()
        i += len(idx)
        n_lotes += 1
        if n_lotes % 10 == 0 or i == len(orden):
            seg = time.time() - t0
            log(f"  [{nombre}] {i}/{len(orden)} reseñas | {seg / 60:.1f} min | quedan ~{seg / i * (len(orden) - i) / 60:.1f} min")
    return probs, (time.time() - t0) * 1000 / len(prompts)


def decodificar(probs: np.ndarray, modo: str = "argmax") -> np.ndarray:
    """argmax: la estrella más probable. esperado: Σ estrella × probabilidad, redondeado (aprovecha el orden de las
    estrellas: si duda entre 4 y 5, puede quedarse en el punto medio en vez de elegir uno al azar)."""
    if modo == "argmax":
        return probs.argmax(1) + 1
    if modo == "esperado":
        return np.clip(np.rint(probs @ np.arange(1, 6)), 1, 5).astype(int)
    raise ValueError(f"Decodificación desconocida: {modo}")
