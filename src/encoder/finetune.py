"""E1-E2: fine-tuning de un encoder para estrellas (5 clases).

Bucle propio y corto (sin Trainer) para controlar la semilla, la pérdida (E2: ponderada o focal) y las salidas
(probabilidades y embeddings, que E3 reutiliza para el kNN). Las estrellas 1-5 se codifican como clases 0-4.
"""
from __future__ import annotations

import math
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.gpu import limite_tokens

N_CLASES = 5


def fijar_semilla(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preparar_textos(textos, preprocesar_tweet: bool = False) -> list[str]:
    """RoBERTuito se entrenó con el preprocesado de pysentimiento; el resto recibe el texto tal cual."""
    textos = [str(t) for t in textos]
    if not preprocesar_tweet:
        return textos
    try:
        from pysentimiento.preprocessing import preprocess_tweet
    except Exception:
        def preprocess_tweet(t, lang="es", **kw):
            t = re.sub(r"https?://\S+", "url", t)
            return re.sub(r"@\w+", "@usuario", t)
    return [preprocess_tweet(t, lang="es") for t in textos]


def pesos_clase(y, modo: str = "raiz") -> torch.Tensor:
    """Pesos inversos a la frecuencia (con raíz cuadrada por defecto, para no disparar las clases de 16 ejemplos).
    Normalizados para que la media ponderada por frecuencia sea 1 y la escala de la pérdida no cambie."""
    y = np.asarray(y)
    cuenta = np.bincount(y, minlength=N_CLASES).astype(float)
    cuenta[cuenta == 0] = 1.0
    w = 1.0 / np.sqrt(cuenta) if modo == "raiz" else 1.0 / cuenta
    w = w / (w * cuenta / cuenta.sum()).sum()
    return torch.tensor(w, dtype=torch.float32)


def perdida(logits, y, nombre: str = "ce", pesos=None, gamma: float = 2.0):
    """ce: entropía cruzada. ce_pesos: con pesos de clase. focal: focal loss (con pesos si se pasan)."""
    if nombre == "ce":
        return F.cross_entropy(logits, y)
    if nombre == "ce_pesos":
        return F.cross_entropy(logits, y, weight=pesos)
    if nombre == "focal":
        logp = F.log_softmax(logits, -1)
        logp_y = logp.gather(1, y[:, None]).squeeze(1)
        f = -((1 - logp_y.exp()) ** gamma) * logp_y
        if pesos is not None:
            f = f * pesos[y]
        return f.mean()
    raise ValueError(f"Pérdida desconocida: {nombre}")


def _cargador(tok, textos, y, batch, max_tokens, barajar, seed):
    idx = list(range(len(textos)))

    def collate(ii):
        b = tok([textos[i] for i in ii], padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
        if y is not None:
            b["labels"] = torch.tensor([y[i] for i in ii], dtype=torch.long)
        return b

    g = torch.Generator().manual_seed(seed)
    return DataLoader(idx, batch_size=batch, shuffle=barajar, collate_fn=collate, generator=g)


def cargar(model_id: str, device):
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=N_CLASES, ignore_mismatched_sizes=True,
        id2label={i: f"{i + 1}★" for i in range(N_CLASES)}, label2id={f"{i + 1}★": i for i in range(N_CLASES)})
    return tok, mod.to(device)


def entrenar(model_id, textos, estrellas, cfg, seed, device="cuda", eval_textos=None, eval_estrellas=None, log=print):
    """Entrena con épocas fijas (sin elegir época con val, para no sobreajustar a val).
    Si se pasan textos de evaluación, mide la QWK al final de cada época solo como curva de diagnóstico.
    Devuelve (tokenizer, modelo, historia)."""
    from src.metrics import qwk

    fijar_semilla(seed)
    tok, mod = cargar(model_id, device)
    y = [int(e) - 1 for e in estrellas]
    dl = _cargador(tok, textos, y, cfg["batch"], limite_tokens(mod, cfg["max_tokens"]), True, seed)
    opt = torch.optim.AdamW(mod.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01))
    total = len(dl) * cfg["epocas"]
    sch = get_linear_schedule_with_warmup(opt, math.ceil(cfg.get("warmup", 0.1) * total), total)
    usar_fp16 = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=usar_fp16)
    nombre = cfg.get("perdida", "ce")
    pesos = pesos_clase(y, cfg.get("modo_pesos", "raiz")).to(device) if nombre != "ce" and cfg.get("con_pesos", True) else None
    historia = []
    for ep in range(cfg["epocas"]):
        mod.train()
        t0, suma, n = time.time(), 0.0, 0
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            etiquetas = b.pop("labels")
            with torch.autocast(device_type="cuda" if usar_fp16 else "cpu", dtype=torch.float16, enabled=usar_fp16):
                logits = mod(**b).logits
            l = perdida(logits.float(), etiquetas, nombre, pesos, cfg.get("gamma_focal", 2.0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            suma += l.item() * len(etiquetas)
            n += len(etiquetas)
        h = {"epoca": ep + 1, "perdida": suma / n, "seg": round(time.time() - t0, 1)}
        if eval_textos is not None:
            p, _, _ = predecir(tok, mod, eval_textos, cfg, device)
            h["qwk_eval"] = qwk(np.asarray(eval_estrellas), p)
        historia.append(h)
        log(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()))
    return tok, mod, historia


@torch.no_grad()
def predecir(tok, mod, textos, cfg, device="cuda", embeddings=False):
    """Devuelve (estrellas 1-5, probabilidades n×5, embeddings n×d o None). El embedding es el del primer token
    (<s>/[CLS]) de la última capa, que es lo que lee la cabeza de clasificación."""
    mod.eval()
    usar_fp16 = str(device).startswith("cuda")
    probs, embs = [], []
    for b in _cargador(tok, textos, None, cfg.get("batch_pred", 64), limite_tokens(mod, cfg["max_tokens"]), False, 0):
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type="cuda" if usar_fp16 else "cpu", dtype=torch.float16, enabled=usar_fp16):
            out = mod(**b, output_hidden_states=embeddings)
        probs.append(torch.softmax(out.logits.float(), -1).cpu().numpy())
        if embeddings:
            embs.append(out.hidden_states[-1][:, 0].float().cpu().numpy())
    probs = np.vstack(probs)
    return probs.argmax(1) + 1, probs, (np.vstack(embs) if embeddings else None)
