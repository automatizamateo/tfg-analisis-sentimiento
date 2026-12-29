"""L3: QLoRA sobre Qwen3.5-9B para predecir estrellas (Dettmers et al., 2023; Hu et al., 2021).

El modelo base se carga en 4 bits NF4 y se congela; solo se entrenan matrices LoRA añadidas a sus capas lineales.
La tarea es exactamente la de L1: el mismo prompt (rúbrica p1) y la respuesta es un dígito. La pérdida es la entropía
cruzada entre la estrella real y los logits de los 5 dígitos en la última posición, renormalizados entre esos 5. Es
lo mismo que se lee al puntuar (`probs_digitos`), así que entrenamiento e inferencia miden lo mismo.
"""
from __future__ import annotations

import math
import os
import random
import time

import numpy as np
import torch

from src.llm.puntuar import ids_digitos, ultimos_logits


def fijar_semilla(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def modulos_lineales(mod) -> list[str]:
    """Nombres (último componente) de las capas lineales del modelo de lenguaje a las que se añade LoRA. Se excluyen
    la cabeza de salida y cualquier torre de visión, si el modelo la trae."""
    nombres = set()
    for nombre, m in mod.named_modules():
        tipo = type(m).__name__
        if tipo not in ("Linear", "Linear4bit", "Linear8bitLt"):
            continue
        if "lm_head" in nombre or "visual" in nombre or "vision" in nombre:
            continue
        nombres.add(nombre.split(".")[-1])
    return sorted(nombres)


def cargar_base(model_id: str, cuantizar: bool = True):
    """Modelo base congelado: 4 bits NF4 con cómputo en fp16 (la T4 no tiene bf16), repartido entre las GPU, con
    gradient checkpointing (recalcula activaciones en el paso hacia atrás: menos memoria a cambio de ~30 % más tiempo).
    Se carga una sola vez; cada semilla le añade y le quita sus propios adaptadores."""
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if cuantizar:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        mod = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto",
                                                   torch_dtype=torch.float16)
        mod = prepare_model_for_kbit_training(mod, use_gradient_checkpointing=True,
                                              gradient_checkpointing_kwargs={"use_reentrant": False})
    else:                                           # solo para pruebas en CPU con un modelo pequeño
        mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        mod.enable_input_require_grads()
    mod.config.use_cache = False
    return tok, mod


def poner_lora(base, lora: dict, seed: int, log=print):
    """Añade adaptadores LoRA nuevos (inicialización según la semilla) a las capas lineales del modelo de lenguaje."""
    from peft import LoraConfig, get_peft_model

    fijar_semilla(seed)
    objetivos = modulos_lineales(base)
    cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], target_modules=objetivos,
                     bias="none", task_type="CAUSAL_LM")
    mod = get_peft_model(base, cfg)
    entrenables = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    log(f"LoRA r={lora['r']} en {objetivos}: {entrenables / 1e6:.1f} M parámetros entrenables")
    return mod


def quitar_lora(mod):
    """Devuelve el modelo base sin adaptadores, listo para la semilla siguiente."""
    return mod.unload()


def _dispositivo_entrada(mod):
    try:
        return mod.get_input_embeddings().weight.device
    except Exception:
        return next(mod.parameters()).device


def memoria_gpu() -> str:
    if not torch.cuda.is_available():
        return "sin GPU"
    return " | ".join(f"GPU{i} pico {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GB"
                      for i in range(torch.cuda.device_count()))


def entrenar(tok, mod, prompts, estrellas, cfg: dict, seed: int, max_pasos: int | None = None, ckpt_dir=None,
             al_acabar_epoca=None, log=print) -> list[dict]:
    """Entrena los adaptadores. Devuelve el historial (pérdida media cada `log_cada` pasos, tiempo, memoria).

    - Lote `batch` con acumulación `acumular` (lote efectivo = batch × acumular), AdamW sobre los parámetros LoRA,
      calentamiento lineal y caída lineal, fp16 con GradScaler.
    - El orden de los datos depende de la semilla y de la época, así que reanudar al inicio de una época es exacto.
    - Si se da `ckpt_dir`, al final de cada época guarda adaptador, optimizador, planificador y escalador; al empezar,
      si hay un punto de control, continúa desde la época siguiente.
    - `max_pasos` corta antes (prueba de viabilidad).
    """
    fijar_semilla(seed)
    ids = torch.tensor(ids_digitos(tok))
    y = torch.tensor(np.asarray(estrellas) - 1)
    n, bs, acum, epocas = len(prompts), cfg["batch"], cfg["acumular"], cfg["epocas"]
    pasos_epoca = math.ceil(n / (bs * acum))
    total = pasos_epoca * epocas if max_pasos is None else min(max_pasos, pasos_epoca * epocas)
    params = [p for p in mod.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    calentar = max(1, int(cfg.get("warmup", 0.05) * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / calentar if s < calentar else max(0.0, (total - s) / max(1, total - calentar)))
    usa_gpu = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=usa_gpu)
    dev = _dispositivo_entrada(mod)
    ep0, paso = 0, 0
    if ckpt_dir and os.path.exists(os.path.join(ckpt_dir, "estado_entrenamiento.pt")):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(os.path.join(ckpt_dir, "estado_entrenamiento.pt"), weights_only=False)
        set_peft_model_state_dict(mod, load_file(os.path.join(ckpt_dir, "adapter_model.safetensors")))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        ep0, paso = st["epoca"] + 1, st["paso"]
        log(f"  reanudo semilla {seed} desde el final de la época {ep0} (paso {paso})")
    hist, acumulada, n_acum, t0 = [], 0.0, 0, time.time()
    mod.train()
    if usa_gpu:
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    for ep in range(ep0, epocas):
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        orden = torch.randperm(n, generator=g).tolist()
        lotes = [orden[i:i + bs] for i in range(0, n, bs)]
        opt.zero_grad(set_to_none=True)
        for j, lote in enumerate(lotes):
            b = tok([prompts[k] for k in lote], return_tensors="pt", padding=True).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=usa_gpu):
                logits = ultimos_logits(mod, b)
            l5 = logits[:, ids.to(logits.device)].float()
            loss = torch.nn.functional.cross_entropy(l5, y[lote].to(l5.device)) / acum
            scaler.scale(loss).backward()
            acumulada += loss.item() * acum
            n_acum += 1
            if (j + 1) % acum == 0 or j + 1 == len(lotes):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.get("max_grad_norm", 1.0))
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                paso += 1
                if paso % cfg.get("log_cada", 10) == 0 or paso == total:
                    seg = time.time() - t0
                    h = {"epoca": ep + 1, "paso": paso, "perdida": acumulada / n_acum, "seg": seg,
                         "lr": sched.get_last_lr()[0], "memoria": memoria_gpu()}
                    hist.append(h)
                    log(f"  s{seed} época {ep + 1} paso {paso}/{total} | pérdida {h['perdida']:.3f} | "
                        f"{seg / 60:.1f} min | {h['memoria']}")
                    acumulada, n_acum = 0.0, 0
                if max_pasos is not None and paso >= max_pasos:
                    mod.eval()
                    return hist
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            mod.save_pretrained(ckpt_dir)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "epoca": ep, "paso": paso}, os.path.join(ckpt_dir, "estado_entrenamiento.pt"))
        if al_acabar_epoca:
            al_acabar_epoca(ep + 1)
            mod.train()
    mod.eval()
    return hist
