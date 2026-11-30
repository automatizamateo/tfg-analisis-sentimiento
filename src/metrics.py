"""Métricas para la tarea de estrellas (ordinal 1-5) y utilidades estadísticas.

Principal: QWK. Secundarias: MAE, MAE macro (robusta al desbalance, Baccianella et al.), macro-F1 a 5 y a 3 clases,
accuracy y accuracy ±1. Los intervalos de confianza se calculan con bootstrap por CLÚSTER (farmacia), porque las
reseñas de una misma farmacia no son independientes entre sí.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

LABELS = [1, 2, 3, 4, 5]


def _arr(x) -> np.ndarray:
    return np.asarray(x).astype(int)


def to3(y) -> np.ndarray:
    """1-2★ -> 0 (NEG), 3★ -> 1 (NEU), 4-5★ -> 2 (POS)."""
    y = _arr(y)
    return np.where(y <= 2, 0, np.where(y == 3, 1, 2))


def qwk(y, p) -> float:
    y, p = _arr(y), _arr(p)
    if len(np.unique(y)) < 2 and len(np.unique(p)) < 2:
        return float("nan")
    return float(cohen_kappa_score(y, p, labels=LABELS, weights="quadratic"))


def mae(y, p) -> float:
    return float(np.mean(np.abs(_arr(y) - _arr(p))))


def mae_macro(y, p) -> float:
    """Media del MAE de cada clase presente en y: un sistema que predice siempre 5★ no puede salir bien parado."""
    y, p = _arr(y), _arr(p)
    return float(np.mean([np.mean(np.abs(y[y == c] - p[y == c])) for c in np.unique(y)]))


def f1_macro_5(y, p) -> float:
    return float(f1_score(_arr(y), _arr(p), labels=LABELS, average="macro", zero_division=0))


def f1_macro_3(y, p) -> float:
    return float(f1_score(to3(y), to3(p), labels=[0, 1, 2], average="macro", zero_division=0))


def acc(y, p) -> float:
    return float(np.mean(_arr(y) == _arr(p)))


def acc_pm1(y, p) -> float:
    return float(np.mean(np.abs(_arr(y) - _arr(p)) <= 1))


METRICAS = {"qwk": qwk, "mae": mae, "mae_macro": mae_macro, "f1_macro_5": f1_macro_5,
            "f1_macro_3": f1_macro_3, "acc": acc, "acc_pm1": acc_pm1}


def all_metrics(y, p) -> dict:
    return {k: f(y, p) for k, f in METRICAS.items()}


def _cluster_indices(groups, rng):
    """Remuestrea clústeres completos (farmacias) con reemplazo y devuelve los índices de fila resultantes."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    por_grupo = {g: np.flatnonzero(groups == g) for g in uniq}
    elegidos = rng.choice(uniq, size=len(uniq), replace=True)
    return np.concatenate([por_grupo[g] for g in elegidos])


def bootstrap_ci(y, p, metric="qwk", groups=None, n_boot=1000, alpha=0.05, seed=42):
    """IC percentil al (1-alpha). Con `groups` usa bootstrap por clúster; sin él, por fila. Devuelve (lo, hi)."""
    f = METRICAS[metric] if isinstance(metric, str) else metric
    y, p = _arr(y), _arr(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = _cluster_indices(groups, rng) if groups is not None else rng.integers(0, len(y), len(y))
        vals.append(f(y[idx], p[idx]))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap(y, p_a, p_b, metric="qwk", groups=None, n_boot=1000, alpha=0.05, seed=42):
    """Diferencia de métrica (A - B) sobre las MISMAS reseñas remuestreadas. Devuelve dict con diff, IC y
    la proporción de remuestreos en que A no supera a B (útil como p-valor aproximado, unilateral)."""
    f = METRICAS[metric] if isinstance(metric, str) else metric
    y, p_a, p_b = _arr(y), _arr(p_a), _arr(p_b)
    rng = np.random.default_rng(seed)
    difs = []
    for _ in range(n_boot):
        idx = _cluster_indices(groups, rng) if groups is not None else rng.integers(0, len(y), len(y))
        difs.append(f(y[idx], p_a[idx]) - f(y[idx], p_b[idx]))
    lo, hi = np.nanpercentile(difs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(f(y, p_a) - f(y, p_b)), "lo": float(lo), "hi": float(hi),
            "p_A_no_mejor": float(np.nanmean(np.array(difs) <= 0))}
