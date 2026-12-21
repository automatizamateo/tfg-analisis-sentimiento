"""Análisis de predicciones de estrellas guardadas en results/preds/: comparaciones pareadas, acierto por clase,
matrices de confusión y distribución de las predicciones. Reutilizable para cada fase (E0/L0, E1, ...).

Uso: python -m src.informe_estrellas E0_robertuito L0_qwen3-8b ... [--split val] [--n_boot 2000]
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import paired_bootstrap

PREDS = Path("results/preds")
GRUPOS = ["todos", "es", "otros"]


def cargar(nombre: str, split: str = "val") -> pd.DataFrame:
    return pd.read_csv(PREDS / f"{nombre}_{split}.csv", dtype={"id": str, "place_id": str}).set_index("id")


def subconjunto(d: pd.DataFrame, grupo: str) -> pd.DataFrame:
    return d if grupo == "todos" else d[d.grupo_idioma == grupo]


def recall_por_clase(d: pd.DataFrame) -> pd.Series:
    """Proporción de reseñas de cada estrella real que el modelo acierta exactamente."""
    return (d.y_pred == d.y_true).groupby(d.y_true).mean()


def matriz_confusion(d: pd.DataFrame) -> pd.DataFrame:
    m = pd.crosstab(d.y_true, d.y_pred).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    m.index.name, m.columns.name = "real", "predicha"
    return m


def comparar(preds: dict[str, pd.DataFrame], pares, grupos=GRUPOS, metricas=("qwk", "mae_macro", "f1_macro_5"),
             n_boot=2000, seed=42) -> pd.DataFrame:
    """Bootstrap pareado por farmacia de A - B sobre las mismas reseñas. En mae_macro, menos es mejor: se informa la
    diferencia tal cual y 'A_mejor' ya tiene en cuenta el sentido."""
    filas = []
    for a, b in pares:
        da, db = preds[a], preds[b]
        comunes = da.index.intersection(db.index)
        for g in grupos:
            x = subconjunto(da.loc[comunes], g)
            y_b = db.loc[x.index, "y_pred"]
            for m in metricas:
                r = paired_bootstrap(x.y_true, x.y_pred, y_b, m, groups=x.place_id, n_boot=n_boot, seed=seed)
                menos_es_mejor = m.startswith("mae")
                filas.append({"A": a, "B": b, "grupo": g, "metrica": m, "n": len(x), "dif_A_menos_B": r["diff"],
                              "IC95_lo": r["lo"], "IC95_hi": r["hi"],
                              "A_mejor_claro": (r["hi"] < 0) if menos_es_mejor else (r["lo"] > 0),
                              "B_mejor_claro": (r["lo"] > 0) if menos_es_mejor else (r["hi"] < 0)})
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos", nargs="+")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    preds = {m: cargar(m, a.split) for m in a.modelos}
    print(comparar(preds, list(combinations(a.modelos, 2)), n_boot=a.n_boot).round(3).to_string(index=False))
    for m, d in preds.items():
        print(f"\n{m}: acierto por clase\n{recall_por_clase(d).round(3).to_string()}")


if __name__ == "__main__":
    main()
