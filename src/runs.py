"""Registro de experimentos: una fila por ejecución en results/runs.csv, con el hash del commit."""
from __future__ import annotations

import csv
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

COLUMNAS = ["fecha", "commit", "tarea", "competidor", "variante", "modelo", "split", "grupo", "n",
            "qwk", "qwk_lo", "qwk_hi", "mae", "mae_macro", "f1_macro_5", "f1_macro_3", "acc", "acc_pm1",
            "coste_eur_1k", "latencia_ms", "notas"]


def git_commit(repo_dir) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def log_run(path, repo_dir=".", **campos) -> None:
    """Añade una fila. Falla si se pasa una columna desconocida (así el CSV no se desordena en silencio)."""
    extra = set(campos) - set(COLUMNAS)
    if extra:
        raise KeyError(f"Columnas desconocidas en runs.csv: {sorted(extra)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not path.exists() or path.stat().st_size == 0
    fila = {c: "" for c in COLUMNAS}
    fila.update({"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "commit": git_commit(repo_dir)})
    for k, v in campos.items():
        fila[k] = round(v, 4) if isinstance(v, float) else v
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def save_preds(df: pd.DataFrame, out_dir, nombre: str) -> Path:
    """Guarda id, y_true y predicciones (sin texto) para poder rehacer bootstraps pareados sin volver a inferir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{nombre}.csv"
    df.to_csv(p, index=False)
    return p
