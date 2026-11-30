"""Fase 0, paso 3: split 70/10/20 por farmacia (place_id), estratificado por estrellas x (es / resto)."""
import re, sys, unicodedata, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")

SEED = 42
df = pd.read_parquet(sys.argv[1]).reset_index(drop=True)
df["id"] = [f"R{i:05d}" for i in range(len(df))]
df["apto_absa"] = df["n_palabras"] >= 4

# estrato: estrellas x (español / resto); 4 y 5 estrellas se tratan por separado
df["estrato"] = df["estrellas"].astype(str) + np.where(df["idioma"] == "es", "_es", "_otro")

sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
fold = np.zeros(len(df), dtype=int)
for k, (_, idx) in enumerate(sgkf.split(df, df["estrato"], groups=df["place_id"])):
    fold[idx] = k
df["split"] = np.where(fold <= 1, "test", np.where(fold == 2, "val", "train"))

# --- fuga por casi-duplicados: misma clave normalizada (sin tildes, signos ni mayúsculas) en train y test/val ---
def norm(t):
    t = unicodedata.normalize("NFKD", t.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", t)
df["clave_norm"] = df["texto"].map(norm)
claves_eval = set(df.loc[df.split != "train", "clave_norm"])
fuga = (df.split == "train") & df.clave_norm.isin(claves_eval) & (df.clave_norm != "")
n_fuga = int(fuga.sum())
df["casi_duplicado_de_eval"] = fuga
df = df[~fuga].copy()                       # se retiran del train (el test NO se toca)
df.drop(columns=["clave_norm"]).to_parquet("data/processed/corpus_split.parquet", index=False)
for s in ["train", "val", "test"]:
    df[df.split == s].drop(columns=["clave_norm"]).to_parquet(f"data/processed/{s}.parquet", index=False)

# ---------------- informe ----------------
L = []
L.append("# Informe de distribución del split (Fase 0)\n")
L.append(f"Semilla {SEED}. Split por farmacia (`place_id`): ninguna farmacia aparece en dos conjuntos. "
         f"Se retiraron {n_fuga} reseñas de train por ser casi-duplicados (misma clave normalizada) de reseñas de val/test.\n")
tot = len(df)
L.append("## Tamaño\n\n| split | reseñas | % | farmacias | ABSA (>=4 palabras) |\n|---|---|---|---|---|")
for s in ["train", "val", "test"]:
    d = df[df.split == s]
    L.append(f"| {s} | {len(d)} | {100*len(d)/tot:.1f} | {d.place_id.nunique()} | {int(d.apto_absa.sum())} |")
L.append("\n## Estrellas (nº y % dentro del split)\n\n| split | 1★ | 2★ | 3★ | 4★ | 5★ |\n|---|---|---|---|---|---|")
for s in ["train", "val", "test"]:
    d = df[df.split == s]; c = d.estrellas.value_counts()
    L.append(f"| {s} | " + " | ".join(f"{c.get(k,0)} ({100*c.get(k,0)/len(d):.1f}%)" for k in range(1, 6)) + " |")
L.append("\n## Idioma (% dentro del split)\n\n| split | es | en | de | it | fr | resto |\n|---|---|---|---|---|---|---|")
for s in ["train", "val", "test"]:
    d = df[df.split == s]; c = d.idioma.value_counts()
    top = ["es", "en", "de", "it", "fr"]; resto = len(d) - sum(c.get(k, 0) for k in top)
    L.append(f"| {s} | " + " | ".join(f"{100*c.get(k,0)/len(d):.1f}%" for k in top) + f" | {100*resto/len(d):.1f}% |")
open("reports/split_report.md", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
