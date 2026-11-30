"""Fase 0, paso 1: carga, selección de campos y deduplicación."""
import json, re, sys, collections
import pandas as pd

SRC = sys.argv[1]
OUT = sys.argv[2]

raw = json.load(open(SRC, encoding="utf-8"))
rows = raw[list(raw.keys())[0]]
df = pd.DataFrame(rows)[["GOOGLE_REVIEW_ID", "GOOGLE_PLACE_ID", "NOMBRE",
                         "TEXTO", "IDIOMA_ORIGEN", "ESTRELLAS", "FECHA_PUBLICACION"]]
df.columns = ["review_id", "place_id", "place_name", "texto", "idioma", "estrellas", "fecha"]
n0 = len(df)

df["texto"] = df["texto"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df["texto"].str.len() > 0].copy()
n_vacios = n0 - len(df)

df["clave"] = df["texto"].str.lower()
df["n_palabras"] = df["texto"].str.split().str.len()

# Duplicados: un ejemplar por texto, con la estrella más frecuente (empate -> la más baja,
# criterio conservador: no inflamos la clase mayoritaria).
filas, conflictos = [], []
for clave, g in df.groupby("clave", sort=False):
    cnt = collections.Counter(g["estrellas"])
    if len(g) == 1:
        r = g.iloc[0].to_dict(); r["n_copias"] = 1; r["conflicto_estrellas"] = False
        filas.append(r); continue
    top = max(cnt.values())
    estrella = min(k for k, v in cnt.items() if v == top)
    r = g[g["estrellas"] == estrella].iloc[0].to_dict()
    r["n_copias"] = len(g)
    r["conflicto_estrellas"] = len(cnt) > 1
    filas.append(r)
    if len(cnt) > 1:
        conflictos.append({"texto": g.iloc[0]["texto"][:80], "n": len(g), "estrellas": dict(sorted(cnt.items()))})

out = pd.DataFrame(filas).drop(columns=["clave"]).reset_index(drop=True)
out.to_parquet(OUT, index=False)

print(f"registros originales: {n0}")
print(f"textos vacíos: {n_vacios}")
print(f"tras deduplicar: {len(out)}  (eliminados {n0 - n_vacios - len(out)})")
print(f"grupos duplicados: {(out.n_copias > 1).sum()} | con estrellas contradictorias: {out.conflicto_estrellas.sum()}")
print("\nconflictos de estrellas (muestra):")
for c in sorted(conflictos, key=lambda x: -x["n"])[:8]:
    print(f"  {c['n']:3d}x {c['texto']!r}  {c['estrellas']}")
print("\nestrellas antes -> después:")
a = pd.Series([r["ESTRELLAS"] for r in rows]).value_counts(normalize=True).sort_index()*100
b = out.estrellas.value_counts(normalize=True).sort_index()*100
for k in sorted(a.index): print(f"  {k}★: {a[k]:5.1f}% -> {b.get(k,0):5.1f}%")
