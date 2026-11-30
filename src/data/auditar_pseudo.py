import re, collections, pandas as pd, gender_guesser.detector as gd
df = pd.read_parquet("data/interim/pseudo.parquet")
DET = gd.Detector(case_sensitive=False)

# 1) el caso raro
r = df[df.texto.str.contains(r"Un \[EMPLEADO\] por", regex=True)]
for _, x in r.iterrows(): print("ORIG:", x.texto_original[:160], "\n  ->", x.texto[:160], "\n")

# 2) falsos positivos: sustituciones dentro de frases donde el original NO era un nombre -> mira contexto de las más raras
# 3) recall: palabras capitalizadas a mitad de frase, en diccionario de nombres, que siguen en el texto pseudonimizado
lower = collections.Counter()
for t in df.texto_original:
    for w in re.findall(r"[^\W\d_]+", t):
        if w == w.lower(): lower[w] += 1
resto = collections.Counter(); ej = {}
for t, idi in zip(df.texto, df.idioma):
    for m in re.finditer(r"(?<![.!?|:\n]\s)(?<!^)\b([A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,})\b", t):
        w = m.group(1)
        if lower.get(w.lower(), 0) <= 1 and DET.get_gender(w) not in ("unknown",):
            resto[w] += 1; ej.setdefault(w, t[max(0, m.start()-35):m.end()+25])
print("Posibles nombres NO sustituidos (en diccionario, casi nunca en minúscula):", sum(resto.values()), "apariciones")
for w, n in resto.most_common(40): print(f"  {w:14s} {n:3d}  ...{ej[w]!r}")
