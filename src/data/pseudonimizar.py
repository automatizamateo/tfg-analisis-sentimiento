"""Fase 0, paso 2 (v2): pseudonimización de nombres de persona -> [EMPLEADO].
NER (spaCy) + filtros de precisión: ratio de minúsculas en el corpus, diccionario de nombres
para candidatos a inicio de frase, y exclusión de nombres de negocio."""
import re, sys, collections
import pandas as pd, spacy, gender_guesser.detector as gd

df = pd.read_parquet(sys.argv[1])
ES = spacy.load("es_core_news_md", disable=["lemmatizer", "tagger", "parser", "attribute_ruler"])
XX = spacy.load("xx_ent_wiki_sm")
ES_LANGS = {"es", "ca", "pt", "gl"}
DET = gd.Detector(case_sensitive=False)

def es_nombre(tok):  # ¿figura como nombre de pila en el diccionario?
    return DET.get_gender(tok.capitalize()) != "unknown"

# --- ratio de minúsculas por palabra, medido en TODO el corpus ---
lower, cap = collections.Counter(), collections.Counter()
for t in df["texto"]:
    for w in re.findall(r"[^\W\d_]+", t):
        if w == w.lower(): lower[w] += 1
        elif w[0].isupper() and w[1:] == w[1:].lower(): cap[w.lower()] += 1
def vetado(w, umbral):
    """Palabra común: aparece en minúscula >=3 veces y con ratio alto (1 sola minúscula = ruido de escritura)."""
    l, c = lower.get(w.lower(), 0), cap.get(w.lower(), 0)
    if not (l + c): return False
    r = l / (l + c)
    return (l >= 3 and r > umbral) or (l >= 2 and r > 0.5)

TITULOS = r"(?:Dña\.?|Doña|Don|D\.|Dr\.?|Dra\.?|Doctor|Doctora|Lcdo\.?|Lcda\.?|Licenciado|Licenciada|Sra\.?|Sr\.?|Señora|Señor)"
RE_TITULO = re.compile(rf"\b{TITULOS}\s+([A-ZÁÉÍÓÚÑ][^\W\d_]+(?:\s+[A-ZÁÉÍÓÚÑ][^\W\d_]+)?)")
NEGOCIO = {"farmacia","parafarmacia","óptica","optica","clínica","clinica","centro","pharmacy","apotheke",
           "pharmacie","farmácia","apteka","drogería","ortopedia","laboratorio","laboratorios","google"}
SANTOS = {"san","santa","santo","santos"}
INICIO_FRASE = re.compile(r"(^|[.!?|:\n]\s*|[\U0001F300-\U0001FAFF☀-➿]\s*)$")

RE_TOKEN_OK = re.compile(r"^[A-ZÁÉÍÓÚÑÜ][^\W\d_]*(?:['.-][^\W\d_]+)*\.?$")
LATIN_LANGS = {"es", "ca", "pt", "en", "it", "fr"}

def acepta(texto, ent, lang):
    toks = [t.text for t in ent]
    if not all(RE_TOKEN_OK.match(t) for t in toks): return False         # minúsculas, @, !, dígitos, apóstrofos raros
    if any(t.lower().endswith("mente") for t in toks): return False       # adverbios ("Afortunadamente")
    if lang not in LATIN_LANGS and not es_nombre(toks[0]): return False   # alemán etc.: sustantivos en mayúscula
    low = [t.lower() for t in toks]
    if any(t in NEGOCIO for t in low) or low[0] in SANTOS: return False
    previo = texto[:ent.start_char].rstrip().lower().split()
    if previo and previo[-1] in NEGOCIO | SANTOS: return False          # "farmacia san Isidro"
    if previo and previo[-1] in {"de","del"} and len(previo) > 1 and previo[-2] in NEGOCIO: return False
    if any(vetado(t, 0.15) for t in toks): return False             # palabra común
    inicio = bool(INICIO_FRASE.search(texto[:ent.start_char]))
    if inicio and len(toks) == 1 and not es_nombre(toks[0]): return False
    return True

GAZ_LANGS = {"es", "ca", "pt", "en", "it", "fr"}      # idiomas donde los sustantivos van en minúscula
TOPONIMOS = {"arona","taco","vera","france","german","germany","italy","spain","santo","magen","laguna",
             "candelaria","adeje","tacoronte","güimar","guimar","telde","teide","tenerife","canarias","madrid"}
RE_CAP = re.compile(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñü]{2,})\b")

def gazetteer_spans(texto, lang):
    out = []
    if lang not in GAZ_LANGS: return out
    for m in RE_CAP.finditer(texto):
        w = m.group(1)
        if w.lower() in TOPONIMOS or vetado(w, 0.08) or not es_nombre(w): continue
        previo = texto[:m.start()].rstrip().lower().split()
        if previo and previo[-1] in NEGOCIO | SANTOS: continue          # "farmacia Eva Duro", "San Miguel"
        sig = texto[m.end():].lstrip().split(" ")[0] if texto[m.end():].strip() else ""
        if sig[:1].isupper() and sig.lower() in {"apóstol","domingo","cruz"}: continue
        out.append((m.start(), m.end()))
    return out

def pseudo(texto, doc, lang):
    sp = [(e.start_char, e.end_char) for e in doc.ents if e.label_ in ("PER", "PERSON") and acepta(texto, e, lang)]
    sp += gazetteer_spans(texto, lang)
    for m in RE_TITULO.finditer(texto):
        if not vetado(m.group(1).split()[0], 0.15): sp.append((m.start(1), m.end(1)))
    if not sp: return texto, 0
    sp.sort(); merged = [list(sp[0])]
    for a, b in sp[1:]:
        if a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
        else: merged.append([a, b])
    res, last = [], 0
    for a, b in merged:
        res.append(texto[last:a]); res.append("[EMPLEADO]"); last = b
    res.append(texto[last:]); return "".join(res), len(merged)

textos, langs = df["texto"].tolist(), df["idioma"].tolist()
idx_es = [i for i, l in enumerate(langs) if l in ES_LANGS]
idx_xx = [i for i, l in enumerate(langs) if l not in ES_LANGS]
docs = {}
for i, d in zip(idx_es, ES.pipe([textos[i] for i in idx_es], batch_size=256)): docs[i] = d
for i, d in zip(idx_xx, XX.pipe([textos[i] for i in idx_xx], batch_size=256)): docs[i] = d

nuevo, nsust, quitados = [], [], collections.Counter()
for i, t in enumerate(textos):
    s, n = pseudo(t, docs[i], langs[i]); nuevo.append(s); nsust.append(n)
    for a, b in [(m.start(), m.end()) for m in re.finditer(r"\[EMPLEADO\]", s)]: pass
df["texto_original"] = df["texto"]; df["texto"] = nuevo; df["n_nombres_sustituidos"] = nsust
df.to_parquet(sys.argv[2], index=False)

con = (df.n_nombres_sustituidos > 0)
print(f"reseñas con >=1 nombre sustituido: {con.sum()} ({100*con.mean():.1f}%) | sustituciones: {df.n_nombres_sustituidos.sum()}")
print("\n--- 20 ejemplos al azar ---")
for _, r in df[con].sample(20, random_state=11).iterrows():
    print(f"[{r.idioma}] {r.texto[:150]!r}")
