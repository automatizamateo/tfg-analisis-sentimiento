"""E3: kNN sobre los embeddings del encoder ajustado, combinado con su predicción.

Para cada reseña de val se buscan las k reseñas de train más parecidas (similitud del coseno entre embeddings CLS del
propio modelo ajustado) y se forma una distribución de estrellas con su voto, ponderado por similitud. Se mezcla con la
distribución del modelo:  p = (1 - λ) · p_modelo + λ · p_knn,  y se decodifica con valor esperado (y argmax, para
informar). λ = 0 es el modelo solo (E2) y λ = 1 el kNN solo.

Elegir k y λ mirando val y medir en val sería optimista. Por eso la cifra que se informa es "fuera de pliegue": val se
parte en 5 grupos de farmacias; para cada grupo se eligen k y λ con los otros 4 (mejor QWK media de las 4 semillas; si
empata, mejor MAE macro) y se aplican a ese grupo. La rejilla completa sobre todo val se guarda solo como descripción.

Uso (desde la raíz del repo):  python -m src.encoder.knn
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.metrics import all_metrics, bootstrap_ci, paired_bootstrap
from src.runs import log_run

REPO = Path(__file__).resolve().parents[2]
MODELOS = REPO / "models" / "e2"
PREDS = REPO / "results" / "preds"
SALIDA = REPO / "results" / "e3"

PERDIDAS = {"ce": ("E1_xlmt_s{s}_e2", "E1_xlmt_ft_s{s}_val_e2"),
            "ce_pesos": ("E2_xlmt-ce_pesos_s{s}", "E2_xlmt-ce_pesos_ft_s{s}_val")}
SEMILLAS = (42, 43, 44, 45)
KS = (5, 10, 20, 50, 100)
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TAU = 0.05            # temperatura del voto: peso de cada vecino ∝ exp(similitud / τ). Fijada a priori, no se ajusta
N_PLIEGUES = 5
ESTRELLAS = np.arange(1, 6)


def normalizar(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def vecinos(emb_eval, emb_train, kmax):
    """Índices y similitudes de los kmax vecinos de train más parecidos, ordenados de más a menos parecido."""
    sim = normalizar(emb_eval) @ normalizar(emb_train).T
    idx = np.argpartition(-sim, kmax, axis=1)[:, :kmax]
    s = np.take_along_axis(sim, idx, axis=1)
    orden = np.argsort(-s, axis=1)
    return np.take_along_axis(idx, orden, axis=1), np.take_along_axis(s, orden, axis=1)


def dist_knn(idx, sim, y_train, k, tau=TAU) -> np.ndarray:
    """Distribución de estrellas (n × 5) según los k vecinos, con voto ponderado por similitud."""
    w = np.exp((sim[:, :k] - sim[:, :1]) / tau)           # restar el máximo evita desbordes; no cambia el reparto
    votos = np.zeros((len(idx), 5))
    for c in range(5):
        votos[:, c] = (w * (y_train[idx[:, :k]] == c + 1)).sum(1)
    return votos / votos.sum(1, keepdims=True)


def esperado(p) -> np.ndarray:
    return np.clip(np.rint(p @ ESTRELLAS), 1, 5).astype(int)


def argmax(p) -> np.ndarray:
    return p.argmax(1) + 1


def cargar_config(perdida, s, y_train_por_id):
    carpeta, preds = PERDIDAS[perdida]
    z = np.load(MODELOS / carpeta.format(s=s) / "embeddings.npz")
    d = pd.read_csv(PREDS / f"{preds.format(s=s)}.csv", dtype={"id": str, "place_id": str}).set_index("id")
    eval_id = z["eval_id"].astype(str)
    d = d.loc[eval_id]                                    # mismo orden que los embeddings
    y_train = y_train_por_id.loc[z["train_id"].astype(str)].to_numpy()
    return z["train"], z["eval"], y_train, d


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(REPO / "data" / "processed" / "train.parquet", columns=["id", "estrellas"])
    y_train_por_id = train.set_index(train.id.astype(str)).estrellas

    datos, rejilla = {}, []
    for perdida in PERDIDAS:
        for s in SEMILLAS:
            emb_tr, emb_ev, y_tr, d = cargar_config(perdida, s, y_train_por_id)
            t0 = time.perf_counter()
            idx, sim = vecinos(emb_ev, emb_tr, max(KS))
            ms_busqueda = (time.perf_counter() - t0) * 1000 / len(d)
            p_mod = d[["p1", "p2", "p3", "p4", "p5"]].to_numpy()
            p_knn = {k: dist_knn(idx, sim, y_tr, k) for k in KS}
            datos[(perdida, s)] = dict(d=d, p_mod=p_mod, p_knn=p_knn, ms=ms_busqueda)
            for k in KS:
                for lam in LAMBDAS:
                    p = (1 - lam) * p_mod + lam * p_knn[k]
                    for dec, f in (("esperado", esperado), ("argmax", argmax)):
                        m = all_metrics(d.y_true.to_numpy(), f(p))
                        rejilla.append(dict(perdida=perdida, semilla=s, k=k, lam=lam, decodificar=dec, **m))
            print(f"{perdida} s{s}: vecinos listos ({ms_busqueda:.2f} ms/reseña en CPU)", flush=True)
    rejilla = pd.DataFrame(rejilla)
    rejilla.to_csv(SALIDA / "e3_rejilla.csv", index=False)

    # --- Estimación honesta: k y λ elegidos fuera de pliegue (por grupos de farmacias), valor esperado ---
    d0 = datos[("ce", 42)]["d"]
    pliegues = list(GroupKFold(n_splits=N_PLIEGUES).split(d0, groups=d0.place_id))
    elecciones, filas_oof, preds_oof = [], [], {}
    for perdida in PERDIDAS:
        p_oof = {s: np.zeros((len(d0), 5)) for s in SEMILLAS}
        for f, (ent, prueba) in enumerate(pliegues):
            mejor = None
            for k in KS:
                for lam in LAMBDAS:
                    qs, ms = [], []
                    for s in SEMILLAS:
                        x = datos[(perdida, s)]
                        p = (1 - lam) * x["p_mod"][ent] + lam * x["p_knn"][k][ent]
                        m = all_metrics(x["d"].y_true.to_numpy()[ent], esperado(p))
                        qs.append(m["qwk"]); ms.append(m["mae_macro"])
                    clave = (round(np.mean(qs), 4), -round(np.mean(ms), 4))
                    if mejor is None or clave > mejor[0]:
                        mejor = (clave, k, lam)
            _, k, lam = mejor
            elecciones.append(dict(perdida=perdida, pliegue=f, k=k, lam=lam, n_prueba=len(prueba)))
            for s in SEMILLAS:
                x = datos[(perdida, s)]
                p_oof[s][prueba] = (1 - lam) * x["p_mod"][prueba] + lam * x["p_knn"][k][prueba]
        for s in SEMILLAS:
            x = datos[(perdida, s)]
            d = x["d"]
            out = d[["y_true", "grupo_idioma", "place_id"]].copy()
            out["y_pred"] = esperado(p_oof[s])
            for c in range(5):
                out[f"p{c + 1}"] = p_oof[s][:, c].round(4)
            out["y_pred_modelo"] = esperado(x["p_mod"])
            preds_oof[(perdida, s)] = out
            out.reset_index().to_csv(PREDS / f"E3_xlmt-{perdida}_knn_s{s}_val.csv", index=False)
            lat = x["ms"]   # búsqueda de vecinos en CPU, sumada a la inferencia del modelo en GPU (1,56 ms en E2)
            for g in ("todos", "es", "otros"):
                o = out if g == "todos" else out[out.grupo_idioma == g]
                m = all_metrics(o.y_true.to_numpy(), o.y_pred.to_numpy())
                lo, hi = bootstrap_ci(o.y_true.to_numpy(), o.y_pred.to_numpy(), "qwk", groups=o.place_id.to_numpy(),
                                      n_boot=1000)
                base = all_metrics(o.y_true.to_numpy(), o.y_pred_modelo.to_numpy())
                filas_oof.append(dict(perdida=perdida, semilla=s, grupo=g, n=len(o), **m,
                                      qwk_modelo_solo=base["qwk"], mae_macro_modelo_solo=base["mae_macro"],
                                      **{f"acierto_{c}": float((o.y_pred[o.y_true == c] == c).mean()) for c in range(1, 6)}))
                log_run(REPO / "results" / "runs.csv", REPO, tarea="estrellas", competidor="encoder", variante="E3",
                        modelo=f"xlmt-{perdida}_knn" if perdida != "ce" else "xlmt_knn", split="val", grupo=g,
                        n=len(o), qwk=m["qwk"], qwk_lo=lo, qwk_hi=hi, mae=m["mae"], mae_macro=m["mae_macro"],
                        f1_macro_5=m["f1_macro_5"], f1_macro_3=m["f1_macro_3"], acc=m["acc"], acc_pm1=m["acc_pm1"],
                        coste_eur_1k=0.0, latencia_ms=round(1.56 + lat, 2),
                        notas=f"semilla={s}; perdida={perdida}; kNN sobre embeddings de E2; k y λ elegidos fuera de "
                              f"pliegue ({N_PLIEGUES} grupos de farmacias); τ={TAU}; valor esperado")
    pd.DataFrame(elecciones).to_csv(SALIDA / "e3_elecciones_pliegue.csv", index=False)
    oof = pd.DataFrame(filas_oof)
    oof.to_csv(SALIDA / "e3_metricas.csv", index=False)

    # --- Comparaciones pareadas por semilla: E3 frente al modelo solo (E2 + valor esperado) y frente a L1 ---
    l1 = pd.read_csv(PREDS / "L1_qwen3.5-9b_estrellas_p1_rubrica_esperado_val.csv", dtype={"id": str}).set_index("id")
    pares = []
    for (perdida, s), o in preds_oof.items():
        y, g = o.y_true.to_numpy(), o.place_id.to_numpy()
        for rival, yb in (("modelo solo", o.y_pred_modelo.to_numpy()), ("L1", l1.loc[o.index, "y_pred"].to_numpy())):
            for met in ("qwk", "mae_macro", "f1_macro_5"):
                r = paired_bootstrap(y, o.y_pred.to_numpy(), yb, met, groups=g, n_boot=2000)
                menos = met.startswith("mae")
                pares.append(dict(perdida=perdida, semilla=s, frente_a=rival, metrica=met, dif=r["diff"], lo=r["lo"],
                                  hi=r["hi"], e3_mejor_claro=(r["hi"] < 0) if menos else (r["lo"] > 0),
                                  rival_mejor_claro=(r["lo"] > 0) if menos else (r["hi"] < 0)))
    pd.DataFrame(pares).to_csv(SALIDA / "e3_pareado.csv", index=False)

    resumen = (oof[oof.grupo == "todos"].groupby("perdida")
               [["qwk", "mae_macro", "f1_macro_5", "qwk_modelo_solo", "mae_macro_modelo_solo",
                 "acierto_1", "acierto_2", "acierto_3", "acierto_4", "acierto_5"]].agg(["mean", "std"]).round(3))
    resumen.to_csv(SALIDA / "e3_resumen.csv")
    desc = (rejilla[rejilla.decodificar == "esperado"].groupby(["perdida", "k", "lam"])[["qwk", "mae_macro"]].mean()
            .round(4))
    desc.to_csv(SALIDA / "e3_rejilla_media.csv")
    json.dump(dict(ks=KS, lambdas=LAMBDAS, tau=TAU, pliegues=N_PLIEGUES, semillas=SEMILLAS),
              open(SALIDA / "e3_config.json", "w"), indent=1)
    print(resumen.to_string())
    print(pd.DataFrame(elecciones).to_string())


if __name__ == "__main__":
    main()
