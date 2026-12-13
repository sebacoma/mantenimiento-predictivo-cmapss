"""Mantenimiento predictivo con NASA C-MAPSS FD001: prediccion de vida util restante (RUL).

Reproducible: python analysis.py  (necesita data/train_FD001.txt, test_FD001.txt, RUL_FD001.txt)
Salida: results.json y preds_test.csv
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 7
CAP = 125          # tope de RUL para entrenar (practica estandar en C-MAPSS)
CRIT = 30          # umbral de "critico": quedan 30 ciclos o menos
WIN = 10           # ventana de medias moviles (solo pasado, sin fuga)

cols = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
read = lambda f: pd.read_csv(f"data/{f}.txt", sep=r"\s+", header=None, names=cols)
train, test = read("train_FD001"), read("test_FD001")
rul_test = pd.read_csv("data/RUL_FD001.txt", header=None)[0].values

# --- RUL de entrenamiento: ciclos que faltan para la falla, con tope ---
train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
train["rul_c"] = train["rul"].clip(upper=CAP)

# --- Sensores sin informacion (varianza ~0 en el entrenamiento) ---
sensors = [c for c in cols if c.startswith("s")]
informative = [s for s in sensors if train[s].std() > 1e-6]
dropped = sorted(set(sensors) - set(informative))


def feats(df):
    """Valor actual + media movil + pendiente reciente, por motor (solo datos pasados)."""
    out = df[["unit", "cycle"]].copy()
    g = df.groupby("unit")
    for s in informative:
        out[s] = df[s]
        out[s + "_m"] = g[s].transform(lambda x: x.rolling(WIN, min_periods=1).mean())
        out[s + "_d"] = out[s + "_m"] - g[s].transform(lambda x: x.rolling(WIN, min_periods=1).mean().shift(WIN)).fillna(out[s + "_m"])
    return out


Xtr_all, Xte_all = feats(train), feats(test)
fcols = [c for c in Xtr_all.columns if c not in ("unit", "cycle")]
raw_cols = informative

y = train["rul_c"].values
groups = train["unit"].values

# Evaluacion del test oficial: ultimo ciclo observado de cada motor vs RUL real
last = test.groupby("unit")["cycle"].transform("max") == test["cycle"]
Xte_last = Xte_all[last.values]
y_te = np.minimum(rul_test, CAP)         # misma escala con tope
y_te_true = rul_test                      # RUL real sin tope (para el informe)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def nasa_score(true, pred):
    d = np.asarray(pred) - np.asarray(true)           # d>0: prediccion tarde (peor)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


models = {
    "baseline_constante": None,
    "ridge_sensores": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "gbm_ventanas": HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=400, l2_regularization=1.0, random_state=SEED),
}
use = {"ridge_sensores": raw_cols, "gbm_ventanas": fcols}

# --- Validacion cruzada AGRUPADA POR MOTOR (nunca mezclar ciclos de un mismo motor) ---
cv = GroupKFold(n_splits=5)
res = {"cv": {}, "test": {}}
for name, m in models.items():
    fold = []
    for tr, va in cv.split(Xtr_all, y, groups):
        if m is None:
            pred = np.full(len(va), np.median(y[tr]))
        else:
            c = use[name]
            m.fit(Xtr_all.iloc[tr][c], y[tr])
            pred = m.predict(Xtr_all.iloc[va][c])
        fold.append(rmse(y[va], pred))
    res["cv"][name] = {"rmse_media": float(np.mean(fold)), "rmse_std": float(np.std(fold))}

# --- Ajuste final y evaluacion en el test oficial ---
preds = {}
for name, m in models.items():
    if m is None:
        p = np.full(len(Xte_last), np.median(y))
    else:
        c = use[name]
        m.fit(Xtr_all[c], y)
        p = m.predict(Xte_last[c])
    p = np.clip(p, 0, CAP)
    preds[name] = p
    crit_true = y_te_true <= CRIT
    crit_pred = p <= CRIT
    tp = int((crit_true & crit_pred).sum()); fp = int((~crit_true & crit_pred).sum()); fn = int((crit_true & ~crit_pred).sum())
    res["test"][name] = {
        "rmse": rmse(y_te, p),
        "mae": float(np.mean(np.abs(y_te - p))),
        "nasa_score": nasa_score(y_te, p),
        "criticos_reales": int(crit_true.sum()),
        "alertas": int(crit_pred.sum()),
        "tp": tp, "fp": fp, "fn": fn,
        "recall": tp / max(1, tp + fn),
        "precision": tp / max(1, tp + fp),
    }

res["meta"] = {
    "motores_train": int(train["unit"].nunique()), "filas_train": int(len(train)),
    "motores_test": int(test["unit"].nunique()),
    "sensores_total": len(sensors), "sensores_descartados": dropped, "sensores_usados": len(informative),
    "cap": CAP, "umbral_critico": CRIT, "ventana": WIN,
    "mediana_ciclos_vida_train": float(train.groupby("unit")["cycle"].max().median()),
}

pd.DataFrame({"unit": np.arange(1, len(y_te) + 1), "rul_real": y_te_true, **{k: v for k, v in preds.items()}}).to_csv("preds_test.csv", index=False)
json.dump(res, open("results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
