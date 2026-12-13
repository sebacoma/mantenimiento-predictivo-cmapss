import numpy as np, pandas as pd, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b0b0b0"
SRC = "Datos: NASA C-MAPSS FD001 (simulación de motores turbofan). Modelo validado por motor; resultados sobre el test oficial."

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def frame(title, sub):
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=SURF)
    ax = fig.add_axes([0.075, 0.17, 0.87, 0.60], facecolor=SURF)
    fig.text(0.075, 0.915, title, fontsize=27, fontweight="bold", color=INK, va="center")
    fig.text(0.075, 0.855, sub, fontsize=18, color=INK2, va="center")
    fig.text(0.075, 0.045, SRC, fontsize=12.5, color=INK2, va="center")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=15, length=0)
    return fig, ax


# ---------- datos ----------
cols = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
tr = pd.read_csv("data/train_FD001.txt", sep=r"\s+", header=None, names=cols)
tr["rul"] = tr.groupby("unit")["cycle"].transform("max") - tr["cycle"]
preds = pd.read_csv("preds_test.csv")
res = json.load(open("results.json"))

# ---------- Grafico 1: la senal existe ----------
fig, ax = frame("Los motores avisan antes de fallar",
                "Mediana de 100 motores, sensores estandarizados, según ciclos que faltan para la falla")
series = [("s9", "Velocidad del núcleo", BLUE), ("s2", "Temperatura salida compresor", ORANGE), ("s15", "Razón de derivación", AQUA)]
X = np.arange(0, 151)
for s, name, colr in series:
    z = (tr[s] - tr[s].mean()) / tr[s].std()
    med = z.groupby(tr["rul"]).median().reindex(X)
    ax.plot(-X, med.values, color=colr, lw=3.2, solid_capstyle="round")
    # etiqueta directa al final (lado de la falla = derecha)
    off = {"s15": 0.14, "s2": -0.14}.get(s, 0.0)
    ax.text(-X[0] + 2, med.values[0] + off, name, color=INK, fontsize=15, va="center", ha="left")
    ax.plot(-X[0], med.values[0], "o", color=colr, ms=9, mec=SURF, mew=2)
ax.axvspan(-30, 0, color="#f3f3f3", zorder=0)
ax.text(-15, ax.get_ylim()[1] * 0.95, "Zona crítica\n(≤ 30 ciclos)", ha="center", va="top", fontsize=14, color=INK2)
ax.set_xlim(-150, 62)
ax.set_xticks([-150, -100, -50, -30, 0])
ax.set_xticklabels(["150", "100", "50", "30", "falla"])
ax.set_xlabel("Ciclos que faltan para la falla", fontsize=16)
ax.set_ylabel("Desviaciones estándar", fontsize=16)
fig.savefig("grafico1_senal.png", facecolor=SURF)
plt.close(fig)

# ---------- Grafico 2: prediccion vs real ----------
fig, ax = frame("Detectó 18 de 25 motores en zona crítica",
                "Alerta cuando la vida útil predicha es ≤ 30 ciclos · test oficial: 100 motores que el modelo no vio")
real, pred = preds["rul_real"].values, preds["gbm_ventanas"].values
crit_t, crit_p = real <= 30, pred <= 30
ok = crit_t & crit_p; miss = crit_t & ~crit_p; fa = ~crit_t & crit_p; rest = ~crit_t & ~crit_p
ax.fill_between([0, 30], 0, 130, color="#f3f3f3", zorder=0)
ax.plot([0, 130], [0, 130], color=GRAY, lw=1.6, ls=(0, (4, 4)), zorder=1)
ax.axhline(30, color=GRAY, lw=1.2, zorder=1)
ax.scatter(real[rest], pred[rest], s=70, color=GRAY, alpha=0.75, edgecolor=SURF, linewidth=1.2, zorder=2)
ax.scatter(real[fa], pred[fa], s=110, color=GRAY, edgecolor=INK, linewidth=1.6, zorder=3)
ax.scatter(real[ok], pred[ok], s=120, color=BLUE, edgecolor=SURF, linewidth=1.8, zorder=4)
ax.scatter(real[miss], pred[miss], s=120, color=ORANGE, edgecolor=SURF, linewidth=1.8, zorder=4)
ax.set_xlim(0, 135); ax.set_ylim(0, 130)
ax.set_xlabel("Vida útil real restante (ciclos)", fontsize=16)
ax.set_ylabel("Vida útil predicha (ciclos)", fontsize=16)
ax.text(3, 122, "Zona crítica real", fontsize=14, color=INK2, va="top")
ax.text(60, 18, f"Alertas correctas: {int(ok.sum())}", color=BLUE, fontsize=17, fontweight="bold")
ax.text(60, 8, f"No detectados: {int(miss.sum())}", color="#c2501a", fontsize=17, fontweight="bold")
ax.text(72, 42, "Línea punteada: predicción perfecta", color=INK2, fontsize=14)
ax.annotate("1 falsa alarma", xy=(real[fa][0], pred[fa][0]), xytext=(real[fa][0] + 6, pred[fa][0] - 12),
            fontsize=14, color=INK2, arrowprops=dict(arrowstyle="-", color=GRAY, lw=1.2))
fig.savefig("grafico2_prediccion.png", facecolor=SURF)
plt.close(fig)

# ---------- Grafico 3: el umbral es una decision de negocio ----------
fig, ax = frame("El umbral de alerta es una decisión de costos",
                "Subir el umbral detecta más fallas, pero genera más falsas alarmas")
thr = np.arange(20, 51, 1)
rec, prec = [], []
for t in thr:
    p = pred <= t
    tp = (crit_t & p).sum(); fp = (~crit_t & p).sum(); fn = (crit_t & ~p).sum()
    rec.append(tp / max(1, tp + fn)); prec.append(tp / max(1, tp + fp))
rec, prec = np.array(rec) * 100, np.array(prec) * 100
ax.plot(thr, rec, color=BLUE, lw=3.4, solid_capstyle="round")
ax.plot(thr, prec, color=ORANGE, lw=3.4, solid_capstyle="round")
ax.set_ylim(40, 105); ax.set_xlim(19, 56)
ax.text(50.8, rec[-1], "Fallas detectadas", color=INK, fontsize=15, va="center")
ax.text(50.8, prec[-1] - 2.5, "Alertas correctas", color=INK, fontsize=15, va="center")
i30, i40 = list(thr).index(30), list(thr).index(40)
for i, dy in [(i30, -9), (i40, -11)]:
    ax.plot(thr[i], rec[i], "o", color=BLUE, ms=11, mec=SURF, mew=2.2)
    ax.plot(thr[i], prec[i], "o", color=ORANGE, ms=11, mec=SURF, mew=2.2)
    ax.axvline(thr[i], color=GRAY, lw=1.1, ls=(0, (3, 3)), zorder=0)
ax.text(30 - 0.5, 44, f"Umbral 30\n{rec[i30]:.0f}% detectadas\n{prec[i30]:.0f}% correctas", ha="right", fontsize=15, color=INK, va="bottom")
ax.text(40 + 0.5, 44, f"Umbral 40\n{rec[i40]:.0f}% detectadas\n{prec[i40]:.0f}% correctas", ha="left", fontsize=15, color=INK, va="bottom")
ax.set_xlabel("Umbral de alerta (ciclos de vida útil predicha)", fontsize=16)
ax.set_ylabel("%", fontsize=16)
fig.savefig("grafico3_umbral.png", facecolor=SURF)
plt.close(fig)
print("ok", rec[i30], prec[i30], rec[i40], prec[i40])
