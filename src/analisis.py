"""
Resume los resultados del experimento y genera las tablas y gráficos del informe.

Uso:
    python src/analisis.py

Lee results/resultados_A.csv y results/resultados_B.csv y escribe en results/:
    resumen.csv                        media y desviación estándar por modelo y escenario
    pruebas_wilcoxon.csv               pruebas de Wilcoxon pareadas entre modelos
    fig_exactitud.png                  exactitud por modelo (media ± desviación)
    fig_tiempo.png                     tiempo de entrenamiento (escala logarítmica)
    fig_kernel.png                     matriz de kernel cuántico (semilla 0)
    fig_perdida_vqc.png                curva de pérdida del VQC (semilla 0)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "results"

ORDEN = ["SVM", "MLP", "QSVM", "QSVM sin entrelaz.", "VQC", "VQC sin entrelaz."]
AZUL, NARANJA = "#257de0", "#f47230"           # clásico, cuántico
TEXTO, TEXTO2, GRID = "#1f2328", "#5b616b", "#e4e6ea"
ESC = {"A": "Escenario A (2 qubits)", "B": "Escenario B (4 qubits)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def color(m):
    return AZUL if m in ("SVM", "MLP") else NARANJA


def cargar():
    df = pd.concat([pd.read_csv(RES / f"resultados_{e}.csv") for e in ("A", "B")])
    return df


def resumen(df):
    g = df.groupby(["escenario", "modelo"])
    r = g.agg(acc_media=("acc", "mean"), acc_de=("acc", "std"), f1_media=("f1", "mean"),
              f1_de=("f1", "std"), t_train=("t_train", "mean"), t_pred=("t_pred", "mean"),
              qubits=("qubits", "first"), profundidad=("profundidad", "median"),
              cnot=("cnot", "median"), evaluaciones=("evaluaciones", "mean"),
              n=("acc", "size")).reset_index()
    r["orden"] = r["modelo"].map({m: i for i, m in enumerate(ORDEN)})
    r = r.sort_values(["escenario", "orden"]).drop(columns="orden")
    r.to_csv(RES / "resumen.csv", index=False)
    return r


def pruebas(df):
    """Prueba de Wilcoxon pareada por semilla para las comparaciones principales."""
    from scipy.stats import wilcoxon
    pares = [("SVM", "QSVM"), ("SVM", "MLP"), ("QSVM sin entrelaz.", "QSVM"), ("QSVM", "VQC"),
             ("VQC", "VQC sin entrelaz.")]
    filas = []
    for e in ("A", "B"):
        d = df[df.escenario == e].pivot(index="semilla", columns="modelo", values="acc")
        for a, b in pares:
            p = wilcoxon(d[a], d[b]).pvalue
            filas.append(dict(escenario=e, modelo_1=a, modelo_2=b,
                              diferencia_media=(d[a] - d[b]).mean(), p_valor=p))
    t = pd.DataFrame(filas)
    t.to_csv(RES / "pruebas_wilcoxon.csv", index=False)
    return t


def fig_exactitud(r):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(ORDEN))[::-1]
    for ax, e in zip(axes, ("A", "B")):
        d = r[r.escenario == e].set_index("modelo").loc[ORDEN]
        for yi, (m, fila) in zip(y, d.iterrows()):
            c = color(m)
            hueco = "sin entrelaz." in m
            ax.errorbar(fila.acc_media, yi, xerr=fila.acc_de, fmt="none", ecolor=c, elinewidth=2,
                        capsize=0)
            ax.plot(fila.acc_media, yi, "o", ms=8, mfc="white" if hueco else c, mec=c, mew=2)
            ax.text(min(fila.acc_media + fila.acc_de, 1.0) + 0.02, yi, f"{fila.acc_media:.2f}",
                    va="center", fontsize=8, color=TEXTO)
        ax.set_xlim(0.3, 1.08)
        ax.set_ylim(-1.0, len(ORDEN) - 0.5)
        ax.axvline(0.5, color=GRID, lw=1, ls="--")
        ax.set_title(ESC[e], fontsize=9, color=TEXTO, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ORDEN)
    for ax in axes:
        ax.text(0.51, -0.75, "azar", fontsize=7, color=TEXTO2)
    fig.supxlabel("Exactitud en el conjunto de prueba (media ± desviación estándar, 10 semillas)",
                  fontsize=8.5, color=TEXTO2)
    fig.tight_layout()
    fig.savefig(RES / "fig_exactitud.png", dpi=220)
    plt.close(fig)


def fig_tiempo(r):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(ORDEN))
    w = 0.38
    for k, e in enumerate(("A", "B")):
        d = r[r.escenario == e].set_index("modelo").loc[ORDEN]
        cols = [color(m) for m in ORDEN]
        ax.bar(x + (k - 0.5) * (w + 0.02), d.t_train, width=w, color=cols,
               alpha=1.0 if e == "B" else 0.45, edgecolor="white", linewidth=1)
        for xi, v in zip(x, d.t_train):
            etq = f"{v * 1000:.0f} ms" if v < 1 else f"{v:.1f} s"
            ax.text(xi + (k - 0.5) * (w + 0.02), v * 1.2, etq, ha="center", fontsize=6.5,
                    color=TEXTO)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ORDEN, fontsize=8)
    ax.set_ylabel("Tiempo de entrenamiento (s, log)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.set_ylim(top=60)
    ax.legend(handles=[Patch(color="#999999", alpha=0.45, label="Barra clara: escenario A (2 qubits)"),
                       Patch(color="#555555", label="Barra oscura: escenario B (4 qubits)")],
              frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "fig_tiempo.png", dpi=220)
    plt.close(fig)


def fig_kernel():
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.8))
    for ax, e in zip(axes, ("A", "B")):
        K = np.load(RES / f"kernel_{e}.npy")
        im = ax.imshow(K, cmap="Blues", vmin=0, vmax=1)
        fuera = K[~np.eye(len(K), dtype=bool)]
        ax.set_title(f"{ESC[e].split('(')[1][:-1]}\nmedia fuera de la diagonal: {fuera.mean():.2f}",
                     fontsize=7.5, color=TEXTO, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(im, ax=list(axes), fraction=0.04, pad=0.03)
    cb.set_label("Valor del kernel (parecido)", fontsize=7.5, color=TEXTO2)
    fig.savefig(RES / "fig_kernel.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_perdida():
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for e, ls in (("A", "--"), ("B", "-")):
        p = pd.read_csv(RES / f"perdida_vqc_{e}.csv")
        ax.plot(p.iteracion, p.perdida, color=NARANJA, lw=2, ls=ls, label=ESC[e].split(" (")[1][:-1])
    ax.set_xlabel("Iteración de COBYLA")
    ax.set_ylabel("Pérdida (entropía cruzada)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(RES / "fig_perdida_vqc.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    df = cargar()
    r = resumen(df)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
    print(pruebas(df).round(4).to_string(index=False))
    fig_exactitud(r)
    fig_tiempo(r)
    fig_kernel()
    fig_perdida()
