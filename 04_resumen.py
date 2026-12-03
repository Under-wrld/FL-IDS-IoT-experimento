"""Paso 4: junta los resultados de todas las corridas en tablas y figuras.

Lee resultados/*_curva.csv y resultados/*_por_clase.csv y genera:
  resultados/resumen/tabla_metricas.csv   media y desviacion por escenario (ultima ronda)
  resultados/resumen/tabla_recall_clase.csv recall medio por clase y escenario
  resultados/resumen/fig_curvas_f1.png    F1 macro por ronda/epoca, cada escenario
  resultados/resumen/fig_particiones.png  cuantas filas de cada clase tiene cada cliente
  resultados/resumen/fig_matrices_confusion.png  a que clase se confunde cada clase real

Uso:  python 04_resumen.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import RESULTADOS

NOMBRES = {"E0": "E0 centralizado", "E1": "E1 FL IID",
           "E2": "E2 FL no-IID (α=0,5)", "E3": "E3 FL no-IID (α=0,1)"}
PATRON = re.compile(r"^(E\w?)\w*?_semilla(\d+)_(curva|por_clase)\.csv$")


def main():
    salida = RESULTADOS / "resumen"
    salida.mkdir(parents=True, exist_ok=True)

    filas, recalls, curvas = [], [], []
    for f in sorted(RESULTADOS.glob("E*_semilla*_*.csv")):
        m = PATRON.match(f.name)
        if not m:
            continue
        esc, semilla, tipo = m.group(1), int(m.group(2)), m.group(3)
        df = pd.read_csv(f, index_col=0 if tipo == "por_clase" else None)
        if tipo == "curva":
            df["escenario"], df["semilla"] = esc, semilla
            df = df.rename(columns={"epoca": "paso", "ronda": "paso"})
            curvas.append(df)
            ultima = df.iloc[-1]
            filas.append({"escenario": esc, "semilla": semilla,
                          "exactitud": ultima["exactitud"], "f1_macro": ultima["f1_macro"]})
        else:
            clases = [c for c in df.index if c not in ("accuracy", "macro avg", "weighted avg")]
            for c in clases:
                recalls.append({"escenario": esc, "semilla": semilla, "clase": c,
                                "recall": df.loc[c, "recall"], "f1": df.loc[c, "f1-score"]})

    if not filas:
        raise SystemExit("No hay resultados todavia. Corre 02_centralizado.py y 03_federado.py")

    met = pd.DataFrame(filas)
    tabla = met.groupby("escenario").agg(
        corridas=("semilla", "count"),
        exactitud_media=("exactitud", "mean"), exactitud_desv=("exactitud", "std"),
        f1_macro_media=("f1_macro", "mean"), f1_macro_desv=("f1_macro", "std"))
    tabla["brecha_exactitud_menos_f1"] = tabla["exactitud_media"] - tabla["f1_macro_media"]
    tabla.insert(0, "nombre", [NOMBRES.get(e, e) for e in tabla.index])
    tabla.round(4).to_csv(salida / "tabla_metricas.csv")
    print("Metricas en la ultima ronda/epoca (media y desviacion entre semillas):")
    print(tabla.round(4).to_string())

    if recalls:
        rec = (pd.DataFrame(recalls).groupby(["clase", "escenario"])["recall"].mean()
               .unstack("escenario"))
        rec.round(4).to_csv(salida / "tabla_recall_clase.csv")
        print("\nRecall medio por clase:")
        print(rec.round(4).to_string())

    # Figura 1: curvas de F1 macro
    cur = pd.concat(curvas)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for esc, g in cur.groupby("escenario"):
        prom = g.groupby("paso")["f1_macro"].agg(["mean", "min", "max"])
        ax.plot(prom.index, prom["mean"], label=NOMBRES.get(esc, esc), linewidth=2)
        ax.fill_between(prom.index, prom["min"], prom["max"], alpha=0.15)
    ax.set_xlabel("Época (centralizado) o ronda (federado)")
    ax.set_ylabel("F1 macro en el conjunto de prueba")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(salida / "fig_curvas_f1.png", dpi=200)

    # Figura 2: particiones (semilla 1) de cada escenario federado
    conteos = sorted(RESULTADOS.glob("E*_semilla1_particion_conteos.csv"))
    if conteos:
        fig, ejes = plt.subplots(1, len(conteos), figsize=(5 * len(conteos), 4.2), squeeze=False)
        for ax, f in zip(ejes[0], conteos):
            t = pd.read_csv(f, index_col=0)
            proporcion = t.div(t.sum(axis=1), axis=0)
            im = ax.imshow(proporcion.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(t.shape[1]), t.columns, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(t.shape[0]), [i.replace("cliente_", "C") for i in t.index], fontsize=8)
            ax.set_title(NOMBRES.get(f.name[:2], f.name[:2]))
        fig.colorbar(im, ax=ejes[0].tolist(), label="Proporción de las filas del cliente")
        fig.savefig(salida / "fig_particiones.png", dpi=200, bbox_inches="tight")


    # Figura 3: matrices de confusion (suma de las semillas, en proporcion por fila)
    matrices = {}
    for f in sorted(RESULTADOS.glob("E*_semilla*_matriz_confusion.csv")):
        esc = f.name[:2]
        t = pd.read_csv(f, index_col=0)
        matrices[esc] = t if esc not in matrices else matrices[esc] + t
    if matrices:
        fig, ejes = plt.subplots(1, len(matrices), figsize=(4.6 * len(matrices) + 1.5, 4.8),
                                 squeeze=False, sharey=True,
                                 gridspec_kw={"wspace": 0.08})
        for ax, (esc, t) in zip(ejes[0], sorted(matrices.items())):
            prop = t.div(t.sum(axis=1), axis=0)
            prop.round(4).to_csv(salida / f"matriz_confusion_{esc}.csv")
            im = ax.imshow(prop.values, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(t.shape[1]), t.columns, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(t.shape[0]), t.index, fontsize=8)
            ax.tick_params(axis="y", labelleft=(ax is ejes[0][0]))  # nombres solo en la primera
            ax.set_xlabel("Clase predicha", fontsize=9)
            ax.set_title(NOMBRES.get(esc, esc))
            for i in range(t.shape[0]):
                for j in range(t.shape[1]):
                    if prop.values[i, j] >= 0.05:
                        ax.text(j, i, f"{prop.values[i, j]:.2f}", ha="center", va="center",
                                fontsize=6, color="white" if prop.values[i, j] > 0.5 else "black")
        ejes[0][0].set_ylabel("Clase real", fontsize=9)
        fig.colorbar(im, ax=ejes[0].tolist(), label="Proporción de la clase real")
        fig.savefig(salida / "fig_matrices_confusion.png", dpi=200, bbox_inches="tight")

    print(f"\nListo. Tablas y figuras en {salida}")


if __name__ == "__main__":
    main()
