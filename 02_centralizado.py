"""Paso 2 (escenario E0): entrenamiento centralizado.

Todos los datos de entrenamiento estan en un solo lugar. Es la referencia:
el mejor resultado que se podria esperar si no hubiera que proteger los datos.

Uso:  python 02_centralizado.py --semilla 1
Salida: resultados/E0_semilla1_curva.csv y resultados/E0_semilla1_por_clase.csv
"""
import argparse
import time

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from comun import (EPOCAS_TOTALES, RESULTADOS, TASA_APRENDIZAJE, RedIDS,
                   cargar_datos, elegir_dispositivo, entrenar_una_epoca,
                   evaluar, fijar_semilla)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--semilla", type=int, default=1)
    semilla = p.parse_args().semilla

    fijar_semilla(semilla)
    dispositivo = elegir_dispositivo()
    X_tr, y_tr, X_te, y_te, clases = cargar_datos()
    X_tr, y_tr = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    X_te, y_te = torch.from_numpy(X_te), torch.from_numpy(y_te)

    modelo = RedIDS(X_tr.shape[1], len(clases)).to(dispositivo)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=TASA_APRENDIZAJE)
    generador = torch.Generator().manual_seed(semilla)

    print(f"E0 centralizado | semilla {semilla} | {dispositivo} | "
          f"{len(X_tr):,} filas de entrenamiento")
    curva = []
    inicio = time.time()
    for epoca in range(1, EPOCAS_TOTALES + 1):
        entrenar_una_epoca(modelo, X_tr, y_tr, dispositivo, optimizador, generador)
        m, pred = evaluar(modelo, X_te, y_te, dispositivo)
        curva.append({"epoca": epoca, **m})
        print(f"  epoca {epoca:2d}: exactitud {m['exactitud']:.4f} | F1 macro {m['f1_macro']:.4f}")

    RESULTADOS.mkdir(exist_ok=True)
    pd.DataFrame(curva).to_csv(RESULTADOS / f"E0_semilla{semilla}_curva.csv", index=False)
    informe = classification_report(y_te.numpy(), pred, target_names=clases,
                                    output_dict=True, zero_division=0)
    pd.DataFrame(informe).T.to_csv(RESULTADOS / f"E0_semilla{semilla}_por_clase.csv")
    # Matriz de confusion: filas = clase real, columnas = clase predicha
    matriz = confusion_matrix(y_te.numpy(), pred, labels=list(range(len(clases))))
    pd.DataFrame(matriz, index=clases, columns=clases).to_csv(
        RESULTADOS / f"E0_semilla{semilla}_matriz_confusion.csv")
    print(f"\nTiempo: {time.time() - inicio:.0f} s")
    print(classification_report(y_te.numpy(), pred, target_names=clases, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
