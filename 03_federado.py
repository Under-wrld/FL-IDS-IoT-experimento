"""Paso 3 (escenarios E1, E2 y E3): aprendizaje federado con FedAvg.

Idea general:
  - Los datos de entrenamiento se reparten entre N clientes (dispositivos IoT
    simulados). Cada cliente guarda sus datos y NUNCA los envia.
  - En cada ronda, el servidor manda el modelo global a todos los clientes.
    Cada cliente lo entrena 1 epoca con sus propios datos y devuelve SOLO los pesos.
  - El servidor promedia los pesos (FedAvg), dando mas peso a los clientes con
    mas datos, y ese promedio es el nuevo modelo global.

Repartos posibles:
  --reparto iid                  -> E1: al azar y en partes iguales
  --reparto dirichlet --alfa 0.5 -> E2: no-IID moderado
  --reparto dirichlet --alfa 0.1 -> E3: no-IID fuerte
  (cuanto mas chico es alfa, mas distinto es lo que ve cada cliente)

Uso:  python 03_federado.py --reparto iid --semilla 1
      python 03_federado.py --reparto dirichlet --alfa 0.5 --semilla 1
Salida en resultados/: curva por ronda, resultados por clase y la particion
(que filas recibio cada cliente), para que cualquiera pueda repetirlo.
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from comun import (EPOCAS_TOTALES, RESULTADOS, TASA_APRENDIZAJE, RedIDS,
                   cargar_datos, elegir_dispositivo, entrenar_una_epoca,
                   evaluar, fijar_semilla)

MIN_FILAS_POR_CLIENTE = 50   # un cliente sin datos no puede entrenar


# ---------------------------------------------------------------
# 1. Repartir los datos entre los clientes
# ---------------------------------------------------------------
def reparto_iid(y, n_clientes, rng):
    """Mezcla todas las filas al azar y las corta en n partes iguales."""
    indices = rng.permutation(len(y))
    return [np.sort(parte) for parte in np.array_split(indices, n_clientes)]


def reparto_dirichlet(y, n_clientes, alfa, rng):
    """Para cada clase, sortea que proporcion de sus filas recibe cada cliente.

    Las proporciones salen de una distribucion de Dirichlet con parametro alfa:
    alfa grande -> proporciones parecidas (casi IID);
    alfa chico  -> unos pocos clientes se quedan con casi toda la clase.
    Si algun cliente queda con menos de MIN_FILAS_POR_CLIENTE filas, se vuelve a sortear.
    """
    clases = np.unique(y)
    for _ in range(1000):
        partes = [[] for _ in range(n_clientes)]
        for c in clases:
            idx_c = rng.permutation(np.where(y == c)[0])
            proporciones = rng.dirichlet(alfa * np.ones(n_clientes))
            cortes = (np.cumsum(proporciones) * len(idx_c)).astype(int)[:-1]
            for cliente, trozo in enumerate(np.split(idx_c, cortes)):
                partes[cliente].extend(trozo.tolist())
        if min(len(p) for p in partes) >= MIN_FILAS_POR_CLIENTE:
            return [np.sort(np.array(p, dtype=np.int64)) for p in partes]
    raise SystemExit("No se logro un reparto valido; prueba otro alfa o menos clientes")


# ---------------------------------------------------------------
# 2. FedAvg: promedio ponderado de los pesos
# ---------------------------------------------------------------
def fedavg(pesos_clientes, filas_clientes):
    """Promedia los pesos de los clientes, ponderando por cuantas filas tiene cada uno."""
    total = sum(filas_clientes)
    promedio = copy.deepcopy(pesos_clientes[0])
    for nombre in promedio:
        promedio[nombre] = sum(p[nombre] * (n / total)
                               for p, n in zip(pesos_clientes, filas_clientes))
    return promedio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reparto", choices=["iid", "dirichlet"], required=True)
    p.add_argument("--alfa", type=float, default=0.5)
    p.add_argument("--clientes", type=int, default=10)
    p.add_argument("--semilla", type=int, default=1)
    a = p.parse_args()

    if a.reparto == "iid":
        escenario = "E1_iid"
    else:
        codigo = {0.5: "E2", 0.1: "E3"}.get(a.alfa, "Ex")   # Ex = otro alfa de prueba
        escenario = f"{codigo}_dirichlet{a.alfa:g}".replace(".", "p")
    nombre = f"{escenario}_semilla{a.semilla}"

    fijar_semilla(a.semilla)
    rng = np.random.default_rng(a.semilla)
    dispositivo = elegir_dispositivo()
    X_tr, y_tr, X_te, y_te, clases = cargar_datos()

    # --- Reparto ---
    if a.reparto == "iid":
        particion = reparto_iid(y_tr, a.clientes, rng)
    else:
        particion = reparto_dirichlet(y_tr, a.clientes, a.alfa, rng)

    # Tabla: cuantas filas de cada clase tiene cada cliente
    tabla = pd.DataFrame(
        [np.bincount(y_tr[idx], minlength=len(clases)) for idx in particion],
        columns=clases, index=[f"cliente_{i + 1}" for i in range(a.clientes)])
    RESULTADOS.mkdir(exist_ok=True)
    tabla.to_csv(RESULTADOS / f"{nombre}_particion_conteos.csv")
    np.savez_compressed(RESULTADOS / f"{nombre}_particion_indices.npz",
                        **{f"cliente_{i + 1}": idx for i, idx in enumerate(particion)})
    print(f"{nombre} | {a.clientes} clientes | {dispositivo}")
    print("Filas por cliente y clase:")
    print(tabla.to_string())

    # Datos de cada cliente (se quedan "en el cliente")
    X_tr_t, y_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    datos_clientes = [(X_tr_t[idx], y_tr_t[idx]) for idx in particion]
    filas_clientes = [len(idx) for idx in particion]
    X_te_t, y_te_t = torch.from_numpy(X_te), torch.from_numpy(y_te)

    # --- Entrenamiento federado ---
    modelo_global = RedIDS(X_tr.shape[1], len(clases)).to(dispositivo)
    generador = torch.Generator().manual_seed(a.semilla)
    curva = []
    inicio = time.time()
    for ronda in range(1, EPOCAS_TOTALES + 1):
        pesos_clientes = []
        for X_c, y_c in datos_clientes:
            modelo_local = copy.deepcopy(modelo_global)          # 1. recibe el modelo global
            opt = torch.optim.Adam(modelo_local.parameters(), lr=TASA_APRENDIZAJE)
            entrenar_una_epoca(modelo_local, X_c, y_c, dispositivo, opt, generador)  # 2. entrena local
            pesos_clientes.append(modelo_local.state_dict())     # 3. envia solo los pesos
        modelo_global.load_state_dict(fedavg(pesos_clientes, filas_clientes))  # 4. servidor promedia

        m, pred = evaluar(modelo_global, X_te_t, y_te_t, dispositivo)
        curva.append({"ronda": ronda, **m})
        print(f"  ronda {ronda:2d}: exactitud {m['exactitud']:.4f} | F1 macro {m['f1_macro']:.4f}")

    pd.DataFrame(curva).to_csv(RESULTADOS / f"{nombre}_curva.csv", index=False)
    informe = classification_report(y_te, pred, target_names=clases,
                                    output_dict=True, zero_division=0)
    pd.DataFrame(informe).T.to_csv(RESULTADOS / f"{nombre}_por_clase.csv")
    # Matriz de confusion: filas = clase real, columnas = clase predicha
    matriz = confusion_matrix(y_te, pred, labels=list(range(len(clases))))
    pd.DataFrame(matriz, index=clases, columns=clases).to_csv(
        RESULTADOS / f"{nombre}_matriz_confusion.csv")
    print(f"\nTiempo: {time.time() - inicio:.0f} s")
    print(classification_report(y_te, pred, target_names=clases, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
