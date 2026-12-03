"""Piezas compartidas por todos los scripts del experimento.

Aqui estan: la configuracion general, el modelo (una red neuronal pequena),
la funcion para fijar la semilla y la funcion que evalua el modelo.
"""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score

# ---------------------------------------------------------------
# Rutas (relativas a la carpeta "experimento")
# ---------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
DATOS_CRUDOS = CARPETA / "datos" / "crudos"          # aqui van los CSV de CICIoT2023
DATOS_PREPARADOS = CARPETA / "datos" / "preparados"  # salida de 01_preparar_datos.py
RESULTADOS = CARPETA / "resultados"

# ---------------------------------------------------------------
# Hiperparametros comunes (iguales para el centralizado y el federado)
# ---------------------------------------------------------------
TAM_LOTE = 256        # cuantas filas se usan en cada paso de entrenamiento
TASA_APRENDIZAJE = 0.001
EPOCAS_TOTALES = 30   # centralizado: 30 epocas | federado: 30 rondas x 1 epoca local


def fijar_semilla(semilla: int) -> None:
    """Hace que el azar sea repetible: misma semilla, mismos resultados."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def elegir_dispositivo() -> torch.device:
    """Usa la GPU si esta disponible; si no, la CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RedIDS(nn.Module):
    """Perceptron multicapa: entradas -> 64 -> 32 -> numero de clases."""

    def __init__(self, n_entradas: int, n_clases: int):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(n_entradas, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_clases),
        )

    def forward(self, x):
        return self.capas(x)


def cargar_datos():
    """Lee el archivo que genero 01_preparar_datos.py."""
    archivo = DATOS_PREPARADOS / "datos.npz"
    if not archivo.exists():
        raise SystemExit(f"No existe {archivo}. Primero corre 01_preparar_datos.py")
    d = np.load(archivo, allow_pickle=False)
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"], list(d["clases"])


def entrenar_una_epoca(modelo, X, y, dispositivo, optimizador, generador):
    """Recorre una vez todos los datos (X, y) en lotes y ajusta el modelo."""
    modelo.train()
    perdida_fn = nn.CrossEntropyLoss()
    orden = torch.randperm(len(X), generator=generador)
    for inicio in range(0, len(X), TAM_LOTE):
        idx = orden[inicio:inicio + TAM_LOTE]
        xb, yb = X[idx].to(dispositivo), y[idx].to(dispositivo)
        optimizador.zero_grad()
        perdida = perdida_fn(modelo(xb), yb)
        perdida.backward()
        optimizador.step()


@torch.no_grad()
def evaluar(modelo, X, y, dispositivo):
    """Devuelve exactitud, F1 macro y las predicciones sobre el conjunto de prueba."""
    modelo.eval()
    preds = []
    for inicio in range(0, len(X), 8192):
        preds.append(modelo(X[inicio:inicio + 8192].to(dispositivo)).argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    real = y.numpy()
    return {
        "exactitud": accuracy_score(real, pred),
        "f1_macro": f1_score(real, pred, average="macro", zero_division=0),
    }, pred
