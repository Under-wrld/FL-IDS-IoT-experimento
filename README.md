# Efecto del reparto de datos en un IDS federado para IoT

Código, repartos y resultados del experimento del artículo *Efecto del reparto de datos entre dispositivos en un sistema de detección de intrusiones con aprendizaje federado para redes IoT* (Sebastian Jesus Negrete Gonzales, Universidad Mayor de San Simón, 2026).

El experimento compara un IDS entrenado de forma centralizada con el mismo modelo entrenado con aprendizaje federado (FedAvg, 10 clientes) bajo tres repartos de datos: IID, no-IID moderado (Dirichlet α = 0,5) y no-IID fuerte (Dirichlet α = 0,1), con las semillas 1, 2 y 3.

## Contenido

| Ruta | Qué contiene |
| --- | --- |
| `comun.py` | Configuración, modelo (MLP 39-64-32-8), semilla, entrenamiento y evaluación |
| `00_verificar_entorno.py` | Comprueba librerías y GPU |
| `01_preparar_datos.py` | Lee CICIoT2023, agrupa 34 tipos de tráfico en 8 clases, submuestrea, separa 80/20 y escala |
| `02_centralizado.py` | Escenario E0 (centralizado) |
| `03_federado.py` | Escenarios E1, E2 y E3 (FedAvg con reparto IID o Dirichlet) |
| `04_resumen.py` | Tablas y figuras de resumen |
| `datos/preparados/archivos_leidos.csv` | Archivos CSV de CICIoT2023 que se leyeron de cada carpeta |
| `datos/preparados/resumen_clases.csv` | Filas por clase en entrenamiento y prueba |
| `resultados/*_particion_indices.npz` | Índices exactos de las filas de cada cliente, por escenario y semilla |
| `resultados/*_particion_conteos.csv` | Filas por cliente y clase |
| `resultados/*_curva.csv`, `*_por_clase.csv`, `*_matriz_confusion.csv` | Métricas por ronda, por clase y matrices de confusión de cada corrida |
| `resultados/resumen/` | Tablas y figuras usadas en el artículo |

Los datos de CICIoT2023 no se incluyen. Se descargan desde la página oficial del Canadian Institute for Cybersecurity (versión de 309 archivos CSV en 34 carpetas, 39 atributos) y se colocan en `datos/crudos/`, con cualquier estructura de subcarpetas.

## Cómo repetir el experimento

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# PyTorch con CUDA: usar el comando de https://pytorch.org/get-started/locally/
python 00_verificar_entorno.py
python 01_preparar_datos.py
foreach ($s in 1,2,3) {
  python 02_centralizado.py --semilla $s
  python 03_federado.py --reparto iid --semilla $s
  python 03_federado.py --reparto dirichlet --alfa 0.5 --semilla $s
  python 03_federado.py --reparto dirichlet --alfa 0.1 --semilla $s
}
python 04_resumen.py
```

Entorno usado: Python 3.12, PyTorch 2.15 (CUDA 13.4), scikit-learn 1.9, pandas 3.1, NVIDIA GeForce RTX 3070 Laptop GPU, 32 GB de RAM. Dos ejecuciones completas dieron medias y desviaciones idénticas hasta el cuarto decimal.

## Cita

Negrete Gonzales, S. J. (2026). *Efecto del reparto de datos entre dispositivos en un sistema de detección de intrusiones con aprendizaje federado para redes IoT: código y resultados* (Versión 1.0) [Software y conjunto de datos]. Zenodo. https://doi.org/10.5281/zenodo.24789081

Código también disponible en GitHub: https://github.com/Under-wrld/FL-IDS-IoT-experimento

## Licencia

Código bajo licencia MIT (ver `LICENSE`). El conjunto de datos CICIoT2023 pertenece a sus autores y se rige por sus propias condiciones de uso.
