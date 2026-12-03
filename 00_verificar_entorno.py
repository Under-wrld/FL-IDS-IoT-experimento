"""Paso 0: comprueba que Python, las librerias y la GPU funcionan."""
import sys

import numpy, pandas, sklearn, matplotlib, torch

print("Python      :", sys.version.split()[0])
print("numpy       :", numpy.__version__)
print("pandas      :", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("matplotlib  :", matplotlib.__version__)
print("PyTorch     :", torch.__version__)
print("CUDA activo :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         :", torch.cuda.get_device_name(0))
else:
    print("AVISO: PyTorch no ve la GPU. Revisa que instalaste la version con CUDA.")
