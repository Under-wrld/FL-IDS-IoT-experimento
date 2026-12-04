import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from comun import DATOS_CRUDOS, DATOS_PREPARADOS

SEMILLA_DATOS = 42
MAX_POR_CLASE = 60_000
MAX_POR_ETIQUETA = 60_000

CLASES = ["Benigno", "DDoS", "DoS", "Mirai", "Reconocimiento",
          "Suplantacion", "Web", "FuerzaBruta"]


def agrupar(etiqueta: str) -> str:
    """Convierte una etiqueta original de CICIoT2023 en una de las 8 clases."""
    e = etiqueta.strip().lower()
    if e.startswith("benign"):
        return "Benigno"
    if e.startswith("ddos"):
        return "DDoS"
    if e.startswith("dos"):
        return "DoS"
    if e.startswith("mirai"):
        return "Mirai"
    if e.startswith("recon") or e.startswith("vulnerabilityscan"):
        return "Reconocimiento"
    if "spoofing" in e:
        return "Suplantacion"
    if e.startswith(("sqlinjection", "xss", "backdoor", "browserhijacking",
                     "commandinjection", "uploading")):
        return "Web"
    if "bruteforce" in e:
        return "FuerzaBruta"
    return "DESCONOCIDA"


def main():
    archivos = sorted(DATOS_CRUDOS.rglob("*.csv"))
    if not archivos:
        raise SystemExit(f"No hay archivos .csv en {DATOS_CRUDOS} ni en sus subcarpetas")

    por_etiqueta = {}
    for a in archivos:
        por_etiqueta.setdefault(a.parent.name, []).append(a)
    print(f"Encontrados {len(archivos)} archivos CSV de {len(por_etiqueta)} tipos de trafico\n")

    rng = np.random.default_rng(SEMILLA_DATOS)
    partes, registro = [], []
    for etiqueta in sorted(por_etiqueta):
        lista = por_etiqueta[etiqueta]
        orden = rng.permutation(len(lista))
        filas, usados = 0, []
        for i in orden:
            if filas >= MAX_POR_ETIQUETA:
                break
            df_a = pd.read_csv(lista[i])
            df_a["label"] = etiqueta
            partes.append(df_a)
            filas += len(df_a)
            usados.append(lista[i].name)
        registro.append({"etiqueta": etiqueta, "archivos_leidos": len(usados),
                         "archivos_disponibles": len(lista), "filas_leidas": filas,
                         "archivos": ";".join(usados)})
        print(f"  {etiqueta:28s} {len(usados):2d}/{len(lista):2d} archivos, {filas:,} filas")
    df = pd.concat(partes, ignore_index=True)
    col_etiqueta = "label"

    df["clase"] = df[col_etiqueta].map(agrupar)
    desconocidas = df.loc[df["clase"] == "DESCONOCIDA", col_etiqueta].unique()
    if len(desconocidas):
        raise SystemExit(f"Etiquetas sin grupo (avisar para corregir): {desconocidas}")

    atributos = [c for c in df.columns
                 if c not in (col_etiqueta, "clase") and pd.api.types.is_numeric_dtype(df[c])]
    df[atributos] = df[atributos].replace([np.inf, -np.inf], np.nan)
    antes = len(df)
    df = df.dropna(subset=atributos)
    print(f"\nFilas con valores vacios o infinitos eliminadas: {antes - len(df):,}")

    df = pd.concat([
        g.sample(n=min(len(g), MAX_POR_CLASE), random_state=SEMILLA_DATOS)
        for _, g in df.groupby("clase")
    ])

    X = df[atributos].to_numpy(dtype=np.float32)
    y = df["clase"].map({c: i for i, c in enumerate(CLASES)}).to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA_DATOS)

    escalador = StandardScaler().fit(X_train)
    X_train = escalador.transform(X_train).astype(np.float32)
    X_test = escalador.transform(X_test).astype(np.float32)

    DATOS_PREPARADOS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATOS_PREPARADOS / "datos.npz",
                        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                        clases=np.array(CLASES), atributos=np.array(atributos))

    resumen = pd.DataFrame({
        "clase": CLASES,
        "entrenamiento": np.bincount(y_train, minlength=len(CLASES)),
        "prueba": np.bincount(y_test, minlength=len(CLASES)),
    })
    resumen.to_csv(DATOS_PREPARADOS / "resumen_clases.csv", index=False)
    pd.DataFrame(registro).to_csv(DATOS_PREPARADOS / "archivos_leidos.csv", index=False)
    print(f"\nAtributos usados: {len(atributos)}")
    print(resumen.to_string(index=False))
    print(f"\nListo. Archivos guardados en {DATOS_PREPARADOS}")


if __name__ == "__main__":
    main()
