import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
DATOS = BASE / "dataset_6000"
CLASES = {"tornado", "tsunami", "incendio", "terremoto", "inundacion"}


def inventario():
    with (BASE / "fuentes_6000.csv").open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    por_ruta = {fila["ruta"]: fila for fila in filas}
    if len(filas) != 6000 or len(por_ruta) != 6000 or len({f["sha256_jpg"] for f in filas}) != 6000:
        raise ValueError("Hay rutas o huellas duplicadas o faltan imágenes.")
    cantidades = Counter()
    for fila in filas:
        ruta = Path(fila["ruta"])
        if ruta.is_absolute() or len(ruta.parts) != 3 or ruta.suffix != ".jpg" or ".." in ruta.parts:
            raise ValueError("Ruta no válida.")
        grupo, clase, _ = ruta.parts
        if grupo not in {"entrenamiento", "validacion", "prueba"} or clase not in CLASES:
            raise ValueError("Partición o clase no válida.")
        if fila["modo"] != "clasico" and grupo != "entrenamiento":
            raise ValueError("Una ampliación se filtró en evaluación.")
        if fila["modo"] == "aumento":
            padre = por_ruta[fila["origen"]]
            if padre["modo"] != "clasico" or Path(padre["ruta"]).parent != ruta.parent:
                raise ValueError("La imagen original del aumento pertenece a otro grupo.")
        cantidades[clase] += 1
    if cantidades != Counter({c: 1200 for c in CLASES}):
        raise ValueError("Cada clase necesita 1,200 archivos.")
    print(cantidades, Counter(f["modo"] for f in filas))
    return filas


def verificar(exportar=None, importar=None):
    filas = inventario()
    if importar and DATOS.exists():
        raise ValueError("Ya existe dataset_6000. Se conserva sin cambios.")
    if not importar:
        reales = {x.relative_to(DATOS).as_posix() for x in DATOS.glob("*/*/*") if x.is_file()}
        if reales != {x["ruta"] for x in filas}:
            raise ValueError("El inventario y el contenido de dataset_6000 difieren.")
    paquete = ZipFile(importar, "r") if importar else (ZipFile(exportar, "x") if exportar else None)
    try:
        for f in filas:
            ruta = DATOS / f["ruta"]
            jpg = paquete.read(f["ruta"]) if importar else ruta.read_bytes()
            if hashlib.sha256(jpg).hexdigest() != f["sha256_jpg"]:
                raise ValueError(f"Contenido distinto al inventario en {ruta}")
            if exportar:
                paquete.writestr(f["ruta"], jpg)
        if importar:

            for f in filas:
                ruta = DATOS / f["ruta"]
                ruta.parent.mkdir(parents=True, exist_ok=True)
                with ruta.open("xb") as salida:
                    salida.write(paquete.read(f["ruta"]))
    finally:
        if paquete:
            paquete.close()
    print("6,000 imágenes verificadas con SHA-256.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modo = p.add_mutually_exclusive_group()
    modo.add_argument("--exportar", type=Path)
    modo.add_argument("--importar", type=Path)
    args = p.parse_args()
    verificar(args.exportar, args.importar)
