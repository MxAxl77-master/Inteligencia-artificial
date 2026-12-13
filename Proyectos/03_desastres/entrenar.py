import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix
from dataset_ampliado import verificar, inventario, DATOS
from redes import BASE, CLASES, GRUPOS, ResNet50, iniciar, leer, preparar
from informe import generar

@torch.no_grad()
def extraer(filas):
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = ResNet50().to(dispositivo)
    datos = []
    for i in range(0, len(filas), 16):
        fotos = [leer(DATOS / f["ruta"]) for f in filas[i:i+16]]
        datos.append(modelo(preparar(fotos).to(dispositivo)).cpu())
        if i % 400 == 0:
            print(i, "de", len(filas), flush=True)
    return torch.cat(datos)

def ajustar(x, y, pesos, entrenamiento, validacion):
    torch.manual_seed(42)
    red = nn.Linear(2048, len(CLASES))
    opt = torch.optim.AdamW(red.parameters(), lr=.018)
    historial = []
    minimo = float("inf")
    for epoca in range(1, 21):
        for idx in entrenamiento[torch.randperm(len(entrenamiento))].split(64):
            opt.zero_grad()
            errores = nn.functional.cross_entropy(red(x[idx]), y[idx], reduction="none")
            error = (errores * pesos[idx]).sum() / pesos[idx].sum()
            error.backward()
            opt.step()
        fila = {"epoca": epoca}
        with torch.no_grad():
            for sufijo, idx in [("", entrenamiento), ("_val", validacion)]:
                salida = red(x[idx])
                fila["perdida"+sufijo] = nn.functional.cross_entropy(salida,y[idx]).item()
                fila["exactitud"+sufijo] = (salida.argmax(1)==y[idx]).float().mean().item()
        historial.append(fila)
        if fila["perdida_val"] < minimo:
            minimo = fila["perdida_val"]
            mejor = epoca
            estado = copy.deepcopy(red.state_dict())
    red.load_state_dict(estado)
    return minimo, mejor, red, historial

def entrenar(filas, x, destino):
    destino.mkdir(parents=True, exist_ok=True)
    rutas = [Path(f["ruta"]) for f in filas]
    y = torch.tensor([CLASES.index(p.parts[1]) for p in rutas])
    grupos = [torch.tensor([i for i,p in enumerate(rutas) if p.parts[0]==g]) for g in GRUPOS]
    entrenamiento, val, prueba = grupos
    opciones = []
    for factor in (1., .25, .1, .025):
        pesos = torch.tensor([1. if f["coleccion"] in ("XWOD","NOAA") else factor for f in filas])
        masa = torch.bincount(y[entrenamiento], weights=pesos[entrenamiento])
        pesos *= len(entrenamiento) / (len(CLASES) * masa[y])
        perdida, epoca, red, historial = ajustar(x, y, pesos, entrenamiento, val)
        opciones.append((perdida, factor, epoca, red, historial))
        print(factor, perdida, epoca)
    _, factor, epoca, red, historial = min(opciones, key=lambda o:o[0])
    torch.save(dict(pesos=red.state_dict(), clases=list(CLASES)), destino / "resnet.pt")
    with torch.no_grad():
        prob = red(x[prueba]).softmax(1).numpy()
    real = y[prueba].numpy()
    pred = prob.argmax(1)
    reporte = classification_report(real,pred,target_names=CLASES,output_dict=True,zero_division=0)
    resumen = dict(metodo="resnet", clases=CLASES, epoca_elegida=epoca, exactitud=float((real==pred).mean()),
        cantidades={g:y[idx].bincount().tolist() for g,idx in zip(GRUPOS,grupos)},
        matriz=confusion_matrix(real,pred).tolist(), reporte=reporte, historial=historial,
        peso_fuentes_adicionales=factor, validacion=[o[:3] for o in opciones])
    (destino/"resnet.json").write_text(json.dumps(resumen,indent=2),encoding="utf8")
    with (destino/"prueba.csv").open("w",encoding="utf8",newline="") as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(["archivo","real","prediccion","confianza",*CLASES])
        for i,r,p,v in zip(prueba,real,pred,prob):
            tabla.writerow([rutas[int(i)].as_posix(),CLASES[r],CLASES[p],float(v.max()),*v.tolist()])
    generar([resumen],destino)
    print("Prueba",int((real==pred).sum()),len(real),resumen["matriz"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--salida",type=Path,default=BASE/"salidas/nuevo")
    args = parser.parse_args()
    if args.salida.exists() and any(args.salida.iterdir()):
        parser.error("Elige una carpeta vacía.")
    iniciar()
    verificar()
    filas = inventario()
    entrenar(filas,extraer(filas),args.salida)
