import argparse
import csv
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

import rostros as r
from yunet import YuNet


def seleccionar(video, detector, vistos, omisiones):
    cap = cv.VideoCapture(str(video))
    fps = cap.get(cv.CAP_PROP_FPS)
    muestras = []
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"No se pudo leer {video}.")
    paso = max(1, round(fps / 8))
    n = 0
    try:
        while cap.grab():
            i = n
            n += 1
            if i % paso or any(a <= i/fps <= b for a, b in omisiones):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            caras = list(detector.regiones(frame))
            if len(caras) != 1:
                continue
            caja, cara = caras[0]
            clave = hashlib.sha256(cara.tobytes()).hexdigest()
            if clave not in vistos:
                vistos.add(clave)
                nitidez = cv.Laplacian(cara, cv.CV_32F).var()
                muestras.append((nitidez, i, i/fps, clave, cara))
    finally:
        cap.release()
    if len(muestras) < 200:
        raise ValueError(f"{video.name} solo produjo {len(muestras)} recortes únicos de una cara.")

    cortes = np.linspace(0, len(muestras), 201, dtype=int)
    seleccion = [max(muestras[a:b], key=lambda x: x[0]) for a, b in zip(cortes, cortes[1:])]
    return seleccion, len(muestras)


def preparar(alias, revision, omitir):
    detector = YuNet(r.SALIDA)
    lote = revision / alias
    lote.mkdir(parents=True, exist_ok=False)
    for grupo in r.CUPO:
        (lote / grupo).mkdir()
    vistos = {p.stem for p in r.DATASET.glob("*/*/*.png")}
    videos = set()
    with (lote / "origen.csv").open("w", newline="", encoding="utf-8") as f, \
            (revision / "videos.csv").open("w", newline="", encoding="utf-8") as resumen:
        out, tabla = csv.writer(f), csv.writer(resumen)
        out.writerow(["grupo", "video", "fotograma", "segundo", "archivo", "sesion"])
        tabla.writerow(["video", "grupo", "candidatos", "elegidos", "sha256"])
        for sufijo in ("1", "2", "3", "4", "prueba"):
            grupo = "prueba" if sufijo == "prueba" else "entrenamiento"
            video = r.BASE / "fuentes" / f"{alias}_{sufijo}.mp4"
            sha = r.huella_video(video)
            if sha in videos or (r.DATASET / f"video_{sha}.txt").exists():
                raise ValueError(f"El video {video.name} está repetido o ya se registró.")
            videos.add(sha)
            intervalos = [(float(a), float(b)) for num, a, b in omitir if num == sufijo]
            seleccion, total = seleccionar(video, detector, vistos, intervalos)
            tabla.writerow([video.name, grupo, total, len(seleccion), sha])
            miniaturas = []
            for _, num, segundo, clave, cara in seleccion:
                ruta = lote / grupo / (clave + ".png")
                ruta.write_bytes(cv.imencode(".png", cara)[1].tobytes())
                out.writerow([grupo, video.name, num, round(segundo, 4), ruta.name, video.stem])
                miniaturas.append(cv.resize(cara, (46, 46), interpolation=cv.INTER_AREA))
            hoja = np.vstack([np.hstack(miniaturas[i:i+20]) for i in range(0, 200, 20)])
            (revision / f"{sufijo}.jpg").write_bytes(cv.imencode(".jpg", hoja)[1].tobytes())
            print(video.name, total, "candidatos,", len(seleccion), "elegidos", flush=True)
    print("Revisa las cinco hojas antes de usar --incorporar.", revision)


def incorporar(alias, revision):
    lote = revision / alias
    with (revision / "videos.csv").open(encoding="utf-8", newline="") as f:
        videos = list(csv.DictReader(f))
    if len(videos) != 5 or len({v["sha256"] for v in videos}) != 5:
        raise ValueError("Hace falta revisar cinco videos distintos.")
    for v in videos:
        origen = r.BASE / "fuentes" / Path(v["video"]).name
        if r.huella_video(origen) != v["sha256"] or (r.DATASET / f"video_{v['sha256']}.txt").exists():
            raise ValueError(f"Fuente cambiada o ya registrada, revisa {origen.name}.")
    for grupo, n in r.CUPO.items():
        fotos = list((lote / grupo).glob("*.png"))
        if len(fotos) != n or any(hashlib.sha256(r.leer(p).tobytes()).hexdigest() != p.stem for p in fotos):
            raise ValueError(f"Revisa los recortes del grupo {grupo}.")
    lote.rename(r.DATASET / alias)
    for v in videos:
        r.asociar_video(r.BASE / "fuentes" / Path(v["video"]).name, r.DATASET / alias / v["grupo"])
    r.estado()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("alias")
    p.add_argument("--incorporar", action="store_true")
    p.add_argument("--omitir", nargs=3, action="append", metavar=("CLIP", "INICIO", "FIN"),
                   default=[], help="Intervalo en segundos para descartar una toma al preparar")
    p.add_argument("--revision", type=int, default=1, help="Número de selección para revisar otra propuesta")
    args = p.parse_args()
    cv.setNumThreads(3)
    try:
        r.DATASET.mkdir(exist_ok=True)
        marca = r.DATASET / "detector.txt"
        if not marca.exists():
            marca.write_text("yunet", encoding="utf8")
        r.validar_nombre(args.alias)
        if (r.DATASET / args.alias).exists():
            raise ValueError("Este alias ya tiene datos. No se sobrescribirán.")
        if (r.DATASET / "detector.txt").read_text().strip() != "yunet":
            raise ValueError("Este flujo requiere YuNet.")
        carpeta = r.SALIDA / f"revision_{args.alias}_{args.revision}"
        if args.incorporar:
            incorporar(args.alias, carpeta)
        else:
            preparar(args.alias, carpeta, args.omitir)
    except (ValueError, OSError, cv.error) as exc:
        p.exit(1, f"{exc}\n")
