#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
py=../.venv-ubuntu/bin/python
opcion=${1:-verificar}
if [[ "$opcion" == instalar ]]; then
    python3 -c 'import sys, tkinter, venv
if not (3, 10) <= sys.version_info[:2] <= (3, 15):
    sys.exit("Utiliza Python 3.10 a 3.15. Se recomienda 3.12 o 3.14.")' || {
        echo 'Revisa la versión de Python e instala python3-venv y python3-tk.' >&2
        exit 1
    }
    python3 -m venv ../.venv-ubuntu
    "$py" -m pip install --upgrade pip
    version=$("$py" -c 'import sys; print(sys.version_info.minor)')
    torch=2.15.0
    if (( version == 10 )); then torch=2.7.1; fi
    if (( version < 12 )); then
        "$py" -m pip install 'numpy==2.2.6' 'scikit-learn==1.7.2' 'opencv-contrib-python==5.1.0.95' 'pygame-ce==2.5.8'
    else
            mapfile -t paquetes < <(tr -d '\r' < requirements.txt | grep -vE '^(torch==|#|$)')
        "$py" -m pip install "${paquetes[@]}"
    fi
    "$py" -m pip install "torch==$torch" --index-url https://download.pytorch.org/whl/cpu
    "$py" -m pip check
    opcion=verificar
fi
if [[ ! -x "$py" ]]; then
    echo 'Primero ejecuta bash Proyectos/ubuntu.sh instalar desde la raíz.' >&2
    exit 1
fi
case "$opcion" in
    verificar)
        "$py" -m pip check
        "$py" -c "import cv2, torch, tkinter, pygame, sklearn; print(cv2.face.EigenFaceRecognizer_create())"
        for recurso in 02_rostros/resultado/{mejora,completo}_cinco/{eigen,fisher,rostros}.yml.gz 03_desastres/modelos/{base,resnet}.pt 04_estilos/salidas/modelos/{mosaic,candy}-9.onnx; do
            [[ -s "$recurso" ]] || { echo "Falta $recurso. Consulta el README."; exit 1; }
        done
        echo "Dependencias y archivos principales disponibles." ;;
    1) exec "$py" 01_juego/juego.py ;;
    2) exec "$py" 02_rostros/app.py ;;
    evaluado) exec "$py" 02_rostros/app.py --evaluado ;;
    auditar) exec "$py" 02_rostros/auditar.py ;;
    3) exec "$py" 03_desastres/app.py ;;
    4) exec "$py" 04_estilos/app.py ;;
    *) echo 'Opciones disponibles: instalar, verificar, 1, 2, evaluado, auditar, 3, 4' >&2; exit 2 ;;
esac
