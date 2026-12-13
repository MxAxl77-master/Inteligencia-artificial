from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch import nn

BASE = Path(__file__).resolve().parent
CLASES = ("tornado", "tsunami", "incendio", "terremoto", "inundacion")
GRUPOS = ("entrenamiento", "validacion", "prueba")
METODOS = {"resnet": "ResNet-50"}

def iniciar():
    cv.setNumThreads(2)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)

class Bloque(nn.Module):
    def __init__(self, entrada, canales, paso):
        super().__init__()
        salida = canales * 4
        self.conv1 = nn.Conv2d(entrada, canales, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(canales)
        self.conv2 = nn.Conv2d(canales, canales, 3, paso, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(canales)
        self.conv3 = nn.Conv2d(canales, salida, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(salida)
        self.downsample = nn.Identity()
        if entrada != salida or paso != 1:
            self.downsample = nn.Sequential(nn.Conv2d(entrada, salida, 1, paso, bias=False),
                                            nn.BatchNorm2d(salida))

    def forward(self, x):
        camino = self.downsample(x)
        x = self.bn1(self.conv1(x)).relu()
        x = self.bn2(self.conv2(x)).relu()
        return (self.bn3(self.conv3(x)) + camino).relu()

class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        entrada = 64
        for i, cantidad in enumerate((3, 4, 6, 3)):
            canales = 64 * 2**i
            bloques = [Bloque(entrada, canales, 2 if i else 1)]
            entrada = canales * 4
            bloques.extend(Bloque(entrada, canales, 1) for _ in range(cantidad - 1))
            setattr(self, f"layer{i+1}", nn.Sequential(*bloques))
        estado = torch.load(BASE / "modelos/base.pt", map_location="cpu", weights_only=True)
        self.load_state_dict(estado)
        self.requires_grad_(False).eval()

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)).relu())
        x = self.layer2(self.layer1(x))
        x = self.layer4(self.layer3(x))
        return nn.functional.normalize(x.mean((2, 3)), dim=1)

def leer(ruta):
    img = cv.imdecode(np.fromfile(ruta, dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Archivo ilegible {ruta}")
    return img

def preparar(cuadros):
    lote = np.stack([cv.resize(c, (224, 224), interpolation=cv.INTER_AREA) for c in cuadros])
    x = torch.from_numpy(lote).permute(0, 3, 1, 2).flip(1).float() / 255
    media = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    escala = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (x - media) / escala

class Predictor:
    def __init__(self, carpeta):
        self.cnn = ResNet50()
        self.salida = nn.Linear(2048, len(CLASES))
        pesos = torch.load(carpeta / "resnet.pt", map_location="cpu", weights_only=True)
        if tuple(pesos["clases"]) != CLASES:
            raise ValueError("Revisa el orden de las categorías.")
        self.salida.load_state_dict(pesos["pesos"])
        self.salida.eval()

    @torch.inference_mode()
    def clasificar(self, cuadro):
        return self.salida(self.cnn(preparar([cuadro]))).softmax(1)[0].numpy()
