"""Aprendizaje por imitación para el cascarón de Teams."""
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def entrenar(muestras, rondas, variables):
    if len(set(rondas)) < 2:
        raise ValueError("Graba al menos dos rondas en M para reservar una de prueba.")
    x = np.array([[getattr(m, nombre) for nombre in variables] for m in muestras])
    y = np.array([m.accion for m in muestras])
    particiones = GroupShuffleSplit(n_splits=40, test_size=0.25, random_state=42)
    for ajuste, prueba in particiones.split(x, y, groups=rondas):
        if set(y[ajuste]) == set(y):
            break
    else:
        raise ValueError("Repite las acciones en varias rondas para poder evaluarlas.")

    modelos = {
        "DT": DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, random_state=42),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(48, 24), max_iter=160, random_state=42)),
    }
    resultados = []
    for nombre, modelo in modelos.items():
        modelo.fit(x[ajuste], y[ajuste])
        aciertos = accuracy_score(y[prueba], modelo.predict(x[prueba]))
        resultados.append(f"{nombre}: {aciertos:.1%}")
    informe = " | ".join(resultados) + f" ({len(prueba)} decisiones de prueba)"
    return modelos, informe
