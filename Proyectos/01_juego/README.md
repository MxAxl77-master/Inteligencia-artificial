# Esquivar pelotas

Juego del profesor tomado de `proyecto1.zip` de Teams. Conserva el menú negro, la fuente Arial, el tamaño de ventana adaptado al monitor, la animación, las dos pelotas, el perseguidor y el contador de memoria y golpes. La ampliación permite entrenar DT y MLP y elegir cuál juega con A.

## Probar en PowerShell

Desde la raíz del repositorio:

```powershell
.\.venv\Scripts\python.exe .\Proyectos\01_juego\juego.py
```

1. Pulsa **M una sola vez**. Se vacían los ejemplos y modelos de la sesión. Muévete con flechas o WASD. Cada choque inicia otra ronda y conserva los ejemplos que estás grabando. Para probar quietud, muévete un instante y luego deja las teclas sueltas aproximadamente un minuto. Para practicar esquiva, juega varias rondas esperando o moviéndote según la posición de los obstáculos.
2. **Esc** o **P** vuelve al menú. **Memoria** cuenta decisiones grabadas. **C** permite exportarlas a `datos_esquivar.csv` y reemplaza la exportación previa. **T** entrena desde cero el árbol y la red con los datos en memoria. Pulsa T después de grabar ejemplos de al menos dos rondas. Se reserva aproximadamente una cuarta parte de las rondas para medir ambos modelos con los mismos ejemplos.
3. Lee los dos porcentajes del menú o de la terminal. Cada uno es la fracción de decisiones de prueba en las que la acción predicha coincide con tu tecla. Con muchos ejemplos de quietud, un modelo que casi siempre espera puede obtener un porcentaje alto y chocar pronto.
4. **1, A** prueba el árbol. **Esc, 2, A** prueba la red con el mismo entrenamiento. **F** alterna pantalla completa. **Q** sale. Al cerrar se pierde la sesión en memoria. El CSV exportado permanece en disco. Al volver a abrir el programa, graba otra sesión para entrenar.
   
## Qué aprenden

**DT (Decision Tree o árbol de decisión)** divide los ejemplos mediante preguntas sobre las distancias, velocidades y posiciones. Cada rama lleva a una acción. **MLP (perceptrón multicapa)** normaliza las mismas doce entradas y ajusta los pesos de dos capas ocultas para predecir la acción. Las coordenadas del movimiento y la etiqueta de respuesta quedan fuera de las entradas. El juego consulta al piloto elegido en cada fotograma y convierte su predicción en movimiento.

## Guardar solo el proyecto 1

Ejecuta en la raíz del repositorio. Comprueba nombre y correo con `git var GIT_AUTHOR_IDENT`. Los archivos indicados incluyen todo lo que requiere el juego en una instalación nueva.

```powershell
git add -- Proyectos/01_juego/juego.py Proyectos/01_juego/aprendizaje.py Proyectos/01_juego/assets Proyectos/01_juego/requirements.txt Proyectos/01_juego/README.md Proyectos/01_juego/.gitignore
git diff --cached --name-only
git commit -m "Completa el juego de Teams con DT y MLP"
git push origin main
```

Si decides entregar también el CSV generado por **C**, agrega `git add -- Proyectos/01_juego/datos_esquivar.csv` antes del commit. Revisa que la lista preparada contenga solo los archivos que quieres entregar.

## Clonar en una laptop Windows

Instala Git y Python 3.14 de 64 bits con el lanzador `py`. Desde la carpeta en la que quieras el repositorio:

```powershell
git clone https://github.com/MxAxl77-master/Inteligencia-artificial.git
cd Inteligencia-artificial
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\Proyectos\01_juego\requirements.txt
.\.venv\Scripts\python.exe .\Proyectos\01_juego\juego.py
```

Si ya tienes el repositorio clonado, entra en él y ejecuta `git pull --ff-only origin main`. Usa la instalación del entorno en la laptop la primera vez. Los siguientes arranques solo requieren el último comando.
