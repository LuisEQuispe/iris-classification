# Iris Classification — Machine Learning

Proyecto educativo y de portafolio, en desarrollo, para clasificar las tres especies de Iris a partir de cuatro medidas de sépalos y pétalos. Se utilizará el dataset integrado de scikit-learn. No es un sistema de producción.

## Tecnologías

Python 3.14, NumPy, Pandas, Matplotlib, scikit-learn e ipykernel; venv y pip para el entorno, VS Code con las extensiones Python, Pylance y Jupyter para notebooks, y Git para control de versiones. El proyecto utiliza CPU.

## Configuración inicial (PowerShell)

Desde la raíz del repositorio, utiliza una instalación funcional de Python 3.14 para crear el entorno. Si `python` apunta a un alias de Windows, sustituye el primer ejecutable por la ruta de tu instalación:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, pandas, matplotlib, sklearn, ipykernel; print('Imports OK')"
```

No es necesario activar el entorno ni modificar la política de ejecución. En el editor actual, abre esta carpeta y ejecuta `Python: Select Interpreter` para seleccionar `.venv\Scripts\python.exe`. Abre [el notebook principal](notebooks/iris_classification.ipynb), selecciona ese mismo entorno desde `Select Kernel` > `Python Environments` y utiliza `Restart Kernel` seguido de `Run All` para reproducir las salidas en orden.

`requirements.txt` fija las cinco dependencias directas verificadas. Sus dependencias transitivas no están fijadas, por lo que no constituye un bloqueo completo ni garantiza instalaciones idénticas en otras fechas, sistemas o arquitecturas.

## Estado

Fase 01: configuración validada y registrada en el commit inicial, con identidad profesional y correo noreply configurados solo en este repositorio.

Fase 02: carga e inspección inicial implementadas en el notebook principal y ejecutadas desde un kernel limpio del entorno virtual. Iris contiene 150 observaciones, cuatro características predictoras y tres clases con 50 muestras cada una. No hay valores faltantes; se detectó una repetición adicional (índices 101 y 142), conservada sin alterar los datos originales.

La ejecución del notebook mediante el protocolo de Jupyter está verificada. Se solicitó su apertura en el editor, pero la visualización y la selección del kernel desde la interfaz quedan pendientes de confirmación manual. No se han dividido los datos ni realizado análisis exploratorio detallado, gráficos o entrenamiento.

Se prevén DummyClassifier como referencia, KNN con estandarización dentro de un pipeline y comparación posterior con un árbol de decisión; regresión logística será opcional. La selección se realizará con validación cruzada sobre entrenamiento, reservando el conjunto de prueba para la evaluación final. Todavía no hay métricas ni resultados experimentales.
