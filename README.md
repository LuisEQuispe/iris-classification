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

Fase 03: preparación y análisis exploratorio de entrenamiento completados. Los 150 registros originales permanecen intactos. La copia de modelado contiene 149 filas: conserva el índice 101 y omite el 142, sin reiniciar índices. No hay medidas idénticas con etiquetas contradictorias. Esta decisión conservadora evita observaciones idénticas en distintas particiones; no supone un error de origen.

La división usa `train_test_split(test_size=0.20, random_state=42, stratify=y, shuffle=True)`. Entrenamiento contiene 119 filas (40 setosa, 40 versicolor, 39 virginica) y prueba 30 (10 por especie). Se verificaron correspondencia de etiquetas, cobertura y ausencia de índices o combinaciones de medidas compartidos. La prueba se reserva para la Fase 06; solo se inspeccionaron sus dimensiones y frecuencias de etiquetas para comprobar la división.

En entrenamiento, las medias de longitud y anchura de pétalos son 3.762 y 1.197 cm, con desviaciones estándar de 1.771 y 0.764 cm. Sus medidas separan visualmente setosa de las otras especies; versicolor y virginica presentan solapamientos. Longitud y anchura de pétalos tienen correlación de Pearson 0.963. Las dispersiones diferentes justifican considerar estandarización dentro del futuro pipeline de KNN. Estas observaciones no prueban capacidad predictiva ni causalidad y no se han descartado características ni valores atípicos.

Figuras de entrenamiento: [histogramas](reports/figures/training_feature_histograms.png), [dispersión de sépalos y pétalos](reports/figures/training_sepal_petal_scatter.png), [diagramas de caja](reports/figures/training_feature_boxplots.png) y [correlación entre predictoras](reports/figures/training_feature_correlation.png).

Fase 04: DummyClassifier (clase más frecuente) y el pipeline StandardScaler → KNN (cinco vecinos, pesos uniformes y distancia euclidiana) se compararon en los mismos cinco folds estratificados de entrenamiento, con mezcla y semilla 42.

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| Dummy | 0.3362 ± 0.0065 | 0.1121 ± 0.0022 | 0.3333 ± 0.0000 | 0.1677 ± 0.0024 |
| KNN | 0.9572 ± 0.0533 | 0.9593 ± 0.0530 | 0.9560 ± 0.0559 | 0.9561 ± 0.0554 |

Los valores son medias ± desviación estándar muestral entre folds; véase la [comparación gráfica](reports/figures/cross_validation_baseline_knn.png). Se propone F1 macro para la selección posterior. La prueba sigue reservada y el modelo definitivo aún no se ha elegido.

El notebook se ejecutó desde kernels limpios del entorno virtual. Las figuras PNG se inspeccionaron; la visualización interactiva en el editor sigue pendiente de confirmación.
