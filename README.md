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

Los valores son medias ± desviación estándar muestral entre folds; véase la [comparación gráfica](reports/figures/cross_validation_baseline_knn.png). Se propone F1 macro para la selección posterior. Al cierre de la Fase 04, la selección seguía pendiente.

Fase 05: se compararon 28 KNN (siete valores de k, dos ponderaciones, con y sin escalado) y 12 árboles Gini (cuatro profundidades y tres tamaños mínimos de hoja) en los mismos folds. El criterio fue mayor F1 macro medio, menor DE muestral y, ante igualdad, el orden fijo de candidatos. Ganó KNN sin escalado, cinco vecinos, pesos por distancia y distancia euclidiana: F1 macro 0.9738 (DE 0.0396), frente a 0.9561 del KNN inicial y 0.9376 del mejor árbol. La selección puede ser optimista porque se comparó y seleccionó sobre los mismos folds. El estimador queda sin ajustar y las 30 observaciones de prueba siguen reservadas.

Figuras: [efecto de los hiperparámetros KNN](reports/figures/knn_hyperparameter_comparison.png) y [comparación por fold](reports/figures/model_selection_comparison.png).

Fase 06: se ajustó una copia del KNN seleccionado con las 119 observaciones de entrenamiento, manteniendo passthrough, cinco vecinos, pesos por distancia y distancia euclidiana. En las 30 observaciones de prueba obtuvo 30 aciertos y cero errores (100 %); Accuracy, Precision macro, Recall macro y F1 macro fueron 1.0. Cada especie tuvo diez observaciones, con precisión, recall y F1 de 1.0. Las diferencias prueba menos media de validación fueron 0.025725, 0.025265, 0.026190 y 0.026223, respectivamente.

Figuras finales: [matriz de confusión](reports/figures/test_confusion_matrix.png) y [comparación de validación y prueba](reports/figures/final_evaluation_comparison.png). El notebook completo se verificó desde dos kernels limpios. El resultado perfecto se limita a esta muestra: un error cambia Accuracy en unos 3.33 puntos porcentuales. La selección sobre los mismos folds puede producir optimismo y las diferencias entre procedimientos no prueban por sí solas sobreajuste. El resultado no implica infalibilidad ni preparación para producción. La configuración se mantiene fija y los resultados de prueba no se usarán para nuevas decisiones de selección.

Fase 07: inferencia educativa implementada con `predict_iris(sepal_length, sepal_width, petal_length, petal_width)`, reutilizando `final_model` sin reajuste. Devuelve código de clase, especie y puntuaciones por especie. Tras ejecutar las celdas anteriores del notebook, por ejemplo:

```python
predict_iris(5.05, 3.45, 1.48, 0.24)
```

Las medidas deben ser números reales, finitos y positivos en centímetros. La función rechaza entradas inválidas y advierte si alguna medida sale del rango observado en entrenamiento. Se muestran cinco ejemplos sintéticos, incluido uno de solapamiento y otro fuera de rango, sin atribuirles etiquetas verificadas ni calcular Accuracy. Véase la [figura de inferencia](reports/figures/inference_examples.png). Las puntuaciones proceden de votos ponderados por distancia, no son probabilidades calibradas ni garantías de acierto; incluso una puntuación de 1.0 puede aparecer fuera del rango conocido. La comprobación de rangos no detecta todas las formas de datos fuera de distribución.

El editor representa notebooks; la ejecución interactiva desde su interfaz sigue sin confirmarse.
