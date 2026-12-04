# Iris Classification

## Descripción

Proyecto educativo de portafolio para clasificar flores como **setosa**, **versicolor** o **virginica** a partir de la longitud y anchura del sépalo y del pétalo, en centímetros. El [notebook principal](notebooks/iris_classification.ipynb) integra análisis, comparación de modelos, evaluación e inferencia. No es un sistema de producción.

Repositorio: [LuisEQuispe/iris-classification](https://github.com/LuisEQuispe/iris-classification). El desarrollo, la evaluación y la documentación del proyecto están completos.

## Resultados principales

- **F1 macro medio en validación cruzada: 97.38 %.**
- **Accuracy media en validación cruzada: 97.43 %.**
- **Evaluación final: 30 aciertos de 30 observaciones, sin errores.**

La validación cruzada usa entrenamiento; la evaluación final, una muestra reservada. Son procedimientos distintos. El resultado perfecto se limita a esas 30 observaciones y no garantiza aciertos en flores nuevas.

## Dataset

Se carga exclusivamente la versión integrada mediante `sklearn.datasets.load_iris`: 150 observaciones, cuatro características y tres clases con 50 muestras cada una. No hay valores faltantes.

Los índices 101 y 142 comparten medidas y etiqueta. Los 150 registros originales se conservan; una copia de modelado mantiene el 101 y omite el 142, sin reiniciar índices. Quedan 149 filas, sin medidas idénticas con etiquetas contradictorias. Es una precaución frente a observaciones idénticas entre particiones, no una atribución de error de origen.

UCI se cita como referencia histórica; no se descargó su versión ni se afirma que sea idéntica a la integrada en scikit-learn.

## Metodología

Carga → preparación → división → EDA → validación cruzada → experimentación → selección → evaluación final → inferencia.

La división usa `test_size=0.20`, `random_state=42`, `stratify=y` y `shuffle=True`: 119 filas de entrenamiento (40 setosa, 40 versicolor, 39 virginica) y 30 de prueba (10 por especie). No comparten índices ni combinaciones de medidas.

El EDA utiliza solo entrenamiento. Los modelos comparten cinco folds de `StratifiedKFold`, con mezcla y semilla 42. El escalado se ajusta dentro del pipeline en cada fold. Las búsquedas usan `refit=False`; una copia del estimador seleccionado se ajusta después solo con las 119 filas. La prueba se usa para evaluación final, sin cambiar la selección a partir de sus resultados.

## Comparación de modelos

Se evaluaron **28 KNN**: vecinos en [1, 3, 5, 7, 9, 11, 15], pesos uniformes o por distancia, con StandardScaler o sin escalado. También **12 árboles Gini**: profundidad en [2, 3, 4, None] y mínimo por hoja en [1, 2, 4], con semilla 42.

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | DE de F1 |
|---|---:|---:|---:|---:|---:|
| Dummy: clase más frecuente | 0.3362 | 0.1121 | 0.3333 | 0.1677 | 0.0024 |
| KNN inicial: escalado, k=5, uniforme | 0.9572 | 0.9593 | 0.9560 | 0.9561 | 0.0554 |
| Mejor KNN escalado: k=3, uniforme | 0.9572 | 0.9593 | 0.9560 | 0.9561 | 0.0554 |
| **KNN seleccionado: sin escalar, k=5, distancia** | **0.9743** | **0.9747** | **0.9738** | **0.9738** | **0.0396** |
| Mejor árbol: profundidad 3, mínimo 4 por hoja | 0.9406 | 0.9537 | 0.9381 | 0.9376 | 0.0544 |

Son medias de validación; DE es la desviación estándar muestral entre folds (`ddof=1`), no un intervalo de confianza. Se selecciona por mayor F1 macro, menor DE y, ante igualdad exacta, el orden fijo del notebook. Las otras métricas son complementarias.

Configuración definitiva: `scaler="passthrough"`, `n_neighbors=5`, `weights="distance"`, `metric="minkowski"`, `p=2` (distancia euclidiana). A igual k=5 y peso por distancia, escalar redujo F1 macro de 0.9738 a 0.9561; con k=3 lo elevó de 0.9478 a 0.9561. El efecto depende de la configuración y no demuestra superioridad estadística.

## Visualizaciones

![Dispersión de sépalos y pétalos por especie, solo en entrenamiento](reports/figures/training_sepal_petal_scatter.png)

![F1 macro de KNN según vecinos, ponderación y estandarización](reports/figures/knn_hyperparameter_comparison.png)

![Matriz de confusión final: diez aciertos por especie y cero errores](reports/figures/test_confusion_matrix.png)

![Puntuaciones por especie para cinco ejemplos sintéticos](reports/figures/inference_examples.png)

Otras figuras: [histogramas](reports/figures/training_feature_histograms.png), [cajas](reports/figures/training_feature_boxplots.png), [correlación](reports/figures/training_feature_correlation.png), [baseline y KNN](reports/figures/cross_validation_baseline_knn.png), [selección por fold](reports/figures/model_selection_comparison.png) y [validación frente a prueba](reports/figures/final_evaluation_comparison.png).

## Evaluación final

| Métrica | Prueba |
|---|---:|
| Accuracy | 1.0 |
| Precision macro | 1.0 |
| Recall macro | 1.0 |
| F1 macro | 1.0 |

Se obtuvieron **30 aciertos (100 %) y cero errores (0 %)**. Cada especie tuvo support de 10 y precisión, recall y F1 de 1.0. No hubo observaciones mal clasificadas. Un error cambiaría Accuracy en unos 3.33 puntos porcentuales. El resultado perfecto es una observación reproducida, no un objetivo obligatorio ni garantía de generalización.

## Ejemplo de inferencia

Después de ejecutar las celdas anteriores del notebook:

```python
predict_iris(5.05, 3.45, 1.48, 0.24)
```

Resultado verificado:

```python
{'class_code': 0, 'species': 'setosa',
 'probabilities': {'setosa': 1.0, 'versicolor': 0.0, 'virginica': 0.0}}
```

Las medidas deben ser reales, finitas y positivas. La función rechaza entradas inválidas y advierte si alguna medida sale de los rangos de entrenamiento. Los cinco ejemplos son sintéticos, sin etiquetas verificadas; no constituyen otra evaluación.

Las puntuaciones de `predict_proba` proceden de votos ponderados por distancia, no son probabilidades calibradas. Incluso el ejemplo fuera de rango obtiene 1.0 para una especie. Los rangos individuales no detectan todas las formas de datos fuera de distribución.

## Tecnologías

Python **3.14.0 de 64 bits**, venv y pip; NumPy **2.5.5**, Pandas **3.1.2**, Matplotlib **3.11.2**, scikit-learn **1.9.1** e ipykernel **7.4.0**. Notebook Jupyter en el editor con Python, Pylance y Jupyter; Git local y CPU. El trabajo se realizó con asistencia de IA para implementación y revisión.

## Instalación y reproducción

En Windows PowerShell, clona el repositorio y entra en su carpeta:

```powershell
git clone https://github.com/LuisEQuispe/iris-classification.git
cd iris-classification
```

Desde la raíz del proyecto, con Python 3.14 de 64 bits disponible:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import numpy, pandas, matplotlib, sklearn, ipykernel; print('Imports OK')"
```

Si `python` apunta a un alias de Windows, sustituye el primer ejecutable por el de tu instalación de Python 3.14. No hace falta activar el entorno ni cambiar políticas de ejecución. En un entorno preparado, omite creación e instalación.

Abre la carpeta en el editor, ejecuta `Python: Select Interpreter` y selecciona `.venv\Scripts\python.exe`. Abre el notebook, elige ese entorno en `Select Kernel` → `Python Environments`, reinicia el kernel y ejecuta `Run All`. Las rutas funcionan desde la raíz o desde la carpeta del notebook; se regeneran las diez figuras.

Se verificó la ejecución completa mediante el protocolo de Jupyter con kernels limpios del entorno virtual; la ejecución interactiva desde los controles del editor no se ha confirmado. Las cinco versiones directas coinciden con `requirements.txt` y `pip check` no detectó incompatibilidades. Las dependencias transitivas no están fijadas: no es un bloqueo completo.

## Estructura del repositorio

```text
iris-classification/
├── .gitignore
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── iris_classification.ipynb
└── reports/
    └── figures/  (10 figuras PNG)
```

## Limitaciones

- Dataset reducido, una única división de prueba y ausencia de validación externa.
- Posible optimismo por comparar y seleccionar candidatos sobre los mismos folds; no se realizó validación cruzada anidada.
- Las diferencias entre validación y prueba no prueban automáticamente sobreajuste.
- Puntuaciones de inferencia no calibradas y detección incompleta de datos fuera de distribución mediante rangos individuales.
- Dependencias transitivas no fijadas. Algunas comprobaciones de KNN usan `_fit_X` y `_y`, ligados a scikit-learn 1.9.1: no existe una interfaz pública sencilla que exponga las medidas y etiquetas almacenadas con la misma garantía.
- Carácter educativo, sin despliegue, API ni modelo serializado.

## Referencias

- [scikit-learn: sklearn.datasets.load_iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), fuente exacta utilizada.
- [UCI Machine Learning Repository: Iris](https://archive.ics.uci.edu/dataset/53/iris), referencia histórica.
- [Fisher, R. (1936). Iris. DOI: 10.24432/C56C76](https://doi.org/10.24432/C56C76).
- [Documentación de scikit-learn](https://scikit-learn.org/stable/).

UCI declara CC BY 4.0 para su versión. Esa declaración no se atribuye automáticamente al código de este proyecto ni implica que las versiones de datos sean idénticas. Las condiciones de terceros y del dataset se conservan por separado.

## Licencia

El código original del proyecto se ofrece bajo la [licencia MIT](LICENSE), copyright 2026 LuisEQuispe, en la medida en que existan derechos para licenciarlo. Esta licencia no sustituye las licencias de terceros ni las condiciones aplicables al dataset.
