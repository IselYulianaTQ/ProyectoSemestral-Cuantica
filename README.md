# QSVM y VQC frente a modelos clásicos en el conjunto Iris

Proyecto semestral del curso **Computación Cuántica** – Universidad Nacional de San Antonio Abad del Cusco (UNSAAC), 2026-II.

**Autoras:** Ccansaya Corrales Yhasmin Graciela · Ccori Taco Esmaydes · Ticona Quispe Isel Yuliana

**Docente:** Raul Huillca Huallparimachi

## Descripción

Comparamos dos modelos de aprendizaje automático cuántico con dos modelos clásicos equivalentes,
con las mismas reglas para todos:

| Tipo | Modelo | Herramienta |
|---|---|---|
| Cuántico | QSVM (kernel cuántico con `ZZFeatureMap` + SVM) | Qiskit Machine Learning |
| Cuántico | VQC (`ZZFeatureMap` + ansatz `RealAmplitudes`, optimizador COBYLA) | Qiskit Machine Learning |
| Clásico | SVM con kernel RBF | scikit-learn |
| Clásico | Perceptrón multicapa (MLP) | scikit-learn |

- **Datos:** Iris, clases *versicolor* y *virginica* (100 flores, 4 medidas).
- **Escenario A:** PCA a 2 componentes → 2 qubits. **Escenario B:** 4 medidas → 4 qubits.
- **Protocolo:** 70 % entrenamiento / 30 % prueba estratificado, búsqueda de hiperparámetros con
  validación cruzada de 5 particiones, 10 semillas, simulador con 1024 *shots* y semilla fija.
- **Prueba extra:** QSVM y VQC **sin entrelazamiento** (sin puertas CNOT).
- **Métricas:** exactitud, F1, tiempo de entrenamiento y predicción, qubits, profundidad, CNOT y
  número de circuitos evaluados. Diferencias contrastadas con la prueba de Wilcoxon pareada.

## Resultados principales

Exactitud en prueba (media ± desviación estándar, 10 semillas):

| Modelo | Escenario A (2 qubits) | Escenario B (4 qubits) | Entrenamiento (A / B) |
|---|---|---|---|
| SVM | 0.90 ± 0.06 | 0.95 ± 0.04 | 0.8 ms / 0.7 ms |
| MLP | 0.90 ± 0.06 | 0.95 ± 0.05 | 152 ms / 146 ms |
| QSVM | 0.80 ± 0.06 | 0.89 ± 0.04 | 6.8 s / 9.3 s |
| QSVM sin entrelazamiento | 0.85 ± 0.10 | 0.94 ± 0.04 | 6.1 s / 7.5 s |
| VQC | 0.67 ± 0.12 | 0.50 ± 0.11 | 10.1 s / 14.2 s |
| VQC sin entrelazamiento | 0.44 ± 0.09 | 0.51 ± 0.08 | 7.8 s / 12.3 s |

- Los modelos clásicos fueron los más exactos y miles de veces más rápidos.
- La QSVM quedó por debajo de la SVM (Wilcoxon: p = 0.004 en A y p = 0.008 en B).
- El VQC no aprendió de forma estable con 4 qubits (exactitud igual al azar).
- Sin entrelazamiento, la QSVM fue **más** exacta (p = 0.02 con 4 qubits): con más qubits el kernel
  se concentra (valor medio fuera de la diagonal: 0.25 con 2 qubits y 0.07 con 4).

![Exactitud por modelo](results/fig_exactitud.png)

## Estructura del repositorio

```
.
├── data/                               copia de referencia (el código carga Iris con load_iris())
│   ├── iris.csv                        conjunto completo (150 flores)
│   └── iris_versicolor_virginica.csv   las dos clases usadas (100 flores)
├── notebooks/
│   └── experimento_qml.ipynb           recorrido paso a paso con una semilla
├── src/
│   ├── experimento.py                  experimento completo (10 semillas)
│   └── analisis.py                     tablas, pruebas estadísticas y gráficos
├── results/
│   ├── resultados_A.csv, resultados_B.csv   una fila por modelo y semilla
│   ├── resumen.csv                           medias y desviaciones
│   ├── pruebas_wilcoxon.csv                  pruebas estadísticas
│   ├── seleccion_A.json, seleccion_B.json    repeticiones elegidas para el VQC
│   ├── kernel_A.npy, kernel_B.npy            matrices de kernel (semilla 0)
│   ├── perdida_vqc_A.csv, perdida_vqc_B.csv  curvas de pérdida del VQC (semilla 0)
│   └── fig_*.png                             gráficos del informe
├── docs/
│   └── informe_QSVM_VQC_Iris.pdf       informe en formato artículo
├── requirements.txt
└── README.md
```

## Instalación

Requiere Python 3.11 o superior (no funciona con Python 3.10).

```bash
git clone https://github.com/IselYulianaTQ/ProyectoSemestral-Cuantica
cd ProyectoSemestral-Cuantica
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

En **Google Colab**, abrir el cuaderno desde
<https://colab.research.google.com/github/IselYulianaTQ/ProyectoSemestral-Cuantica/blob/main/notebooks/experimento_qml.ipynb>
y, antes de la primera celda, agregar y ejecutar una celda con:

```python
!git clone https://github.com/IselYulianaTQ/ProyectoSemestral-Cuantica
%cd ProyectoSemestral-Cuantica/notebooks
!pip install -r ../requirements.txt
```

## Ejemplo de ejecución

Prueba rápida (2 semillas, unos 6 minutos):

```bash
python src/experimento.py --escenario A --semillas 2
```

Experimento completo, tal como se reporta en el informe (unos 15 minutos para A y 30 para B):

```bash
python src/experimento.py --escenario A
python src/experimento.py --escenario B
python src/analisis.py
```

Salida esperada en consola por cada semilla:

```
[A] VQC reps elegidas: 2  {1: 0.514..., 2: 0.6, 3: 0.542...}
[A] semilla 0: SVM=0.933, MLP=0.900, QSVM=0.767, QSVM sin entrelaz.=0.900, VQC=0.533, VQC sin entrelaz.=0.567
...
```

El VQC usa el optimizador COBYLA de scipy, por lo que su exactitud puede variar ligeramente
según la versión instalada; los demás modelos dan los mismos resultados.

Para ver el proceso paso a paso, abrir `notebooks/experimento_qml.ipynb` con Jupyter.

## Versiones usadas

Python 3.13, Qiskit 2.6.3, Qiskit Machine Learning 0.9.1, scikit-learn 1.9.1, NumPy 2.5,
pandas 3.0, Matplotlib 3.11.

El cuaderno `notebooks/experimento_qml.ipynb` se ejecutó con Python 3.13.17, Qiskit 2.6.3,
Qiskit Machine Learning 0.9.1, scikit-learn 1.10.0 y scipy 1.18.1.
