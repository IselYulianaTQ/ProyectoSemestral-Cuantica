"""
Experimento del proyecto: QSVM y VQC frente a SVM y MLP en el conjunto Iris.

Uso:
    python src/experimento.py --escenario A      # 2 componentes PCA -> 2 qubits
    python src/experimento.py --escenario B      # 4 características -> 4 qubits
    python src/experimento.py --escenario A --semillas 2   # prueba rápida

Cada ejecución guarda en results/:
    resultados_<esc>.csv     una fila por modelo y semilla
    seleccion_<esc>.json     hiperparámetros elegidos por validación cruzada
    perdida_vqc_<esc>.csv    curva de pérdida del VQC (semilla 0)
    kernel_<esc>.npy         matriz de kernel cuántico de entrenamiento (semilla 0)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from qiskit import transpile
from qiskit.circuit.library import real_amplitudes, z_feature_map, zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.utils import algorithm_globals

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "results"
RES.mkdir(exist_ok=True)

C_GRID = [0.1, 1, 10, 100]
REPS_GRID = [1, 2, 3]
BASE = ["cx", "rz", "sx", "x"]
SHOTS = 1024  # mediciones por circuito en el simulador


def sampler(semilla):
    """Simulador de Qiskit que mide con SHOTS repeticiones; la semilla lo hace reproducible."""
    return StatevectorSampler(default_shots=SHOTS, seed=semilla)


# ---------------------------------------------------------------- datos
def cargar_datos():
    """Iris con las clases versicolor (0) y virginica (1): 100 muestras, 4 características."""
    X, y = load_iris(return_X_y=True)
    m = y > 0
    return X[m], y[m] - 1


def preparar(X_tr, X_te, escenario):
    """Estandariza, aplica PCA (solo escenario A) y escala a [0, pi].
    Todo se ajusta solo con el entrenamiento para evitar fuga de información."""
    sc = StandardScaler().fit(X_tr)
    a, b = sc.transform(X_tr), sc.transform(X_te)
    if escenario == "A":
        pca = PCA(n_components=2).fit(a)
        a, b = pca.transform(a), pca.transform(b)
    mm = MinMaxScaler(feature_range=(0, np.pi)).fit(a)
    a, b = mm.transform(a), np.clip(mm.transform(b), 0, np.pi)
    return a, b


# ---------------------------------------------------------------- utilidades
def metricas(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred)


def costo_circuito(circ):
    """Profundidad y número de CNOT tras transpilar a una base de IBM."""
    t = transpile(circ, basis_gates=BASE, optimization_level=1, seed_transpiler=0)
    return t.depth(), int(t.count_ops().get("cx", 0))


def costo_qsvm(nq, reps, entrelazado=True):
    """Circuito de fidelidad U(x)·U(z)† con dos datos distintos (valores al azar),
    para que el compilador no cancele el circuito con su inverso."""
    rng = np.random.default_rng(0)
    fm = mapa(nq, reps, entrelazado)
    ux = fm.assign_parameters(rng.uniform(0, np.pi, nq))
    uz = fm.assign_parameters(rng.uniform(0, np.pi, nq))
    circ = ux.compose(uz.inverse())
    circ.measure_all()
    return costo_circuito(circ)


def costo_vqc(nq, reps, entrelazado=True):
    """Mapa de características + ansatz con valores al azar, más la medición."""
    rng = np.random.default_rng(0)
    circ = mapa(nq, reps, entrelazado).compose(ansatz(nq, reps, entrelazado))
    circ.measure_all()
    return costo_circuito(circ.assign_parameters(rng.uniform(0, np.pi, circ.num_parameters)))


def mapa(nq, reps, entrelazado=True):
    if entrelazado:
        return zz_feature_map(feature_dimension=nq, reps=reps, entanglement="linear")
    return z_feature_map(feature_dimension=nq, reps=reps)  # sin puertas CNOT


def ansatz(nq, reps, entrelazado=True):
    if entrelazado:
        return real_amplitudes(nq, reps=reps)
    return real_amplitudes(nq, reps=reps, entanglement=[])  # solo rotaciones RY


def kernel_cuantico(fm, semilla):
    return FidelityQuantumKernel(
        fidelity=ComputeUncompute(sampler=sampler(semilla)), feature_map=fm
    )


# ---------------------------------------------------------------- modelos clásicos
def correr_clasicos(a, b, ytr, yte, semilla):
    filas = []
    cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
    modelos = {
        "SVM": (SVC(kernel="rbf"), {"C": C_GRID, "gamma": ["scale", 0.01, 0.1, 1]}),
        "MLP": (
            MLPClassifier(max_iter=2000, solver="adam", activation="relu", random_state=semilla),
            {"hidden_layer_sizes": [(4,), (8,), (16,), (8, 8), (16, 16)]},
        ),
    }
    for nombre, (est, grid) in modelos.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="accuracy", refit=True, n_jobs=1)
        gs.fit(a, ytr)
        t = time.perf_counter()
        pred = gs.predict(b)
        t_pred = time.perf_counter() - t
        acc, f1 = metricas(yte, pred)
        filas.append(dict(modelo=nombre, acc=acc, f1=f1, t_train=gs.refit_time_, t_pred=t_pred,
                          params=json.dumps(gs.best_params_), qubits=0, profundidad=0, cnot=0,
                          evaluaciones=0))
    return filas


# ---------------------------------------------------------------- QSVM
def correr_qsvm(a, b, ytr, yte, semilla, nq, entrelazado=True, reps_fijo=None, guardar_kernel=None):
    """QSVM = kernel cuántico de fidelidad + SVM clásica (lo mismo que hace QSVC).
    La matriz de kernel se calcula una vez por número de repeticiones y se reutiliza
    para elegir C con validación cruzada de 5 particiones."""
    cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
    lista_reps = [reps_fijo] if reps_fijo else REPS_GRID
    mejor = None
    for reps in lista_reps:
        fm = mapa(nq, reps, entrelazado)
        qk = kernel_cuantico(fm, semilla)
        t = time.perf_counter()
        K_tr = qk.evaluate(a)
        t_ktr = time.perf_counter() - t
        gs = GridSearchCV(SVC(kernel="precomputed"), {"C": C_GRID}, cv=cv, scoring="accuracy")
        gs.fit(K_tr, ytr)
        if mejor is None or gs.best_score_ > mejor["cv"] + 1e-12:
            mejor = dict(cv=gs.best_score_, reps=reps, C=gs.best_params_["C"], fm=fm, qk=qk,
                         K_tr=K_tr, t_ktr=t_ktr)
    t = time.perf_counter()
    svc = SVC(kernel="precomputed", C=mejor["C"]).fit(mejor["K_tr"], ytr)
    t_fit = time.perf_counter() - t
    t = time.perf_counter()
    K_te = mejor["qk"].evaluate(b, a)
    pred = svc.predict(K_te)
    t_pred = time.perf_counter() - t
    if guardar_kernel:
        np.save(guardar_kernel, mejor["K_tr"])
    acc, f1 = metricas(yte, pred)
    prof, cx = costo_qsvm(nq, mejor["reps"], entrelazado)
    n_tr, n_te = len(a), len(b)
    return dict(modelo="QSVM" if entrelazado else "QSVM sin entrelaz.", acc=acc, f1=f1,
                t_train=mejor["t_ktr"] + t_fit, t_pred=t_pred,
                params=json.dumps({"reps": mejor["reps"], "C": mejor["C"]}), qubits=nq,
                profundidad=prof, cnot=cx, evaluaciones=n_tr * (n_tr - 1) // 2 + n_te * n_tr), mejor["reps"]


# ---------------------------------------------------------------- VQC
def entrenar_vqc(a, ytr, nq, reps, semilla, entrelazado=True, perdidas=None):
    algorithm_globals.random_seed = semilla
    fm = mapa(nq, reps, entrelazado)
    an = ansatz(nq, reps, entrelazado)
    cb = (lambda w, obj: perdidas.append(obj)) if perdidas is not None else None
    vqc = VQC(sampler=sampler(semilla), feature_map=fm, ansatz=an,
              optimizer=COBYLA(maxiter=100), callback=cb)
    t = time.perf_counter()
    vqc.fit(a, ytr)
    return vqc, time.perf_counter() - t, fm, an


def elegir_reps_vqc(a, ytr, nq, semilla):
    """Validación cruzada de 5 particiones para elegir las repeticiones del VQC."""
    cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
    puntajes = {}
    for reps in REPS_GRID:
        accs = []
        for i_tr, i_va in cv.split(a, ytr):
            vqc, _, _, _ = entrenar_vqc(a[i_tr], ytr[i_tr], nq, reps, semilla)
            accs.append(vqc.score(a[i_va], ytr[i_va]))
        puntajes[reps] = float(np.mean(accs))
    return max(puntajes, key=lambda r: (puntajes[r], -r)), puntajes


def correr_vqc(a, b, ytr, yte, semilla, nq, reps, entrelazado=True, perdidas=None):
    vqc, t_train, fm, an = entrenar_vqc(a, ytr, nq, reps, semilla, entrelazado, perdidas)
    t = time.perf_counter()
    pred = vqc.predict(b)
    t_pred = time.perf_counter() - t
    acc, f1 = metricas(yte, np.asarray(pred).ravel())
    prof, cx = costo_vqc(nq, reps, entrelazado)
    nfev = getattr(vqc.fit_result, "nfev", 100) or 100
    return dict(modelo="VQC" if entrelazado else "VQC sin entrelaz.", acc=acc, f1=f1,
                t_train=t_train, t_pred=t_pred, params=json.dumps({"reps": reps}), qubits=nq,
                profundidad=prof, cnot=cx, evaluaciones=int(nfev) * len(a) + len(b))


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenario", choices=["A", "B"], required=True)
    ap.add_argument("--semillas", type=int, default=10)
    args = ap.parse_args()
    esc, nq = args.escenario, (2 if args.escenario == "A" else 4)

    X, y = cargar_datos()
    filas, seleccion = [], {}

    # Repeticiones del VQC: validación cruzada en la semilla 0 (costo computacional)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    a0, _ = preparar(Xtr, Xte, esc)
    reps_vqc, cv_vqc = elegir_reps_vqc(a0, ytr, nq, 0)
    seleccion["VQC_reps"], seleccion["VQC_cv"] = reps_vqc, cv_vqc
    print(f"[{esc}] VQC reps elegidas: {reps_vqc}  {cv_vqc}", flush=True)

    for s in range(args.semillas):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=s)
        a, b = preparar(Xtr, Xte, esc)
        res = correr_clasicos(a, b, ytr, yte, s)
        q, reps_q = correr_qsvm(a, b, ytr, yte, s, nq,
                                guardar_kernel=RES / f"kernel_{esc}.npy" if s == 0 else None)
        res.append(q)
        q0, _ = correr_qsvm(a, b, ytr, yte, s, nq, entrelazado=False, reps_fijo=reps_q)
        res.append(q0)
        perd = [] if s == 0 else None
        res.append(correr_vqc(a, b, ytr, yte, s, nq, reps_vqc, perdidas=perd))
        if perd is not None:
            pd.DataFrame({"iteracion": range(1, len(perd) + 1), "perdida": perd}).to_csv(
                RES / f"perdida_vqc_{esc}.csv", index=False)
        res.append(correr_vqc(a, b, ytr, yte, s, nq, reps_vqc, entrelazado=False))
        for r in res:
            r.update(escenario=esc, semilla=s)
        filas += res
        pd.DataFrame(filas).to_csv(RES / f"resultados_{esc}.csv", index=False)
        print(f"[{esc}] semilla {s}: " + ", ".join(f"{r['modelo']}={r['acc']:.3f}" for r in res), flush=True)

    with open(RES / f"seleccion_{esc}.json", "w") as f:
        json.dump(seleccion, f, indent=2)


if __name__ == "__main__":
    main()
