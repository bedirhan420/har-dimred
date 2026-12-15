"""Sınıflandırıcılar + hiperparametre ızgaraları (pipeline adımı 'clf' için).
Izgaralar ilk tam koşuda sınırda kalan değerlere göre genişletildi (KNN k=11, SVM C=10, NB 1e-3 sık seçiliyordu).
Seçilen değer hâlâ ızgara ucundaysa 04_analyze.py uyarı tablosu (grid_edge_check.csv) üretir."""
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# name -> (factory(seed), param_grid)
MODELS = {
    "knn": (lambda s: KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 11, 21, 41]}),
    "naive_bayes": (lambda s: GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]}),
    "decision_tree": (lambda s: DecisionTreeClassifier(random_state=s), {"clf__max_depth": [5, 10, 20, None]}),
    "logistic_regression": (lambda s: LogisticRegression(max_iter=5000, random_state=s), {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "ann": (lambda s: MLPClassifier(max_iter=400, early_stopping=True, random_state=s),
            {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2, 1e-1]}),
    "svm": (lambda s: SVC(random_state=s), {"clf__C": [1, 10, 100], "clf__kernel": ["rbf", "linear"]}),
    # n_jobs=1: paralellik zaten GridSearchCV düzeyinde (config: experiment.n_jobs); iç içe paralellik yavaşlatır
    "random_forest": (lambda s: RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=1),
                      {"clf__max_depth": [None, 20]}),
    # SAMME; temel öğrenici karar ağacı (derinlik 1 = karar kütüğü, 3 = sığ ağaç)
    "adaboost": (lambda s: AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=s), n_estimators=100, random_state=s),
                 {"clf__estimator__max_depth": [1, 3], "clf__learning_rate": [0.5, 1.0]}),
}

def make_model(name: str, seed: int):
    return MODELS[name][0](seed)

def param_grid(name: str) -> dict:
    return MODELS[name][1]
