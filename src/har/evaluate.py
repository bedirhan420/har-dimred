"""Model seçimi (yalnızca eğitim verisi üzerinde CV) + test değerlendirmesi."""
import inspect, json, time
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
import numpy as np
from .models import param_grid

_GKF_SHUFFLE = "shuffle" in inspect.signature(GroupKFold).parameters   # sklearn >= 1.6


def make_cv(n_splits, seed, groups):
    """Denek bilgisi varsa aynı kişi hem train hem val'e düşmez.
    Not: StratifiedGroupKFold(shuffle=True) bu veride seed'den bağımsız olarak HEP AYNI katları üretir
    (grupları sınıf dağılımına göre deterministik sıralar). Seed'lerin gerçekten farklı denek katları
    üretmesi için GroupKFold(shuffle=True) kullanılır; UCI-HAR'da her denek 6 etkinliğin hepsini
    yaptığından katlar sınıf açısından zaten dengelidir."""
    if groups is not None:
        if not _GKF_SHUFFLE:
            raise RuntimeError("Seed'e göre değişen denek-ayrık katlar için scikit-learn >= 1.6 gerekir.")
        return GroupKFold(n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits, shuffle=True, random_state=seed)


def per_subject_accuracy(y_true, y_pred, groups):
    return np.array([(y_pred[groups == g] == y_true[groups == g]).mean() for g in np.unique(groups)])


def fit_and_score(pipe, model_name, ds, seed, cv_folds, scoring, n_jobs, extra_fit_time=0.0):
    """extra_fit_time: pipeline dışında yapılan ön işlem süresi (örn. transdüktif t-SNE gömmesi);
    süre karşılaştırmasının adil olması için fit_time_s'e eklenir."""
    gs = GridSearchCV(pipe, param_grid(model_name), cv=make_cv(cv_folds, seed, ds.groups_train),
                      scoring=scoring, n_jobs=n_jobs, refit=False)   # yeniden eğitimi aşağıda bir kez yapıyoruz
    t0 = time.perf_counter()
    gs.fit(ds.X_train, ds.y_train, groups=ds.groups_train)
    search_time = time.perf_counter() - t0                 # önbellek etkisi içerir; süre karşılaştırmasında KULLANMAYIN
    final = clone(pipe).set_params(memory=None, **gs.best_params_)   # seçilen konfigürasyon, önbelleksiz
    t0 = time.perf_counter()
    final.fit(ds.X_train, ds.y_train)
    fit_time = time.perf_counter() - t0 + extra_fit_time   # adil eğitim süresi (indirgeyici + sınıflandırıcı)
    red, extra = final.named_steps["reducer"], {}
    if getattr(red, "ae_", None) is not None:              # autoencoder gerçekten yakınsadı mı?
        extra = {"ae_n_iter": red.ae_.n_iter_, "ae_converged": int(red.ae_.n_iter_ < red.max_iter)}
    if extra_fit_time:
        extra["embed_time_s"] = extra_fit_time

    t0 = time.perf_counter()
    y_pred = final.predict(ds.X_test)                      # test seti yalnızca burada kullanılır
    pred_time = time.perf_counter() - t0

    yt = ds.y_test
    subj = {}
    if ds.groups_test is not None:                      # denek bazında dayanıklılık
        a = per_subject_accuracy(yt, y_pred, ds.groups_test)
        ids = np.unique(ds.groups_test)
        subj = {"subject_acc_mean": a.mean(), "subject_acc_std": a.std(), "subject_acc_min": a.min(),
                "subject_accs": json.dumps({int(i): float(v) for i, v in zip(ids, a)})}
    return {
        "cv_score": gs.best_score_,
        "accuracy": accuracy_score(yt, y_pred),
        "f1_macro": f1_score(yt, y_pred, average="macro"),
        "precision_macro": precision_score(yt, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(yt, y_pred, average="macro"),
        "fit_time_s": fit_time,
        "search_time_s": search_time,
        "predict_time_s": pred_time,
        "best_params": str(gs.best_params_),
        **subj,
        **extra,
    }, final, confusion_matrix(yt, y_pred)
