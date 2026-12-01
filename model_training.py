"""Four-classifier core and nested patient-grouped CV; see README limitations."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, accuracy_score, balanced_accuracy_score

SPANS = [1,3,5,7,10,15,20,30]
THRESHOLDS = np.linspace(.35,.65,61)


def fit_four(x,y,seed=20260805,inner=False):
    models = classical_models(seed)
    if inner:
        models['random_forest'].set_params(n_estimators=80)
    for model in models.values():
        model.fit(x,y)
    return models


def rank_fusion(models,x,reference_x=None):
    """None: retrospective test-set ranks. Otherwise fixed training ECDF."""
    ranks = []
    for model in models.values():
        raw = model_score(model,x)
        if reference_x is None:
            ranks.append(percentile_rank(raw))
        else:
            ref = np.sort(model_score(model,reference_x))
            ranks.append(np.clip((np.searchsorted(ref,raw,'right')-.5)/len(ref),0,1))
    return np.mean(ranks,axis=0)


def select_setting(y,raw,meta):
    best = None
    for span in SPANS:
        score = causal_ema(raw,meta.reset_index(drop=True),span)
        for threshold in THRESHOLDS:
            pred = score >= threshold
            key = (balanced_accuracy_score(y,pred),accuracy_score(y,pred),-abs(threshold-.5),-span)
            if best is None or key > best[0]:
                best = key,int(span),float(threshold)
    return best[1:]


def cross_validate(x,y,meta,repeats=5,folds=5,inner_folds=3,seed=20260901):
    """Generate grouped splits anew, not the archived manuscript fold map.

    meta columns: patient (anonymous group), file (unique recording ID),
    time_start_s. Frozen manuscript fold memberships are not bundled.
    """
    x,y = np.asarray(x),np.asarray(y)
    meta = meta.reset_index(drop=True)
    assert len(x)==len(y)==len(meta) and np.isfinite(x).all()
    assert set(np.unique(y)) == {0,1}
    assert meta.groupby('file').patient.nunique().max()==1
    assert not meta.duplicated(['file','time_start_s']).any()
    metrics,predictions,assignments = [],[],[]
    for repeat in range(1,repeats+1):
        outer = StratifiedGroupKFold(folds,shuffle=True,random_state=seed+repeat)
        for fold,(train,test) in enumerate(outer.split(x,y,meta.patient),1):
            assert not set(meta.patient.iloc[train]) & set(meta.patient.iloc[test])
            if len(np.unique(y[test])) < 2:
                raise ValueError('Single-class test fold: revise grouping, do not report undefined AUROC')
            inner = StratifiedGroupKFold(inner_folds,shuffle=True,random_state=seed+repeat*100+fold)
            oof = np.full(len(train),np.nan)
            for i,(a,b) in enumerate(inner.split(x[train],y[train],meta.patient.iloc[train]),1):
                fit,val = train[a],train[b]
                if len(np.unique(y[fit]))<2:
                    raise ValueError('Single-class fitting fold')
                models = fit_four(x[fit],y[fit],seed+repeat*1000+fold*10+i,inner=True)
                oof[b] = rank_fusion(models,x[val])
                assignments.extend(dict(repeat=repeat,fold=fold,inner=i,role=role,row=int(j))
                                   for role,ids in [('inner_fit',fit),('inner_validation',val)] for j in ids)
            assert np.isfinite(oof).all()
            span,threshold = select_setting(y[train],oof,meta.iloc[train])
            models = fit_four(x[train],y[train],seed+repeat*1000+fold*100)
            raw = rank_fusion(models,x[test])
            score = causal_ema(raw,meta.iloc[test].reset_index(drop=True),span)
            metrics.append(metric_row(repeat,fold,y[test],score,threshold,span))
            predictions.extend(dict(repeat=repeat,fold=fold,row=int(j),label=int(y[j]),score=float(s),threshold=threshold)
                               for j,s in zip(test,score))
            assignments.extend(dict(repeat=repeat,fold=fold,inner=0,role=role,row=int(j))
                               for role,ids in [('outer_train',train),('outer_test',test)] for j in ids)
    return pd.DataFrame(metrics),pd.DataFrame(predictions),pd.DataFrame(assignments)

# EXTRACTED KERNELS BELOW

def classical_models(seed: int) -> dict[str, object]:
    return {'svm_rbf': Pipeline([('standardize', StandardScaler()), ('classifier', SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=seed))]), 'random_forest': RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=10, max_features='sqrt', class_weight='balanced_subsample', random_state=seed, n_jobs=1), 'elastic_net_glm': Pipeline([('standardize', StandardScaler()), ('classifier', LogisticRegression(solver='saga', l1_ratio=0.25, C=0.1, class_weight='balanced', max_iter=5000, random_state=seed))]), 'shrinkage_lda': Pipeline([('standardize', StandardScaler()), ('classifier', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))])}

def percentile_rank(values: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.asarray([0.5])
    return (rankdata(values, method="average") - 1) / (len(values) - 1)

def model_score(model: object, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=float)

def causal_ema(
    score: np.ndarray, meta: pd.DataFrame, span: int
) -> np.ndarray:
    """EMA within contiguous file sequences; never crosses a sampling gap."""
    work = meta[["file", "time_start_s"]].copy()
    work["score"] = score
    work["position"] = np.arange(len(work))
    work = work.sort_values(["file", "time_start_s"])
    smoothed = pd.Series(index=work.index, dtype=float)
    for _, file_values in work.groupby("file", sort=False):
        sequence = (
            file_values["time_start_s"].diff().fillna(20.0).gt(20.1).cumsum()
        )
        for _, values in file_values.groupby(sequence, sort=False):
            smoothed.loc[values.index] = values["score"].ewm(
                span=span, adjust=False
            ).mean()
    work["smoothed"] = smoothed
    return work.sort_values("position")["smoothed"].to_numpy(dtype=float)

def metric_row(
    repeat: int,
    fold: int,
    y: np.ndarray,
    score: np.ndarray,
    threshold: float,
    span: int,
) -> dict[str, float | int]:
    prediction = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "Repeat": repeat,
        "Fold": fold,
        "TestN": len(y),
        "SelectedEMASpan": span,
        "SelectedThreshold": threshold,
        "AUROC": roc_auc_score(y, score),
        "AUPRC": average_precision_score(y, score),
        "Sensitivity": tp / max(tp + fn, 1),
        "Specificity": tn / max(tn + fp, 1),
        "Precision": tp / max(tp + fp, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1),
        "Accuracy": accuracy_score(y, prediction),
        "BalancedAccuracy": balanced_accuracy_score(y, prediction),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }

