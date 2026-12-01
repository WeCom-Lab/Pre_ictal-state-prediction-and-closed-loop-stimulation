"""Synthetic-only smoke test; generated scores are not study results."""
import numpy as np
import pandas as pd
from window_labeling import label_windows
from feature_extraction import extract_features
from model_training import cross_validate, fit_four, causal_ema
from feature_attribution import summarize


def main():
    rng = np.random.default_rng(42)
    windows = label_windows(3600,[2400],[(0,600),(3000,3600)],[(2400,3000)])
    positive = windows[windows.label==1]
    assert positive.time_start_s.min()==1200
    assert positive.time_end_s.max()<=2370
    assert not ((windows.label>=0)&(windows.time_start_s<3000)&(windows.time_end_s>2400)).any()
    data = rng.normal(size=(6,16000))
    features = extract_features(data,[0,20])
    assert features.shape==(2,6,18) and np.isfinite(features).all()
    zero = extract_features(np.zeros((1,12000)),[0])
    assert np.isfinite(zero).all() and np.all(zero[:,:,:6]==0)
    x = rng.normal(size=(120,108))
    y = np.tile([0,1],60)
    x[:,0] += y
    meta = pd.DataFrame(dict(patient=np.repeat(np.arange(6),20),file=np.repeat(np.arange(6),20),time_start_s=np.tile(np.arange(20)*20,6)))
    metrics,predictions,splits = cross_validate(x,y,meta,repeats=1,folds=3,inner_folds=2)
    assert len(metrics)==3 and len(predictions)==120 and predictions.row.nunique()==120
    for fold in (1,2,3):
        fit=splits.query('fold==@fold and role=="outer_train"').row
        test=splits.query('fold==@fold and role=="outer_test"').row
        assert not set(meta.patient.iloc[fit]) & set(meta.patient.iloc[test])
    models = fit_four(x,y)
    for method,key in [('glm','elastic_net_glm'),('rf','random_forest')]:
        table,families = summarize([models[key]],6,method)
        assert len(table)==18 and np.isclose(families.share_percent.sum(),100)
    a=causal_ema(np.array([1.,0.,0.]),pd.DataFrame(dict(file=['r']*3,time_start_s=[0,20,100])),30)
    assert a[2]==0 and 0<a[1]<1
    print('PASS: labels, 108 features, zero signal, grouped nested CV, attribution, EMA gap reset')


if __name__ == '__main__':
    main()
