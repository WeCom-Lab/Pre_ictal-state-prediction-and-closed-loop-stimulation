"""Synthetic-only smoke test; generated scores are not study results."""
import numpy as np
import pandas as pd
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from window_labeling import label_windows
from feature_extraction import extract_features, bandpass, FEATURES
from model_training import cross_validate, fit_four, causal_ema
from feature_attribution import summarize, export_summary


def main():
    rng = np.random.default_rng(42)
    windows = label_windows(3600,[2400],[2460])
    positive = windows[windows.label==1]
    assert positive.time_start_s.min()==1200
    assert positive.time_end_s.max()<=2370
    negative = windows[windows.label==0]
    assert ((negative.time_end_s<=600)|(negative.time_start_s>=2760)).all()
    assert (negative.time_end_s==600).any() and (negative.time_start_s==2760).any()
    assert not ((windows.label>=0)&(windows.time_start_s<2760)&(windows.time_end_s>2400)).any()
    assert (label_windows(59,[],[]).empty)
    assert label_windows(60,[],[]).label.tolist()==[0]
    clustered = label_windows(3600,[2400,2700],[2460,2760])
    assert (clustered.loc[clustered.time_start_s.between(2400,3040),'label']==-1).all()
    excluded = label_windows(3600,[2400],[2460],[(1400,1500)])
    assert (excluded.loc[(excluded.time_start_s<1500)&(excluded.time_end_s>1400),'label']==-1).all()
    for onsets,offsets in [([2400],[]),([2400],[np.nan]),([2400],[2390]),([2400,2300],[2460,2360])]:
        try:
            label_windows(3600,onsets,offsets)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid annotations accepted')
    data = rng.normal(size=(6,80000))
    features = extract_features(data,[0,20])
    assert features.shape==(2,6,18) and np.isfinite(features).all()
    zero = extract_features(np.zeros((1,60000)),[0])
    assert np.isfinite(zero).all() and np.all(zero[:,:,:6]==0)
    assert extract_features(data,[]).shape==(0,6,18)
    try:
        extract_features(data,[0],fs=200)
    except ValueError:
        pass
    else:
        raise AssertionError('Old-rate inputs must not be silently accepted')
    t = np.arange(10000)/1000
    filtered = bandpass(np.sin(2*np.pi*110*t)[None,:],1000,80,120)
    assert np.std(filtered[:,1000:-1000]) > .4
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
    glm = models['elastic_net_glm']
    table,families = summarize([glm],6)
    expected = np.abs(glm.steps[-1][1].coef_[0]).reshape(6,18).sum(0)
    assert len(table)==18
    assert np.allclose(table.set_index('feature').loc[FEATURES].importance,expected)
    assert np.isclose(table.share_percent.sum(),100)
    assert np.isclose(families.share_percent.sum(),100)
    assert families.family.tolist()==['Band power','PAC','Power variance']
    second = deepcopy(glm)
    second.steps[-1][1].coef_ *= -3
    averaged,_ = summarize([glm,second],6)
    assert np.allclose(averaged.set_index('feature').loc[FEATURES].importance,expected*2)
    with TemporaryDirectory() as directory:
        stem = Path(directory)/'glm'
        export_summary([glm],6,stem)
        for suffix in ('.png','.svg','.pdf','_all18.csv','_families.csv'):
            assert Path(str(stem)+suffix).stat().st_size > 0
    a=causal_ema(np.array([1.,0.,0.]),pd.DataFrame(dict(file=['r']*3,time_start_s=[0,20,100])),30)
    assert a[2]==0 and 0<a[1]<1
    print('PASS: labels, 108 features, zero signal, grouped nested CV, attribution, EMA gap reset')


if __name__ == '__main__':
    main()
