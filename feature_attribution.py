"""Elastic-Net GLM standardized absolute coefficients, as in the supplement."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from feature_extraction import FEATURES


def summarize(fitted_models,n_channels):
    """Use one training-fold model per item; no refit on evaluation data.

    Sum absolute standardized GLM coefficients across channels, then average
    across fitted folds. Normalize these means by the sum over all 18 feature
    types, not just Top 10. Fold SD is descriptive, not an independent-subject
    uncertainty estimate. Shares are not contributions to ensemble accuracy.
    """
    values = []
    for fitted in fitted_models:
        if not isinstance(fitted, Pipeline):
            raise ValueError('Expected fitted standardized GLM pipelines')
        scaler, model = fitted.steps[0][1], fitted.steps[-1][1]
        if (not isinstance(scaler, StandardScaler) or not scaler.with_std or
            not hasattr(scaler, 'scale_') or not isinstance(model, LogisticRegression) or
            model.coef_.shape != (1, n_channels * 18)):
            raise ValueError('Expected binary standardized GLM with channels x 18 features')
        importance = np.abs(model.coef_[0])
        grouped = importance.reshape(n_channels,18).sum(axis=0)
        values.append(grouped)
    if not values:
        raise ValueError('Provide at least one fitted outer-training-fold GLM')
    a = np.stack(values)
    table = pd.DataFrame(dict(feature=FEATURES,importance=a.mean(0),sd_across_folds=a.std(0,ddof=1) if len(a)>1 else np.zeros(18)))
    table['family'] = ['PAC']*6 + ['Band power']*6 + ['Power variance']*6
    total = table.importance.sum()
    table['share_percent'] = table.importance/total*100 if total>0 else np.nan
    families = table.groupby('family',sort=False).importance.sum().reindex(
        ['Band power','PAC','Power variance']).reset_index()
    families['share_percent'] = families.importance/total*100 if total>0 else np.nan
    table = table.sort_values(['importance','feature'],ascending=[False,True]).reset_index(drop=True)
    table.insert(0,'rank',np.arange(1,len(table)+1))
    return table, families


def plot_summary(table,families,output_stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True,exist_ok=True)
    colors = {'Band power':'#be852f','PAC':'#287b79','Power variance':'#4b698b'}
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    top = table.head(10).iloc[::-1]
    axes[0].barh(top.feature,top.share_percent,color=[colors[f] for f in top.family])
    axes[0].set_xlabel('Share of total absolute coefficients (%)')
    axes[1].bar(families.family,families.share_percent,color=[colors[f] for f in families.family])
    axes[1].set_ylabel('Share of total absolute coefficients (%)')
    axes[1].tick_params(axis='x',labelrotation=20)
    for ext in ('pdf','svg','png'):
        fig.savefig(str(output_stem)+'.'+ext,dpi=240)
    plt.close(fig)


def export_summary(fitted_models,n_channels,output_stem):
    """Save all-18 ranking, three-family table, and Top-10/family figure."""
    table,families = summarize(fitted_models,n_channels)
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(str(output_stem)+'_all18.csv',index=False)
    families.to_csv(str(output_stem)+'_families.csv',index=False)
    plot_summary(table,families,output_stem)
    return table,families
