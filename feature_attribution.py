"""RF impurity and standardized GLM absolute-coefficient attribution."""
import numpy as np
import pandas as pd
from feature_extraction import FEATURES


def summarize(fitted_models,n_channels,method='glm'):
    """Use one training-fold model per item; no refit on evaluation data.

    GLM sums abs coefficients across channels. RF averages impurity importance
    across channels. Finally average across fitted folds, not across repeats
    treated as independent subjects. Neither method establishes causality.
    """
    values = []
    for fitted in fitted_models:
        if method == 'glm':
            model = fitted.steps[-1][1]
            importance = np.abs(model.coef_[0])
            grouped = importance.reshape(n_channels,18).sum(axis=0)
        elif method == 'rf':
            importance = fitted.feature_importances_
            grouped = importance.reshape(n_channels,18).mean(axis=0)
        else:
            raise ValueError('method must be glm or rf')
        values.append(grouped)
    a = np.stack(values)
    table = pd.DataFrame(dict(feature=FEATURES,importance=a.mean(0),sd_across_folds=a.std(0,ddof=1) if len(a)>1 else np.zeros(18)))
    table['family'] = ['PAC']*6 + ['Band power']*6 + ['Power variance']*6
    families = table.groupby('family',sort=False).importance.sum().reset_index()
    total = families.importance.sum()
    families['share_percent'] = families.importance/total*100 if total>0 else np.nan
    return table.sort_values('importance',ascending=False), families


def plot_summary(table,families,output_stem):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    top = table.head(10).iloc[::-1]
    axes[0].barh(top.feature,top.importance,color='#287b79')
    axes[0].set_xlabel('Model-specific importance')
    axes[1].bar(families.family,families.share_percent,color=['#287b79','#be852f','#4b698b'])
    axes[1].set_ylabel('Share of total importance (%)')
    axes[1].tick_params(axis='x',labelrotation=20)
    for ext in ('pdf','svg','png'):
        fig.savefig(str(output_stem)+'.'+ext,dpi=240)
    plt.close(fig)
