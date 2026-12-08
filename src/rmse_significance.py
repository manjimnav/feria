"""Paired delta-method/HAC tests for the exact reported mean RMSE estimand."""
import itertools

import numpy as np
import pandas as pd

from .pairwise_comparison import annual_hac_comparison
from .statistics import holm_correction


def rmse_contributions(y_true, y_pred):
    """Values whose mean is RMSE and centered values are its delta influence.

    At positive RMSE r, z_i=(e_i**2+r**2)/(2*r). Then mean(z)=r and
    z_i-r=(e_i**2-mean(e**2))/(2*r). Apply separately to every fitted run.
    """
    truth, prediction = np.asarray(y_true,float), np.asarray(y_pred,float)
    if truth.shape != prediction.shape or truth.ndim != 1 or not len(truth):
        raise ValueError('Expected equally sized nonempty forecast vectors')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Non-finite forecasts')
    squared = (prediction-truth)**2
    mse = float(squared.mean())
    if mse == 0:
        return np.zeros(len(truth))
    return (squared+mse)/(2*np.sqrt(mse))


def all_rmse_comparisons(daily, lag=30):
    """Wald comparisons of mean RMSE, Holm-adjusted over the full scope family."""
    means=daily.groupby(level='dataset_params_test_year').mean().mean()
    rows=[]
    for left,right in itertools.combinations(daily.columns,2):
        metrics=annual_hac_comparison(daily,left,right,lag)
        rows.append({'method_a':left,'method_b':right,'rmse_a':means[left],
            'rmse_b':means[right],**metrics})
    pairs=pd.DataFrame(rows)
    pairs['p_value_holm']=holm_correction(pairs.p_value.to_numpy())
    pairs['significant_holm']=pairs.p_value_holm.lt(.05)
    return pairs.rename(columns={'dm_hac_statistic':'wald_statistic'})


def benchmark_decisions(rmse, pairs, alpha=.05):
    """Compare each method with the winner; compare the winner with runner-up."""
    if rmse.index.has_duplicates or len(rmse)<2 or not np.isfinite(rmse).all():
        raise ValueError('Expected at least two unique finite method scores')
    order=rmse.sort_values(kind='stable').index.tolist()
    best,second=order[:2]
    lookup={frozenset((r.method_a,r.method_b)):r for r in pairs.itertuples()}
    if len(lookup)!=len(pairs):
        raise ValueError('Duplicate pair comparisons')
    rows=[]
    for rank,method in enumerate(order,1):
        comparator=second if method==best else best
        key=frozenset((method,comparator))
        if key not in lookup:
            raise ValueError('Missing benchmark comparison')
        pair=lookup[key]
        rows.append({'method':method,'rank':rank,'mean_rmse':float(rmse[method]),
            'best_method':best,'second_method':second,'comparison_method':comparator,
            'p_value':pair.p_value,'p_value_holm':pair.p_value_holm,
            'rmse_star':bool(pair.p_value_holm<alpha)})
    return pd.DataFrame(rows)
