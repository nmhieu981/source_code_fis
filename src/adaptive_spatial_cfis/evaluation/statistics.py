"""Two-way ANOVA without replication; no estimable interaction effect."""
import numpy as np
from scipy.stats import f
from scipy.stats import t
from itertools import combinations
from ..validation import finite_array


def anova_without_replication(values):
    x = finite_array(values,"ANOVA cells",2)
    rows,cols = x.shape
    if min(rows,cols) < 2:
        raise ValueError("at least two rows and two columns required")
    total = np.sum((x-x.mean())**2)
    ss_rows = cols*np.sum((x.mean(axis=1)-x.mean())**2)
    ss_cols = rows*np.sum((x.mean(axis=0)-x.mean())**2)
    residual = float(total-ss_rows-ss_cols)
    # Reject exact additive tables instead of inventing replicate error.
    if residual <= np.finfo(float).eps*max(1,float(total))*32:
        raise ValueError("zero/degenerate residual variance; no finite F test")
    df_error = (rows-1)*(cols-1)
    mse = residual/df_error
    result = {"interaction":"not estimable without replication","residual_ss":residual,"residual_df":df_error}
    for name,ss,df in (("rows",ss_rows,rows-1),("columns",ss_cols,cols-1)):
        statistic = float(ss/df/mse)
        result[name] = {"ss":float(ss),"df":df,"f":statistic,"p":float(f.sf(statistic,df,df_error))}
    return result


def anova_with_bonferroni(values, model_names, *, alpha=.05):
    """Exploratory blocked-model contrasts using the no-replication ANOVA MSE.

    Adaptive Section V-D reports ANOVA/Bonferroni but not its full procedure.
    This explicit conventional procedure is NOT certified author parity.
    Dataset rows are blocks; time steps are not treated as independent datasets.
    """
    x = finite_array(values,'ANOVA cells',2)
    if len(model_names) != x.shape[1] or len(set(model_names)) != len(model_names):
        raise ValueError('unique model names must match matrix columns')
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    result = anova_without_replication(x)
    mse = result['residual_ss']/result['residual_df']
    standard_error = float(np.sqrt(2*mse/x.shape[0]))
    pairs = list(combinations(range(x.shape[1]),2))
    critical = float(t.ppf(1-alpha/(2*len(pairs)),result['residual_df']))
    comparisons = []
    for a,b in pairs:
        difference = float(x[:,a].mean()-x[:,b].mean())
        statistic = difference/standard_error
        p = float(2*t.sf(abs(statistic),result['residual_df']))
        adjusted = min(1.,p*len(pairs))
        comparisons.append(dict(model_a=model_names[a],model_b=model_names[b],
            mean_difference=difference,t=statistic,p_raw=p,p_bonferroni=adjusted,
            significant=adjusted < alpha,simultaneous_ci_low=difference-critical*standard_error,
            simultaneous_ci_high=difference+critical*standard_error))
    result.update(alpha=alpha,model_names=list(model_names),posthoc=comparisons,
        procedure='two_way_without_replication_dataset_blocks_pooled_residual_pairwise_t_bonferroni',
        interpretation='exploratory; no interaction estimate; dataset independence is not established')
    return result
