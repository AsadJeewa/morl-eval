import numpy as np
from scipy.stats import spearmanr
from morl_baselines.common.pareto import filter_pareto_dominated
from morl_baselines.common.performance_indicators import hypervolume, sparsity, expected_utility

DST_TREASURES = np.array([0.7, 8.2, 11.5, 14.0, 15.1, 16.1, 19.6, 20.3, 22.4, 23.7])
DST_STEPS = np.array([1, 3, 5, 7, 8, 9, 13, 14, 17, 19])

def compute_controllability(weights, returns):
    """
    Cosine preference controllability.
    Measures alignment between requested preferences and realised returns.
    """
    weights_norm = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
    returns_norm = returns / (np.linalg.norm(returns, axis=1, keepdims=True) + 1e-8)
    scores = np.sum(weights_norm * returns_norm, axis=1)
    return np.mean(scores)


def compute_objective_controllability(weights, returns):
    """
    Per-objective Spearman correlation between preference and return.
    """
    num_obj = returns.shape[1]
    objective_control = []
    for d in range(num_obj):
        if np.std(returns[:, d]) < 1e-8 or np.std(weights[:, d]) < 1e-8:
            objective_control.append(np.nan)
        else:
            corr, _ = spearmanr(weights[:, d], returns[:, d])
            objective_control.append(corr)
    return np.array(objective_control)


def compute_local_sensitivity(weights, returns):
    """
    Average change in return per change in preference for nearest neighbour pairs.
    """
    sensitivities = []
    for i in range(len(weights)):
        distances = np.linalg.norm(weights - weights[i], axis=1)
        distances[i] = np.inf
        j = np.argmin(distances)
        dw = np.linalg.norm(weights[i] - weights[j])
        if dw < 1e-8:
            continue  # skip if weights are identical
        dr = np.linalg.norm(returns[i] - returns[j])
        sensitivities.append(dr / (dw + 1e-8))
    return np.mean(sensitivities)


def compute_all_controllability_metrics(weights, returns):
    """
    Compute all controllability metrics and return as a dict.
    """
    weights = np.array(weights)
    returns = np.array(returns)

    co = compute_controllability(weights, returns)
    obj_co = compute_objective_controllability(weights, returns)
    oco = np.nanmean(obj_co)
    ls = compute_local_sensitivity(weights, returns)

    result = {
        "preference_controllability": co,
        "objective_controllability": oco,
        "local_sensitivity": ls,
    }
    for d, score in enumerate(obj_co):
        result[f"objective_controllability_{d}"] = score

    return result

def normalize_returns(returns, min_r=None, max_r=None):
    """
    Normalise each objective independently to [0,1].
    returns: (N, D)
    """
    returns = np.array(returns)
    if min_r is None:
        min_r = returns.min(axis=0)
    if max_r is None:
        max_r = returns.max(axis=0)
    return (returns - min_r) / (max_r - min_r + 1e-8)

def dst_optimal_metrics(gamma, ref_point, w0):                      # w0 = your evaluation weights
    front = np.column_stack([gamma**(DST_STEPS-1)*DST_TREASURES, -(1-gamma**DST_STEPS)/(1-gamma)])
    W = np.column_stack([w0, 1 - w0])
    R = front[np.argmax(W @ front.T, axis=1)]        # oracle returns per preference
    filtered_front = list(filter_pareto_dominated(R.tolist()))
    metrics = {}
    metrics["hypervolume"] = hypervolume(ref_point, filtered_front)
    metrics["sparsity"] = sparsity(filtered_front)
    metrics["eum"] = expected_utility(filtered_front, W)
    metrics["cardinality"] = len(filtered_front)

    ctrl_results = compute_all_controllability_metrics(W, R)
    metrics["preference_controllability"] = ctrl_results["preference_controllability"]
    metrics["objective_controllability"] = ctrl_results["objective_controllability"]
    metrics["local_sensitivity"] = ctrl_results["local_sensitivity"]
    return metrics