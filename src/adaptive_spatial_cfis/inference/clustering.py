"""[27] Appendix B pp.4541-4543: FCM update kernels for initial rules ONLY."""
import numpy as np
from ..validation import finite_array


def memberships_from_centers(samples, centers, *, fuzzifier):
    x,v = finite_array(samples,"samples",2),finite_array(centers,"centers",2)
    if x.shape[1] != v.shape[1] or not np.isfinite(fuzzifier) or fuzzifier <= 1:
        raise ValueError("matching dimensions and fuzzifier > 1 required")
    distances = np.linalg.norm(x[:,None,:]-v[None,:,:],axis=2)
    if np.any(distances == 0):
        raise ValueError("coincident sample/center: source zero-distance policy unresolved (B08)")
    # Algebraic form of 1/sum_k (d_ij/d_ik) ** (2/(m-1)), stable in log space.
    logweights = -2/(fuzzifier-1)*np.log(distances)
    weights = np.exp(logweights-logweights.max(axis=1,keepdims=True))
    return weights/weights.sum(axis=1,keepdims=True)


def centers_from_memberships(samples, memberships, *, fuzzifier):
    x,u = finite_array(samples,"samples",2),finite_array(memberships,"memberships",2)
    if len(x) != len(u) or not np.isfinite(fuzzifier) or fuzzifier <= 1:
        raise ValueError("matching samples and fuzzifier > 1 required")
    if np.any((u < 0) | (u > 1)) or not np.allclose(u.sum(axis=1),1):
        raise ValueError("memberships must sum to one per sample")
    weights = u**fuzzifier
    if np.any(weights.sum(axis=0)==0):
        raise ValueError("empty cluster")
    return weights.T @ x / weights.sum(axis=0)[:,None]


def fcm_from_explicit_centers(samples, initial_centers, *, fuzzifier, iterations, tolerance=None):
    """[27] Appendix B; full thesis Eqs.2.4-2.6 p.39 and example pp.88-90.

    With explicit tolerance, stop at ||V_new-V_old||_F <= tolerance or the
    iteration cap (named thesis_center_tolerance policy). The example's
    reversed continuation inequality remains recorded as a source conflict.
    Return the U used to compute the last V, as printed on pp.89-90. Do not
    silently perform an additional U update after stopping. Centers/count/m
    are explicit; zero-distance handling remains unresolved B08.
    """
    x,v = finite_array(samples,'samples',2),finite_array(initial_centers,'initial centers',2).copy()
    if type(iterations) is not int or iterations < 1:
        raise ValueError('positive explicit FCM iteration count required')
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('FCM tolerance must be finite and nonnegative')
    history = []
    converged = False
    for step in range(1,iterations+1):
        membership_centers = v.copy()
        u = memberships_from_centers(x,v,fuzzifier=fuzzifier)
        updated = centers_from_memberships(x,u,fuzzifier=fuzzifier)
        change = float(np.linalg.norm(updated-v))
        objective = float(np.sum(u**fuzzifier*np.sum((x[:,None,:]-updated[None,:,:])**2,axis=2)))
        history.append(dict(iteration=step,center_change=change,
                            objective_after_center_update=objective,centers=updated.copy()))
        v = updated
        if tolerance is not None and change <= tolerance:
            converged = True
            break
    return dict(centers=v,memberships=u,membership_centers=membership_centers,history=history,
                stopping_policy='thesis_center_tolerance' if tolerance is not None else 'explicit_fixed_budget',
                stopping='center_tolerance' if converged else 'iteration_cap',
                iterations_run=len(history),converged=converged,tolerance=tolerance,
                membership_stage='last U update before returned V; full thesis pp.89-90',
                source='full thesis p.39/PDF53 Eqs.2.4-2.6; pp.88-90/PDF102-104',paper_parity=False)
