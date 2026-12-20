"""[27] Table 3 p.4529. No standard Adam, bias correction or hidden epsilon."""
import numpy as np
from ..validation import finite_array, same_shape
from ..exceptions import UnresolvedSpecificationError


def cosine_similarity(current, previous):
    """Table 3 step 3. Zero-vector convention is intentionally not invented."""
    current,previous = finite_array(current,"current",1),finite_array(previous,"previous",1)
    same_shape(current,previous)
    norm = np.linalg.norm(current)*np.linalg.norm(previous)
    if norm == 0:
        raise ValueError("cosine similarity undefined for zero vector")
    return float(np.dot(current,previous)/norm)


def moment_update(gradient, m_previous, v_previous, *, rho1, rho2, decay, t):
    """Table 3 steps 6-7: rho1_t=rho1*decay**(t-1). t explicit; index issue B06."""
    g,m,v = [finite_array(x) for x in (gradient,m_previous,v_previous)]
    same_shape(g,m,v)
    if not isinstance(t,int) or t < 1 or not (0 <= rho1 < 1 and 0 <= rho2 < 1 and 0 < decay < 1):
        raise ValueError("t>=1, rho1/rho2 in [0,1), decay in (0,1) required")
    if np.any(v < 0):
        raise ValueError("second moments cannot be negative")
    rho_t = rho1*decay**(t-1)
    return rho_t*m+(1-rho_t)*g, rho2*v+(1-rho2)*g*g


def parameter_update(parameters, oracle_solution, second_moment, *, t):
    """Table 3 step 12 ONLY: Params + t^-1/2 * V^-1/2 * (s-Params).

    Caller must supply the constrained oracle s. No assumption about its domain.
    """
    p,s,v = [finite_array(x) for x in (parameters,oracle_solution,second_moment)]
    same_shape(p,s,v)
    if not isinstance(t,int) or t < 1 or np.any(v <= 0):
        raise ValueError("t>=1 and strictly positive second moments required (B06)")
    return p+(s-p)/np.sqrt(t*v)


def parameter_differences(current, previous):
    """[27] Eq.(22); shapes supplied explicitly; no Eq.(21) index repair."""
    current,previous = finite_array(current),finite_array(previous)
    same_shape(current,previous)
    return np.abs(current-previous)


def train_fwadam_plus(*args, **kwargs):
    raise UnresolvedSpecificationError("full FWADAM+ trainer", ["B05", "B06", "B07", "B09"])


def surrogate_with_explicit_operators(parameters, cumulative_moment, penalty_operators, *, eta):
    """Table3 step8 algebra with explicitly supplied P_k; does not construct Eq.(21).

    F(x)=eta*<sum_r m_r,x>+||sum_k P_k x||^2. Caller supplies compatible
    square operators. This numerical contraction does not resolve group embedding.
    """
    x,m = finite_array(parameters,"parameters",1),finite_array(cumulative_moment,"cumulative moment",1)
    same_shape(x,m)
    operators = finite_array(penalty_operators,"penalty operators",3)
    if operators.shape != (4,len(x),len(x)) or not np.isfinite(eta):
        raise ValueError("four explicit [n,n] operators and finite eta required")
    total = operators.sum(axis=0)
    value = eta*np.dot(m,x)+np.dot(total@x,total@x)
    gradient = eta*m+2*total.T@(total@x)
    return float(value),gradient


def linear_minimization_box(gradient, lower, upper, *, zero_gradient_solution):
    """Exact LINEAR argmin <gradient,s> on an explicitly supplied finite box.

    Table3 step10 mathematics, not a claim that this box is the paper's
    missing feasible set (B05). Caller supplies tie solutions for zero
    components. This is not the variant's quadratic oracle.
    """
    g,lo,hi,tie = [finite_array(x,n,1) for x,n in
        ((gradient,'gradient'),(lower,'lower bounds'),(upper,'upper bounds'),(zero_gradient_solution,'zero-gradient solution'))]
    same_shape(g,lo,hi,tie)
    if np.any(lo > hi) or np.any(tie < lo) or np.any(tie > hi):
        raise ValueError('ordered bounds and feasible zero-gradient solution required')
    return np.where(g > 0,lo,np.where(g < 0,hi,tie))


def selected_fwadam_step(parameters, gradient, m_previous, v_previous, cumulative_previous,
                        *, t, rho1, rho2, decay, eta, penalty_operators,
                        linear_oracle, oracle_evidence):
    """Table3 steps5-10,12 on an EXPLICIT already selected parameter vector.

    Selection, group embedding P, feasible set and t are not inferred. No
    v-floor, Adam bias correction, quadratic oracle, projection, backtracking
    or fallback gradient. Does not implement unresolved steps3-4/11 or the
    Eq.(21) constructor. Therefore this is not a full FWADAM+ trainer.
    """
    if penalty_operators is None:
        raise UnresolvedSpecificationError('FWADAM+ penalty operators', ['B07'])
    if not callable(linear_oracle) or not oracle_evidence:
        raise UnresolvedSpecificationError('FWADAM+ feasible set and linear oracle', ['B05'])
    p,g,m,v,cumulative = [finite_array(x,n,1) for x,n in
        ((parameters,'selected parameters'),(gradient,'selected gradient'),(m_previous,'m_previous'),
         (v_previous,'v_previous'),(cumulative_previous,'cumulative_previous'))]
    same_shape(p,g,m,v,cumulative)
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError('positive eta required')
    mt,vt = moment_update(g,m,v,rho1=rho1,rho2=rho2,decay=decay,t=t)
    if np.any(vt <= 0):
        raise UnresolvedSpecificationError('FWADAM+ singular inverse second moment; no invented floor', ['B06'])
    total_moment = cumulative+mt
    value,objective_gradient = surrogate_with_explicit_operators(p,total_moment,penalty_operators,eta=eta)
    solution = finite_array(linear_oracle(objective_gradient.copy()),'linear oracle solution',1)
    same_shape(solution,p)
    updated = parameter_update(p,solution,vt,t=t)
    if not np.isfinite(updated).all():
        raise ValueError('nonfinite FWADAM+ update')
    return updated,dict(m=mt,v=vt,cumulative_moment=total_moment,surrogate_value=value,
        surrogate_gradient=objective_gradient,oracle_solution=solution,t=t,
        oracle_evidence=oracle_evidence,paper_parity=False,
        scope='Table3 explicit selected-vector numerical step; selection/P/domain unresolved')


def cosine_group_diagnostics(current, previous, *, omega_min, omega_max):
    """Table3 steps3-4 candidate diagnostics, leaving conflicting branch choice open.

    Gamma is excluded from cosine. Return all maxima including ties; do not
    choose whether gamma survives the fallback overwrite (B06).
    """
    names = {'alpha','beta','h','gamma'}
    if set(current) != names or set(previous) != names or not np.isfinite([omega_min,omega_max]).all() or not 0 <= omega_min <= omega_max <= 1:
        raise ValueError('four parameter groups and 0<=omega_min<=omega_max<=1 required')
    similarities = {key:cosine_similarity(np.asarray(current[key]).ravel(),np.asarray(previous[key]).ravel())
                    for key in ('alpha','beta','h')}
    largest = max(similarities.values())
    return dict(similarities=similarities,
        within_window=[k for k,v in similarities.items() if omega_min <= v <= omega_max],
        maximum_groups=[k for k,v in similarities.items() if v == largest],
        automatic_selection='unresolved B06',gamma_in_fallback='unresolved B06')


def advance_similarity_threshold(omega_min, omega_max, *, update_due):
    """Table3 step11 arithmetic; cadence supplied, no automatic guessed period.

    Literal multiplication can exceed omega_max; no undocumented clamping.
    """
    if type(update_due) is not bool or not np.isfinite([omega_min,omega_max]).all() or omega_min < 0 or omega_max <= 0:
        raise ValueError('finite thresholds and explicit boolean update_due required')
    return float(omega_min*1.1 if update_due and omega_min < omega_max else omega_min)
