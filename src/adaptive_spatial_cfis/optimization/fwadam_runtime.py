"""Runnable FWADAM+ with named resolutions of B05/B06/B07.

Source: [27] Table 3, Eqs21-22; full thesis pp79-81, Fig3.3/Eqs3.20-21.
The source arithmetic is reused; selection, P embedding, box and singular
conventions are explicit assumptions. This is not author-parity certification.
"""
import numpy as np
from .fwadam_plus import (cosine_similarity, moment_update, parameter_update,
                          linear_minimization_box, advance_similarity_threshold)
from ..validation import finite_array

NAME = 'FWADAM+ explicit_policy_v1'
POLICIES = {
    'selection': 'all_active_groups_cosine_window_gamma_always_max_first_tie',
    'penalty': 'group_delta_exp_neg_inverse_normalized_all_groups_block_diagonal',
    'zero_delta': 'zero_terms_and_retain_previous_weights_if_all_zero',
    'zero_cosine': 'both_zero_one_otherwise_zero',
    'zero_moment': 'freeze_exact_zero_coordinates_no_epsilon',
    'feasibility': 'explicit_box_linear_oracle_project_after_source_update',
    'clock': 'one_increment_per_batch_global_clock',
    'threshold': 'multiply_1p1_every_explicit_period_no_clamp',
    'unselected_state': 'freeze_moments_and_cumulative',
}
DEFAULTS = dict(omega_min=.5,omega_max=1.,threshold_period=10,
                coefficient_lower=.001,beta_upper=1.,h_upper=2.,policies=POLICIES)


def select_groups(current, previous, groups, *, omega_min, omega_max):
    """Fig3.3 steps3-4, explicit B06 tie/fallback/gamma/zero conventions.

    All active non-gamma groups are reconsidered; the printed previous-L
    restriction is not asserted here. First update selects every active group.
    """
    if previous is None:
        return list(groups), {}
    similarities = {}
    for name, indices in groups.items():
        if name == 'gamma':
            continue
        x,y = current[indices],previous[indices]
        nx,ny = np.linalg.norm(x),np.linalg.norm(y)
        similarities[name] = (1. if nx == ny == 0 else 0.) if nx*ny == 0 else float(np.clip(cosine_similarity(x,y),-1,1))
    selected = [k for k,v in similarities.items() if omega_min <= v <= omega_max]
    if not selected and similarities:
        selected = [max(similarities,key=similarities.get)]
    if 'gamma' in groups:
        selected.append('gamma')
    return selected,similarities


def penalty_weights(current, previous, groups, prior_weights):
    """Eq3.20/3.21 B07 policy: group numerator / sum of all group deltas.

    w_k=sum_i delta_ki*exp(-1/delta_ki)/sum_ji delta_ji. At zero delta,
    the term is its limiting value zero. Initial weights=1; if all changes
    are zero retain previous weights. P_k is a diagonal group projector*w_k.
    This repairs ambiguous summation indices and chooses a block embedding;
    it is NOT a claim that the printed equation uniquely specifies this rule.
    """
    if previous is None:
        return {name:1. for name in groups}
    changes = {name:np.abs(current[idx]-previous[idx]) for name,idx in groups.items()}
    denominator = sum(float(d.sum()) for d in changes.values())
    if denominator == 0:
        return dict(prior_weights)
    weights = {}
    for name,delta in changes.items():
        nonzero = delta[delta > 0]
        # exp underflow is the mathematically correct zero limit, not a floor.
        with np.errstate(over='ignore',under='ignore'):
            weights[name] = float(np.sum(nonzero*np.exp(-1/nonzero))/denominator)
    return weights


class FWAdamPlus:
    """Stateful source steps3-12 with explicit policies; no BoxMoment fallback.

    objective supplies loss and gradient on a fixed coordinate layout. Supports
    any nonoverlapping group layout including alpha/beta/h/gamma. The dataset
    adapter currently exposes beta/h/gamma only and declares alpha frozen.
    """
    def __init__(self, size, settings, policy, groups, lower, upper):
        if policy.get('policies') != POLICIES:
            raise ValueError('FWADAM+ requires explicit supported policies')
        self.settings = settings
        self.policy = policy
        self.groups = {k:np.asarray(v,dtype=int) for k,v in groups.items()}
        indices = np.concatenate(list(self.groups.values()))
        if any(not len(v) for v in self.groups.values()) or not np.array_equal(np.sort(indices),np.arange(size)):
            raise ValueError('FWADAM+ groups must partition every parameter exactly once')
        self.lower,self.upper = finite_array(lower),finite_array(upper)
        if self.lower.shape != (size,) or self.upper.shape != (size,) or np.any(self.lower > self.upper):
            raise ValueError('invalid explicit FWADAM+ box')
        self.t = 0
        self.m,self.v,self.cumulative = (np.zeros(size) for _ in range(3))
        self.previous = None
        self.weights = {k:1. for k in self.groups}
        self.omega_min = float(policy['omega_min'])

    def step(self, parameters, objective):
        p = finite_array(parameters,'parameters',1)
        if p.shape != self.m.shape or np.any(p < self.lower) or np.any(p > self.upper):
            raise ValueError('FWADAM+ parameters outside explicit box')
        loss,gradient = objective(p)
        g = finite_array(gradient,'gradient',1)
        if g.shape != p.shape or not np.isfinite(loss):
            raise ValueError('FWADAM+ finite matching loss/gradient required')
        selected,similarities = select_groups(p,self.previous,self.groups,
            omega_min=self.omega_min,omega_max=self.policy['omega_max'])
        weights = penalty_weights(p,self.previous,self.groups,self.weights)
        indices = np.sort(np.concatenate([self.groups[k] for k in selected]))
        self.t += 1
        cfg = self.settings
        mt,vt = moment_update(g[indices],self.m[indices],self.v[indices],
            rho1=cfg['rho1'],rho2=cfg['rho2'],decay=cfg['decay'],t=self.t)
        self.m[indices],self.v[indices] = mt,vt
        self.cumulative[indices] += mt
        # Exact diagonal evaluation of ||sum_k P_k*x||^2 (source step8),
        # equivalent to explicit dense projectors, without quadratic RAM.
        diagonal = np.zeros(len(p))
        for name in selected:
            diagonal[self.groups[name]] = weights[name]
        objective_gradient = cfg['eta']*self.cumulative[indices]+2*diagonal[indices]**2*p[indices]
        oracle = linear_minimization_box(objective_gradient,self.lower[indices],self.upper[indices],
                                        zero_gradient_solution=p[indices])
        moving = vt > 0
        proposal = p[indices].copy()
        if moving.any():
            proposal[moving] = parameter_update(p[indices][moving],oracle[moving],vt[moving],t=self.t)
        if not np.isfinite(proposal).all():
            raise ValueError('nonfinite FWADAM+ source update')
        projected = np.clip(proposal,self.lower[indices],self.upper[indices])
        updated = p.copy()
        updated[indices] = projected
        after,_ = objective(updated)
        if not np.isfinite(after):
            raise ValueError('nonfinite objective after FWADAM+ update')
        threshold_before = self.omega_min
        self.omega_min = advance_similarity_threshold(self.omega_min,self.policy['omega_max'],
            update_due=self.t % self.policy['threshold_period'] == 0)
        self.previous = p.copy()
        self.weights = weights
        return updated,dict(optimizer=NAME,optimizer_step=self.t,
            objective_before=float(loss),objective_after=float(after),
            selected_groups=','.join(selected),cosine_similarities=similarities,
            penalty_weights=dict(weights),omega_min_before=threshold_before,omega_min_after=self.omega_min,
            zero_moment_coordinates=int((~moving).sum()),
            projected_coordinates=int(np.count_nonzero(proposal != projected)),
            parameter_step_norm=float(np.linalg.norm(updated-p)),
            linear_oracle_calls=1,source_moment_calls=1,source_update_calls=int(moving.any()),
            accepted=True,loss_decreased=bool(after < loss),paper_parity=False)

    def extra_state(self):
        return dict(optimizer=NAME,previous=None if self.previous is None else self.previous.tolist(),
                    weights=self.weights,omega_min=self.omega_min)

    def restore_extra_state(self, state):
        if state.get('optimizer') != NAME or set(state['weights']) != set(self.groups):
            raise ValueError('FWADAM+ checkpoint optimizer/group mismatch')
        previous = state['previous']
        self.previous = None if previous is None else finite_array(previous,'previous parameters',1)
        if self.previous is not None and self.previous.shape != self.m.shape:
            raise ValueError('invalid FWADAM+ previous vector')
        self.weights = {k:float(v) for k,v in state['weights'].items()}
        self.omega_min = float(state['omega_min'])
        if any(not np.isfinite(v) or v < 0 for v in self.weights.values()) or not np.isfinite(self.omega_min) or self.omega_min < 0:
            raise ValueError('invalid FWADAM+ scalar state')


def coefficient_optimizer(size, settings, policy, *, boundary_count=3):
    """Explicit adapter: beta[R+1], h/hprime[2*boundary_count*R], gamma[1].

    boundary_count=4 is the user ABCD extension F04, not the source triangle.

    Alpha is absent from this layout, NOT a dummy zero-gradient trained group.
    Box domains resolve B05 explicitly; their values are saved in configuration.
    """
    stride = 1+2*boundary_count
    count = (size-2)//stride
    if boundary_count not in (3,4) or count < 1 or size != stride*count+2:
        raise ValueError('unexpected dataset coefficient layout')
    groups = dict(beta=np.arange(count+1),h=np.arange(count+1,size-1),gamma=np.array([size-1]))
    lower = np.full(size,policy['coefficient_lower']);lower[-1]=0.
    upper = np.full(size,policy['beta_upper']);upper[count+1:-1]=policy['h_upper'];upper[-1]=1.
    return FWAdamPlus(size,settings,policy,groups,lower,upper)
