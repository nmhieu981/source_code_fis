"""[27] Appendix B p.4544: vertical height inside an explicit polyhedron."""
import numpy as np
from ..validation import finite_array, positive_scalar
from ..geometry.halfspaces import contains
from ..exceptions import UnresolvedSpecificationError


def interior_vertical_firing(domain, xy):
    """Plane intersection with the same 1e-10 plane-distance tolerance as contains.

    A06 numerical policy: validate at z=0 before division by the face's z
    coefficient. Remove only negative RHS within that plane tolerance; testing
    the divided height against 1e-10 would amplify residuals on shallow faces.
    Real exterior points still raise B04; this is not an exterior transform.
    """
    xy = finite_array(xy, "xy", 2)
    if xy.shape[1] != 2:
        raise ValueError("xy must have shape [pixels,2], matching domain axes")
    plane_tolerance = 1e-10
    if not contains(domain.planes,np.column_stack([xy,np.zeros(len(xy))]),
                    tolerance=plane_tolerance).all():
        raise UnresolvedSpecificationError("outside-domain firing transform", ["B04"])
    lower = np.full(len(xy),-np.inf)
    upper = np.full(len(xy),np.inf)
    for a,b,c,d in domain.planes:
        rhs = -(xy @ np.array([a,b])+d)
        rhs = np.where((rhs < 0)&(rhs >= -plane_tolerance),0.,rhs)
        if abs(c) < 1e-14:
            if np.any(rhs < -1e-10):
                raise UnresolvedSpecificationError("outside-domain firing transform", ["B04"])
        elif c > 0:
            upper = np.minimum(upper,rhs/c)
        else:
            lower = np.maximum(lower,rhs/c)
    if np.any(upper < lower-1e-10) or not np.isfinite(upper).all() or np.any(lower > 1e-10):
        raise UnresolvedSpecificationError("outside-domain firing transform", ["B04"])
    # Only remove roundoff at the mathematical boundary, not scientific extrapolation.
    if np.any(upper < -1e-10) or np.any(upper > 1+1e-10):
        raise ValueError("domain height outside [0,1]")
    return np.clip(upper,0.,1.)


def thesis_divided_coordinate_firing(domain, xy, *, divisor):
    """Thesis summary printed p.12 (PDF14), Spatial CFIS step4.1.

    Divide only exterior coordinates by the explicitly supplied positive
    alpha. Preserve interior coordinates. This is the summary-only division policy, not the full p.52
    two-region/search procedure; invalid transformed points raise B04. Applying
    this division follows full thesis p.41/PDF55; p.77/PDF91 explicitly inherits
    Spatial CFIS inference for Co-Spatial. Divisor selection and the printed
    numerical example are still unresolved, so a named policy is required.
    """
    xy = finite_array(xy, 'xy', 2)
    if xy.shape[1] != 2:
        raise ValueError('xy must have shape [pixels,2], matching domain axes')
    divisor = positive_scalar(divisor, 'exterior divisor')
    exterior = ~contains(domain.planes,np.column_stack([xy,np.zeros(len(xy))]))
    transformed = xy.copy()
    transformed[exterior] /= divisor
    firing = interior_vertical_firing(domain,transformed)
    return dict(firing=firing,transformed_coordinates=transformed,exterior_mask=exterior,
                divisor=divisor,policy='thesis_chapter2_division',
                source='full user thesis p.41/PDF55 step4.1; p.77/PDF91 step4 inheritance',
                automatic_divisor_selection=False)


def thesis_region_coordinate_firing(rule, xy, *, factor, factor_policy="shared_per_rule"):
    """Full thesis p.52/PDF66 step3: multiply inner, divide outer points.

    Positive coordinates only, x=HoD,y=amplitude, as the explicit [27] base.
    Region1 is triangle OAA': x/a_prime+y/a < 1. Original interior points
    stay fixed. Zero/negative exterior handling is not completed by the source
    (step1 changes negatives without a formula); fail rather than abs/clip.
    Factor must be explicit; this does not assume literal search succeeds.
    Per-pixel factors require the separately named explicit_per_pixel_variant
    policy; the source describes a shared factor and does not verify that extension.
    """
    from ..geometry.rule_domain import reference27_domain
    domain = reference27_domain(rule)
    xy = finite_array(xy,'xy',2)
    if xy.shape[1] != 2:
        raise ValueError('xy must have shape [pixels,2], x=HoD,y=amplitude')
    if factor_policy == 'shared_per_rule':
        factor = positive_scalar(factor,'exterior factor')
        factors = np.full(len(xy),factor)
    elif factor_policy == 'explicit_per_pixel_variant':
        factors = finite_array(factor,'per-pixel exterior factors',1)
        if factors.shape != (len(xy),):
            raise ValueError('one explicit factor per point required')
        factor = factors.copy()
    else:
        raise ValueError('unknown factor policy')
    if np.any((factors < 1)|(factors > 255)):
        raise ValueError('full thesis p.52 requires exterior factor in [1,255]')
    exterior = ~contains(domain.planes,np.column_stack([xy,np.zeros(len(xy))]))
    if np.any(xy[exterior] <= 0):
        raise UnresolvedSpecificationError('zero/negative exterior coordinate update',['B04'])
    inner = exterior & (xy[:,0]/rule.a_prime+xy[:,1]/rule.a < 1)
    outer = exterior & ~inner
    transformed = xy.copy()
    transformed[inner] *= factors[inner,None]
    transformed[outer] /= factors[outer,None]
    firing = interior_vertical_firing(domain,transformed)
    return dict(firing=firing,transformed_coordinates=transformed,exterior_mask=exterior,
        inner_mask=inner,outer_mask=outer,factor=factor,factor_policy=factor_policy,policy='thesis_chapter2_regions',
        source='full thesis p.52/PDF66 step3; inheritance p.77/PDF91',status='verified',
        automatic_divisor_selection=False)


def thesis_literal_factor_search(domain, xy, *, epsilon, max_iterations):
    """Diagnostic reference for full thesis p.52/PDF66 steps2.1-2.4.

    [a,b]=[1,255]; trial=original exterior coordinates/delta, delta=(a+b)/2;
    any outside -> a=delta, else b=delta. Stop when consecutive deltas differ
    by < epsilon. max_iterations is a declared resource guard, not source math.
    This predicate is not monotone for a base excluding the origin. Return
    success/failure and all trials; NEVER treat delta convergence as membership.
    No data-dependent bracketing/branch reversal silently repairs the source.
    Negative/zero exterior inputs require the undefined step1 and are rejected.
    """
    xy = finite_array(xy,'xy',2)
    if xy.shape[1] != 2:
        raise ValueError('xy must have shape [pixels,2]')
    epsilon = positive_scalar(epsilon,'factor search epsilon')
    if type(max_iterations) is not int or max_iterations < 2:
        raise ValueError('max_iterations >= 2 required')
    exterior = ~contains(domain.planes,np.column_stack([xy,np.zeros(len(xy))]))
    if np.any(xy[exterior] <= 0):
        raise UnresolvedSpecificationError('zero/negative exterior coordinate update',['B04'])
    if not exterior.any():
        return dict(factor=1.,history=[],converged=True,all_divided_inside=True,
            transformed_coordinates=xy.copy(),exterior_mask=exterior,policy='thesis_literal_factor_search',
            source='full thesis p.52/PDF66; no exterior points to transform',status='verified',paper_parity=False)
    low,high,previous = 1.,255.,None
    history = []
    converged = False
    for iteration in range(1,max_iterations+1):
        factor = (low+high)/2
        transformed = xy.copy()
        transformed[exterior] = xy[exterior]/factor
        inside = contains(domain.planes,np.column_stack([transformed,np.zeros(len(xy))]))
        all_inside = bool(inside.all())
        delta = None if previous is None else abs(factor-previous)
        history.append(dict(iteration=iteration,low=low,high=high,factor=factor,
            change=delta,all_inside=all_inside,outside_count=int((~inside).sum())))
        if all_inside:
            high = factor
        else:
            low = factor
        if delta is not None and delta < epsilon:
            converged = True
            break
        previous = factor
    return dict(factor=factor,history=history,converged=converged,
        all_divided_inside=all_inside,transformed_coordinates=transformed,
        exterior_mask=exterior,policy='thesis_literal_factor_search',
        source='full thesis p.52/PDF66 steps2.1-2.4',
        trial_coordinate_policy='divide original exterior coordinates at each trial',
        status='conflicting',status_note='delta convergence does not guarantee valid transformed points',paper_parity=False)
