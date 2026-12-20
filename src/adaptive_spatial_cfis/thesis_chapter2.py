"""User ABCD on the full-thesis Chapter 2 flow (Spatial CFIS, pp.35-43).

Variant user_abcd_thesis_chapter2_v9. Readable reference kernels, no vectorised
shortcut beyond NumPy. Sources: Fig2.1, Steps 1-6, Eqs2.1-2.19, Algorithm 2.1
and the worked example pp.45-57. Scope, status and policies:
docs/chapter2_alignment_report.md. This is NOT Adaptive CFIS++/FWADAM+ parity.

Rule geometry follows the user's GeoGebra construction "luat hinh thang"
(https://www.geogebra.org/3d/yvzsmuys, exported to
paper/user_joint_fcm/geogebra_luat_hinh_thang.txt): each trapezoid is swept
into a prism along the other axis and the rule domain is the intersection of
the two prisms, so the membership is min(mu_amplitude, mu_HoD).
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from .geometry.halfspaces import contains
from .geometry.rule_domain import convex_polyhedron
from .validation import finite_array, same_shape
from .variant_training import unpack_parameters

COEFFICIENT_LOWER = 1e-3  # ASSUMED: Algorithm 2.1 has no box; Eqs2.15-2.16 need sum(h)>0.
COEFFICIENT_UPPER = 2.    # Existing VariantRule contract for h/h_prime.
PLANE_TOLERANCE = 1e-10   # Same tolerance as interior_vertical_firing.
FLAT_TOLERANCE = 1e-9     # Below this a channel width cannot carry a 3D face.


def flat_axes(parameters):
    """(x_flat,y_flat): a straight-line channel (a=d) has a zero-width prism."""
    a,_,_,d,ap,_,_,dp = parameters
    return dp-ap <= FLAT_TOLERANCE,d-a <= FLAT_TOLERANCE


def is_flat(rule):
    return any(flat_axes(tuple(float(p) for p in rule.parameters)))


def channel_membership(values, a, b, c, d):
    """Line, triangle or trapezoid graph: core [b,c]=1, ramps on a<b and c<d."""
    v = np.asarray(values,dtype=np.float64)
    result = np.zeros_like(v)
    result[(v >= b)&(v <= c)] = 1.
    if a < b:
        left = (v > a)&(v < b)
        result[left] = (v[left]-a)/(b-a)
    if c < d:
        right = (v > c)&(v < d)
        result[right] = (d-v[right])/(d-c)
    return result


def prism_membership(parameters, xy):
    """Height of the prism intersection above xy=[HoD,amplitude]: min of the two graphs."""
    a,b,c,d,ap,bp,cp,dp = parameters
    return np.minimum(channel_membership(xy[:,1],a,b,c,d),channel_membership(xy[:,0],ap,bp,cp,dp))


def _flat_firing(parameters, xy):
    """Zero-volume rule: min of the two graphs on the line itself; no delta can reach it."""
    return prism_membership(parameters,xy)


@lru_cache(maxsize=4096)
def _abcd_domain(parameters):
    """Intersection of the two prisms of the user's GeoGebra construction.

    x=HoD, y=amplitude, z=membership. The amplitude trapezoid (a,b,c,d) swept
    along x is P_X={0<=z<=mu_X(y)}; the HoD trapezoid (a',b',c',d') swept along y
    is P_H={0<=z<=mu_H(x)}. Their intersection is the convex hull of the base
    rectangle [a',d']x[a,d] at z=0 and the core rectangle [b',c']x[b,c] at z=1
    (GeoGebra points T,R,S,Q and E,F,G,H). Every cross-section along one axis
    is that channel's figure: trapezoid, triangle (b=c) or line (a=b=c=d).
    """
    if any(flat_axes(parameters)):
        raise ValueError('zero-volume rule has no 3D polyhedron; use firing, which handles it')
    a,b,c,d,ap,bp,cp,dp = parameters
    points = [(x,y,0.) for x in (ap,dp) for y in (a,d)]
    points += [(x,y,1.) for x in (bp,cp) for y in (b,c)]
    vertices = np.unique(np.array(points,dtype=np.float64),axis=0)
    hull = ConvexHull(vertices)
    used = np.unique(hull.simplices)
    remap = np.full(len(vertices),-1,dtype=int)
    remap[used] = np.arange(len(used))
    vertices = vertices[used]
    return convex_polyhedron(vertices,remap[hull.simplices],interior=vertices.mean(axis=0),
        evidence='user GeoGebra construction yvzsmuys: intersection of two trapezoid prisms, membership min(mu_X,mu_HoD)')


def domain(rule):
    return _abcd_domain(tuple(float(p) for p in rule.parameters))


def place_in_domain(shape, xy, *, factor=None):
    """Step 4.1 p.52: move exterior points of one rule into its base polygon.

    xy=[HoD,amplitude]. Step1: exterior negative coordinates become positive,
    the coordinate-wise reading of p.52 "x hoặc y < 0 chia cho -delta".
    Step3: points nearer the origin than the base (region 1) are multiplied by
    delta, the rest (region 2) divided by delta, delta in [1,255].

    factor=None is the named per-pixel policy: the literal shared-delta search
    has no valid solution in general (register B04), so each point takes the
    midpoint of its feasible delta interval. An explicit factor applies one
    shared delta, as the worked example does. Returns (points, valid, inside,
    moved); invalid points have no feasible delta and are never clipped.
    """
    xy = finite_array(xy,'xy',2)
    if xy.shape[1] != 2:
        raise ValueError('xy must have shape [pixels,2], x=HoD,y=amplitude')
    def inside_base(points):
        return contains(shape.planes,np.column_stack([points,np.zeros(len(points))]),tolerance=PLANE_TOLERANCE)
    inside = inside_base(xy)
    result = xy.copy()
    result[~inside] = np.abs(xy[~inside])
    remaining = ~inside_base(result)
    moved = ~inside
    if not remaining.any():
        return result,np.ones(len(xy),dtype=bool),inside,moved
    q = result[remaining]
    low,high = np.zeros(len(q)),np.full(len(q),np.inf)
    feasible = np.ones(len(q),dtype=bool)
    for a,b,_,d in shape.planes:
        slope = a*q[:,0]+b*q[:,1]
        positive,negative = slope > 1e-14,slope < -1e-14
        bound = np.divide(-d,slope,out=np.zeros(len(q)),where=positive|negative)
        high[positive] = np.minimum(high[positive],bound[positive])
        low[negative] = np.maximum(low[negative],bound[negative])
        feasible &= positive|negative|(d <= PLANE_TOLERANCE)
    inner = low > 1
    if factor is None:
        lower = np.maximum(low,np.where(inner,1.,1/255))
        upper = np.minimum(high,np.where(inner,255.,1.))
        feasible &= upper > lower+1e-12
        scale = (lower+upper)/2
    else:
        if not np.isfinite(factor) or not 1 <= factor <= 255:
            raise ValueError('p.52 requires exterior factor in [1,255]')
        scale = np.where(inner,float(factor),1/float(factor))
        feasible &= (scale >= low-1e-12)&(scale <= high+1e-12)
    result[remaining] = q*scale[:,None]
    valid = np.ones(len(xy),dtype=bool)
    valid[remaining] = feasible
    return result,valid,inside,moved


def firing(rules, amplitude, hod, counters=None, *, factor=None):
    """mu[pixel,rule]: height of the prism intersection after the Step 4.1 movement.

    The height is evaluated in closed form as min(mu_X, mu_HoD) at the moved
    point; tests check it equals the polyhedron height interior_vertical_firing.
    """
    x,y = finite_array(amplitude,'amplitude'),finite_array(hod,'HoD')
    same_shape(x,y)
    xy = np.column_stack([y.ravel(),x.ravel()])
    result = np.zeros((len(xy),len(rules)),dtype=np.float64)
    for j,rule in enumerate(rules):
        if is_flat(rule):
            result[:,j] = _flat_firing(tuple(float(p) for p in rule.parameters),xy)
            if counters is not None:
                counters['flat_rule_evaluations'] = counters.get('flat_rule_evaluations',0)+1
            continue
        parameters = tuple(float(p) for p in rule.parameters)
        shape = domain(rule)
        points,valid,_,moved = place_in_domain(shape,xy,factor=factor)
        if valid.any():
            result[valid,j] = prism_membership(parameters,points[valid])
        if counters is not None:
            counters['exterior_point_rule_pairs'] = counters.get('exterior_point_rule_pairs',0)+int(moved.sum())
            counters['unreachable_point_rule_pairs'] = counters.get('unreachable_point_rule_pairs',0)+int((~valid).sum())
    if counters is not None:
        counters['zero_total_membership_pixels'] = counters.get('zero_total_membership_pixels',0)+int((result.sum(axis=1) == 0).sum())
    return result


def defuzzify(boundaries, coefficients):
    """Eqs2.15-2.16 with four terms; h=(1,1,1,1) at b=c is the printed (1,2,1)."""
    p,h = finite_array(boundaries,'boundaries',2),finite_array(coefficients,'coefficients',2)
    same_shape(p,h)
    if np.any(h.sum(axis=1) <= 0):
        raise ValueError('positive defuzzification denominator required')
    return np.sum(h*p,axis=1)/h.sum(axis=1)


def infer_details(parameters, boundaries, current, memberships):
    """Eqs2.13-2.14 (rule-wise DEF, shared min-membership) then Eqs2.18-2.19.

    ASSUMED: rows with zero total membership are undefined in Eq2.13; they
    fall back to persistence (O_Rel=x, O_Img=0), are marked and leave the loss.
    Here x=X^(t-1) is the latest image before the predicted X^(t).
    """
    p = finite_array(boundaries,'boundaries',2)
    mu,x = finite_array(memberships,'memberships',2),finite_array(current,'current',1)
    if p.shape[1] != 8 or mu.shape != (len(x),len(p)):
        raise ValueError('expected [R,8] boundaries and [pixels,R] memberships')
    _,h,hp,alpha = unpack_parameters(parameters,len(p),4)
    amplitude_def,hod_def = defuzzify(p[:,:4],h),defuzzify(p[:,4:],hp)
    total = mu.sum(axis=1)
    defined = total > 0
    weights = np.divide(mu,total[:,None],out=np.zeros_like(mu),where=total[:,None] > 0)
    real = np.where(defined,weights @ amplitude_def,x)
    phase = np.where(defined,weights @ hod_def,0.)
    phase_prediction = x*(1+phase)
    return dict(real=real,phase=phase,phase_prediction=phase_prediction,alpha=alpha,defined=defined,
                weights=weights,amplitude_def=amplitude_def,hod_def=hod_def,h=h,h_prime=hp,
                combined=alpha*real+(1-alpha)*phase_prediction)


def infer(parameters, boundaries, current, memberships):
    return infer_details(parameters,boundaries,current,memberships)['combined']


def _sqrt_sse(residual):
    return float(np.sqrt(np.sum(residual**2)))


def defuzzification_gradient(parameters, boundaries, current, memberships, target):
    """Step 5: Eq2.17 per channel; each channel only depends on its own h.

    Eq2.17 cites Eqs2.13-2.14 without saying how h_prime meets the target.
    ASSUMED from Fig2.1: h fits O_Rel and h_prime fits O'_Img (Eq2.18), both
    against X^(t). Returns (loss_real+loss_phase, gradient, parts).
    """
    p = np.asarray(boundaries,dtype=np.float64)
    d = infer_details(parameters,p,current,memberships)
    y = finite_array(target,'target',1)
    same_shape(y,d['real'])
    keep = d['defined']
    if not keep.any():
        raise ValueError('no pixel has defined Eq2.13 membership')
    real_error,phase_error = (d['real']-y)*keep,(d['phase_prediction']-y)*keep
    real_loss,phase_loss = _sqrt_sse(real_error),_sqrt_sse(phase_error)
    gradient = np.zeros_like(np.asarray(parameters,dtype=np.float64))
    count = len(p)
    gh,ghp = np.zeros((count,4)),np.zeros((count,4))
    if real_loss > 0:
        gh = (real_error @ d['weights']/real_loss)[:,None]*(p[:,:4]-d['amplitude_def'][:,None])/d['h'].sum(axis=1,keepdims=True)
    if phase_loss > 0:
        scaled = np.asarray(current,dtype=np.float64)*phase_error/phase_loss
        ghp = (scaled @ d['weights'])[:,None]*(p[:,4:]-d['hod_def'][:,None])/d['h_prime'].sum(axis=1,keepdims=True)
    gradient[count+1:-1] = np.r_[gh.ravel(),ghp.ravel()]
    return real_loss+phase_loss,gradient,dict(real_loss=real_loss,phase_loss=phase_loss)


def dependency_gradient(parameters, boundaries, current, memberships, target):
    """Step 6: Adam on alpha with Eq2.17 of the combined image (Eq2.19)."""
    d = infer_details(parameters,boundaries,current,memberships)
    y = finite_array(target,'target',1)
    same_shape(y,d['combined'])
    keep = d['defined']
    if not keep.any():
        raise ValueError('no pixel has defined Eq2.13 membership')
    error = (d['combined']-y)*keep
    loss = _sqrt_sse(error)
    gradient = np.zeros_like(np.asarray(parameters,dtype=np.float64))
    if loss > 0:
        gradient[-1] = float(error @ (d['real']-d['phase_prediction'])/loss)
    return loss,gradient


class ThesisAdam:
    """Algorithm 2.1 p.43 literally: printed defaults and printed line order.

    Loss sign and bias corrections are as printed. ASSUMED box after line 8.
    `cumulative` stays zero only because the checkpoint format stores it.
    """
    def __init__(self, size, settings):
        self.alpha = settings['adam_alpha']
        self.beta1 = settings['adam_beta1']
        self.beta2 = settings['adam_beta2']
        self.epsilon = settings['adam_epsilon']
        self.t = 0
        self.m = np.zeros(size)
        self.v = np.zeros(size)
        self.cumulative = np.zeros(size)

    def step(self, parameters, gradient):
        """Inactive coordinates have zero gradient, so they stay unchanged."""
        theta,g = finite_array(parameters,'parameters',1),finite_array(gradient,'gradient',1)
        same_shape(theta,g)
        self.t += 1
        self.m = self.beta1*self.m+(1-self.beta1)*g
        self.v = self.beta2*self.v+(1-self.beta2)*g**2
        m_hat = self.m/(1-self.beta1**self.t)
        v_hat = self.v/(1-self.beta2**self.t)
        updated = theta-self.alpha*m_hat/(np.sqrt(v_hat)+self.epsilon)
        count = (len(theta)-2)//9
        updated[count+1:-1] = np.clip(updated[count+1:-1],COEFFICIENT_LOWER,COEFFICIENT_UPPER)
        updated[-1] = np.clip(updated[-1],0.,1.)
        return updated,float(np.linalg.norm(updated-theta))


def coefficient_masks(count):
    """Boolean masks of h+h_prime and alpha in the existing parameter vector."""
    size = 9*count+2
    defuzzification,dependency = np.zeros(size,dtype=bool),np.zeros(size,dtype=bool)
    defuzzification[count+1:-1] = True
    dependency[-1] = True
    return defuzzification,dependency
