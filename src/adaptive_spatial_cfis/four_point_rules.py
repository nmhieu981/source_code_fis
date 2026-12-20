"""ASSUMED user-requested ABCD extension, 2026-10-28 (docs/four_point_variant.md).

Source: supplied handwritten image, equations b,c,a,d. Quantile, tail,
degeneracy and joint-domain choices are named experimental policies, not [27].
"""
import numpy as np
from scipy.spatial import ConvexHull
from .validation import finite_array, same_shape
from .variant_rules import VariantRule
from .geometry.rule_domain import convex_polyhedron


def weighted_quantile(values, weights, probability):
    """Observed inverse weighted CDF; user-delegated quantile policy (F01)."""
    x, u = finite_array(values, 'values', 1), finite_array(weights, 'weights', 1)
    same_shape(x, u)
    if np.any((u < 0) | (u > 1)) or u.sum() <= 0 or not 0 <= probability <= 1:
        raise ValueError('positive total memberships in [0,1] and probability in [0,1] required')
    order = np.argsort(x, kind='stable')
    order = order[u[order] > 0]
    cumulative = np.cumsum(u[order])
    index = min(int(np.searchsorted(cumulative, probability*cumulative[-1], side='left')), len(order)-1)
    return float(x[order[index]])


def classify_shape(a, b, c, d):
    """Name the a,b,c,d figure: line, triangle or trapezoid, with right-angled forms."""
    if a == d:
        return 'line'
    if b == c:
        return 'right_triangle' if a == b or c == d else 'triangle'
    if a == b and c == d:
        return 'rectangle'
    return 'right_trapezoid' if a == b or c == d else 'trapezoid'


def four_point_boundaries(values, weights, *, rho, k, min_half_width, boundary_tolerance=1e-12, center=None, keep_shapes=False):
    """User formula b=v-rho*(v-Q25), c=v+rho*(Q75-v), a/d tail expansion.

    Typeset source: paper/user_joint_fcm/abcd_formula_typeset.png. center=None
    keeps the V4-V6 weighted median; V8 passes the FCM center (thesis Eq2.7).
    keep_shapes=True is the V8 user contract a<=b<=c<=d: line, triangle and
    trapezoid are all valid, so nothing is widened by min_half_width. Only
    rounding-size gaps within boundary_tolerance collapse to exact equality.

    F01: v=weighted median; tails x<=b and x>=c, each normalized by its
    OWN membership sum. F02: core/ramp widths within boundary_tolerance
    collapse to the median / expand to min_half_width, with a recorded trace.
    Return trace so the unexpanded formula and any repair remain inspectable.
    """
    controls = finite_array([rho, k, min_half_width,boundary_tolerance], 'boundary controls', 1)
    if not 0 <= controls[0] <= 1 or controls[1] <= 0 or controls[2] <= 0 or not 0 <= boundary_tolerance < min_half_width:
        raise ValueError('rho in [0,1], k>0 and min_half_width>0 required')
    q25, median, q75 = [weighted_quantile(values, weights, p) for p in (.25, .5, .75)]
    v = median if center is None else float(center)
    if not np.isfinite(v):
        raise ValueError('finite ABCD center required')
    b, c = v-rho*(v-q25), v+rho*(q75-v)
    # Algebraically identical subset means evaluated relative to their threshold.
    # Constant samples remain exact and rounding cannot reverse a ramp (F02).
    values,weights = np.asarray(values,dtype=float),np.asarray(weights,dtype=float)
    means = []
    for threshold,mask in ((b,values <= b),(c,values >= c)):
        mass = weights[mask].sum()
        if mass <= 0:
            raise ValueError('empty or zero-membership tail')
        means.append(float(threshold+np.dot(values[mask]-threshold,weights[mask])/mass))
    left,right = means
    with np.errstate(over='ignore', invalid='ignore'):
        a, d = b-k*(b-left), c+k*(right-c)
    raw = finite_array([a,b,c,d], 'computed boundaries', 1)
    if keep_shapes:
        if d-a <= boundary_tolerance:
            a = b = c = d = (a+d)/2
        else:
            if c-b <= boundary_tolerance:
                b = c = (b+c)/2
            if b-a <= boundary_tolerance:
                a = b
            if d-c <= boundary_tolerance:
                d = c
        bounds = finite_array([a,b,c,d],'boundaries',1)
        if not a <= b <= c <= d:
            raise ValueError('boundaries require a<=b<=c<=d; no sorting or clipping')
        return bounds, dict(center=v, weighted_median=median, center_source='weighted_median' if center is None else 'fcm_center',
                            q25=q25, q75=q75, left_mean=left, right_mean=right, raw_boundaries=raw.tolist(),
                            expanded_ramps=[], collapsed_core=False, shape=classify_shape(a,b,c,d), status='confirmed_formula')
    collapsed_core = 0 < c-b <= boundary_tolerance
    if collapsed_core:
        b = c = v
    expanded = []
    if b-a <= boundary_tolerance:
        a = b-min_half_width
        expanded.append('left')
    if d-c <= boundary_tolerance:
        d = c+min_half_width
        expanded.append('right')
    bounds = finite_array([a,b,c,d], 'boundaries', 1)
    if not a < b <= c < d:
        raise ValueError('boundaries require a<b<=c<d; no sorting or clipping')
    return bounds, dict(center=v, weighted_median=median, center_source='weighted_median' if center is None else 'fcm_center', q25=q25, q75=q75, left_mean=left, right_mean=right,
                       raw_boundaries=raw.tolist(), expanded_ramps=expanded, collapsed_core=bool(collapsed_core),status='assumed')


def trapezoidal_membership(values, boundaries):
    """F03 reference: linear ramps, unit plateau; b=c gives a triangle."""
    x = finite_array(values, 'values')
    p = finite_array(boundaries, 'boundaries', 1)
    if p.shape != (4,) or not p[0] < p[1] <= p[2] < p[3]:
        raise ValueError('four ordered boundaries a<b<=c<d required')
    a,b,c,d = p
    return np.maximum(0., np.minimum(1., np.minimum((x-a)/(b-a), (d-x)/(d-c))))


def firing(rules, amplitude, hod):
    """F03 joint height=min(mu_amplitude,mu_HoD); no bounding-box surrogate."""
    x,y = finite_array(amplitude),finite_array(hod)
    same_shape(x,y)
    return np.column_stack([np.minimum(trapezoidal_membership(x.ravel(),r.parameters[:4]),
                                      trapezoidal_membership(y.ravel(),r.parameters[4:])) for r in rules])


def domain(rule):
    """F03 exact polyhedron under min of two trapezoids; shared-grid compatible.

    Bottom rectangle at z=0, plateau rectangle/segment/point at z=1.
    The convex hull equals the intersection of the four linear ramp halfspaces.
    Deduplication supports either or both channels becoming triangular.
    """
    a,b,c,d,ap,bp,cp,dp = rule.parameters
    vertices = np.unique(np.array([[h,x,z] for z,xs,hs in
        ((0.,(a,d),(ap,dp)), (1.,(b,c),(bp,cp))) for x in xs for h in hs]), axis=0)
    hull = ConvexHull(vertices)
    used = np.unique(hull.simplices)
    remap = np.full(len(vertices),-1,dtype=int)
    remap[used] = np.arange(len(used))
    vertices = vertices[used]
    return convex_polyhedron(vertices,remap[hull.simplices],interior=vertices.mean(axis=0),
        evidence='ASSUMED F03 user ABCD variant: exact min of two trapezoidal memberships')


def fcm_rules(amplitude, hod, source_image, config, next_id, rng):
    """User screenshots Eqs2.3-2.6/p39: joint Euclidean FCM, then ABCD.

    ASSUMED bridge: all pixels contribute to each cluster's ABCD with U[:,j].
    Argmax labels only determine coordinates/support and min_pixels filtering.
    Initialization: seeded uniform centers in observed coordinate ranges.
    Coincident centers/samples fail explicitly via the source reference kernel.
    """
    from .inference.clustering import fcm_from_explicit_centers
    x,y = finite_array(amplitude,'amplitude',2),finite_array(hod,'HoD',2)
    same_shape(x,y)
    points = np.column_stack([x.ravel(),y.ravel()])
    f,shape = config['fcm'],config['four_point']
    from .variant_config import FCM_SIGNED_VARIANT_NAME,CHAPTER2_VARIANT_NAME,PFS_VARIANT_NAME
    chapter2 = config['project']['variant_name'] in (CHAPTER2_VARIANT_NAME,PFS_VARIANT_NAME)
    raw_signed = config['project']['variant_name'] == FCM_SIGNED_VARIANT_NAME
    signed = (config['variant']['policies']['hod'] == 'signed_eq2_2_divide_255_before_fcm'
              if chapter2 else raw_signed)
    # Example Step2.1 p.46 clusters in [0,1]; V6 keeps its raw 0..255 adapter.
    scale = 255. if raw_signed else 1.
    lower_hod = -scale if signed else 0.
    if len(points) < f['clusters'] or np.any((x < 0)|(x > scale)) or np.any((y < lower_hod)|(y > scale)):
        raise ValueError('FCM amplitude/HoD outside declared scale or insufficient pixels')
    centers = rng.uniform(points.min(axis=0),points.max(axis=0),size=(f['clusters'],2))
    result = fcm_from_explicit_centers(points,centers,fuzzifier=f['fuzzifier'],
        iterations=f['iterations'],tolerance=f['tolerance'])
    u = result['memberships']
    labels = u.argmax(axis=1).reshape(x.shape).astype(np.int32)
    rules,traces = [],[]
    for j in range(f['clusters']):
        rows,cols = np.nonzero(labels == j)
        if len(rows) < config['rules']['min_pixels']:
            continue
        bounds,details = [],[]
        # FCM runs in source grayscale units; downstream ABCD uses declared /255 adapter.
        for channel,values in enumerate((points[:,0]/scale,points[:,1]/scale)):
            center = result['centers'][j,channel]/scale if chapter2 else None
            p,trace = four_point_boundaries(values,u[:,j],rho=shape['rho'],k=shape['k'],center=center,keep_shapes=chapter2,
                min_half_width=config['rules']['min_half_width'],boundary_tolerance=shape['boundary_tolerance'])
            bounds.extend(p);details.append(trace)
        rules.append(VariantRule(f'v{next_id}',bounds,len(rows),source_image,
            np.column_stack([rows,cols]),1.,np.ones(4),np.ones(4)))
        traces.append(dict(rule_id=f'v{next_id}',cluster=j,amplitude=details[0],hod=details[1]))
        next_id += 1
    if not rules:
        raise ValueError('FCM produced no cluster satisfying min_pixels')
    diagnostic = dict(stage='joint_fcm',status='assumed',source='user screenshots Eqs2.3-2.6 p39',
        fcm_input_scale=scale,rule_coordinate_scale=1.,hod_policy='signed' if signed else 'absolute',
        initial_centers=centers.tolist(),centers=result['centers'].tolist(),
        membership_centers=result['membership_centers'].tolist(),
        membership_stage=result['membership_stage'],iterations_run=result['iterations_run'],
        stopping=result['stopping'],history=[dict(iteration=h['iteration'],center_change=h['center_change'],
            objective_after_center_update=h['objective_after_center_update']) for h in result['history']],rules=traces)
    return rules,next_id,labels,diagnostic,u.reshape(*x.shape,f['clusters'])


def histogram_rules(amplitude, hod, weights, source_image, config, next_id):
    """F01 histogram regions retain original coordinates and paired eight bounds."""
    x,y,u = [finite_array(v,n,2) for v,n in ((amplitude,'amplitude'),(hod,'HoD'),(weights,'weights'))]
    same_shape(x,y,u)
    if np.any((x < 0)|(x > 1)|(y < 0)|(y > 1)):
        raise ValueError('four-point histogram expects normalized amplitude and absolute HoD')
    settings,shape = config['rules'],config['four_point']
    ni,nh = settings['amplitude_bins'],settings['hod_bins']
    labels = np.minimum((x*ni).astype(int),ni-1)*nh+np.minimum((y*nh).astype(int),nh-1)
    rules,traces = [],[]
    for label in np.unique(labels):
        rows,cols = np.nonzero(labels == label)
        if len(rows) < settings['min_pixels']:
            continue
        bounds,details = [],[]
        for values in (x[rows,cols],y[rows,cols]):
            p,trace = four_point_boundaries(values,u[rows,cols],rho=shape['rho'],k=shape['k'],
                                            min_half_width=settings['min_half_width'],boundary_tolerance=shape['boundary_tolerance'])
            bounds.extend(p)
            details.append(trace)
        rule = VariantRule(f'v{next_id}',bounds,len(rows),source_image,np.column_stack([rows,cols]),
                           1.,np.ones(4),np.ones(4))
        rules.append(rule)
        traces.append(dict(rule_id=rule.rule_id,amplitude=details[0],hod=details[1]))
        next_id += 1
    if not rules:
        raise ValueError('histogram contains no group with min_pixels')
    return rules,next_id,labels.astype(np.int32),traces
