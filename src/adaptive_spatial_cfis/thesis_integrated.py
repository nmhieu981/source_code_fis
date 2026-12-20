"""Dataset integration of source kernels under EXPLICIT experimental policies.

This is thesis_integrated_v2, not a verified full FWADAM+/Adaptive reproduction.
Source: full thesis pp.39,52,75,92,97,110,117; [27] AppendixB.
Unresolved automatic choices remain labeled assumed in config/coverage report.
"""
from dataclasses import asdict
import numpy as np
from .types import ImagePair,GaussianParameters,SpatialRule,Evidence
from .data import parse_timestamp
from .paper_features import estimate_adaptive_gaussians
from .membership import gaussian
from .geometry.solution_space import solution_space
from .geometry.rule_domain import reference27_domain
from .geometry.halfspaces import contains
from .inference.firing import thesis_region_coordinate_firing
from .paper_inference import initialize_reference27_sample
from .rule_generation import rules_from_explicit_regions
from .variant_rules import VariantRule,weighted_median_key
from .exceptions import UnresolvedSpecificationError


def _count(counters,name,amount=1):
    counters[name] = counters.get(name,0)+int(amount)


def pair_features(previous,current,previous_metadata,current_metadata,settings,counters):
    """Call p.110 mean/std kernel with real observed/feedback timestamps.

    Absolute HoD follows the source example. Only exactly zero sigma gets an
    explicit configured fallback; nonzero sample std is never floored/rounded.
    U=Gaussian product is still assumed, not established histogram membership.
    """
    pair = ImagePair(previous*255,current*255,parse_timestamp(previous_metadata['timestamp']),
        parse_timestamp(current_metadata['timestamp']),previous_metadata['image_id'],current_metadata['image_id'])
    amplitude = np.asarray(current,dtype=float)
    hod = np.abs(current-previous)
    fallback = []
    try:
        parameters = estimate_adaptive_gaussians(pair,hod_policy='absolute',
            estimation_policy='thesis_example_sample_std')
    except UnresolvedSpecificationError:
        if amplitude.size <= 1:
            raise ValueError('thesis integrated Gaussian estimation requires at least two pixels')
        sigmas = [float(amplitude.std(ddof=1)),float(hod.std(ddof=1))]
        for j,name in enumerate(('amplitude','HoD')):
            if sigmas[j] == 0:
                sigmas[j] = settings['sigma_floor']
                fallback.append(name)
        parameters = GaussianParameters(float(amplitude.mean()),sigmas[0],float(hod.mean()),sigmas[1],
            'ASSUMED explicit zero-sigma fallback; full thesis mean/std and sample-ddof inference',1)
        _count(counters,'zero_sigma_fallbacks',len(fallback))
    _count(counters,'paper_features.estimate_adaptive_gaussians')
    gi = gaussian(amplitude,parameters.m_i,parameters.sigma_i)
    gh = gaussian(hod,parameters.m_hod,parameters.sigma_hod)
    state = asdict(parameters)
    state.update(omega_gaussian=solution_space(gi,gh).tolist(),
        domain_coordinates='raw_absolute_hod,normalized_amplitude,height',
        zero_sigma_fallbacks=fallback,hod_policy='absolute',
        note='Gaussian Omega and raw-coordinate rule geometry remain distinct; U product is assumed')
    return amplitude,hod,np.maximum(gi*gh,settings['weight_floor']),state


def as_spatial_rule(rule):
    """Explicit [27] axes; does not establish Adaptive Gaussian-domain mapping."""
    return SpatialRule(*rule.parameters,rule.rule_id,rule.source_image,(),(),
        Evidence('conflicting','[27] AppendixB; full thesis p.92; A06 corrected planes; B03 mapping'))


def domain(rule):
    return reference27_domain(as_spatial_rule(rule))


def _variant_rule(parameters,next_id,source_image,coordinates):
    # Source initialization pp.90,97. Global beta remains a declared reduction.
    return VariantRule(f'v{next_id}',np.array(parameters),len(coordinates),source_image,
        coordinates,1.,np.array([1.,2.,1.]),np.array([1.,2.,1.]))


def initial_fcm_rules(amplitude,hod,source_image,config,next_id,rng,counters):
    """Run corrected per-image FCM/sample initializer, retaining source pixel indices.

    Seeded uniform centers within observed ranges and rejection of degenerate
    domains are explicit experimental initialization/edge policies (B08).
    No histogram replacement after this initial Co-Spatial stage.
    """
    settings = config['thesis_integration']
    points = np.stack([amplitude,hod],axis=-1)
    low,high = points.reshape(-1,2).min(axis=0),points.reshape(-1,2).max(axis=0)
    if np.any(high <= low):
        return [],next_id,dict(reason='constant FCM coordinate; source variance/degenerate rule unresolved')
    centers = rng.uniform(low,high,size=(1,settings['fcm_clusters'],2))
    result = initialize_reference27_sample(points[None],centers,fuzzifier=2.,
        fcm_iterations=settings['fcm_iterations'],fcm_tolerance=settings['fcm_tolerance'],
        hod_threshold_policy='separate_b_prime')
    _count(counters,'paper_inference.initialize_reference27_sample')
    cluster = result['clusterings'][0]
    labels = cluster['memberships'].argmax(axis=1).reshape(amplitude.shape)
    rules,skipped = [],0
    for j,bounds in enumerate(result['boundaries']):
        coordinates = np.argwhere(labels == j)
        if not len(coordinates):
            skipped += 1
            continue
        try:
            rule = _variant_rule(bounds,next_id,source_image,coordinates)
            domain(rule)
        except ValueError:
            skipped += 1
            continue
        rules.append(rule)
        next_id += 1
    _count(counters,'degenerate_fcm_rules_skipped',skipped)
    return rules,next_id,dict(initial_centers=centers.tolist(),iterations_run=cluster['iterations_run'],
        stopping=cluster['stopping'],last_membership_stage=cluster['membership_stage'],
        skipped_rules=skipped,labels=labels)


def histogram_rules(amplitude,hod,weights,source_image,config,next_id,counters):
    """Adaptive weighted boundaries via source API; automatic inputs explicitly assumed.

    Joint raw-coordinate fixed bins, product-Gaussian U and weighted observed
    median keys remain configured assumptions. Degenerate/zero-boundary groups
    are recorded and skipped; no min-width expansion changes the source means.
    """
    settings = config['rules']
    ni,nh = settings['amplitude_bins'],settings['hod_bins']
    labels = np.minimum((amplitude*ni).astype(int),ni-1)*nh+np.minimum((hod*nh).astype(int),nh-1)
    rules,skipped = [],0
    for label in np.unique(labels):
        indices = np.flatnonzero(labels.ravel() == label)
        if len(indices) < settings['min_pixels']:
            continue
        x,y,u = [v.ravel()[indices] for v in (amplitude,hod,weights)]
        keys = (weighted_median_key(x,u),weighted_median_key(y,u))
        try:
            source_rule = rules_from_explicit_regions(x[None],y[None],np.zeros((1,len(x)),dtype=int),
                u[None],{0:keys},source_image=source_image,
                coordinate_evidence='ASSUMED joint raw bins; source subset means; original row/col remapped explicitly',
                hod_threshold_policy='separate_b_prime')[0]
            _count(counters,'rule_generation.rules_from_explicit_regions')
            coords = np.column_stack(np.unravel_index(indices,amplitude.shape))
            rule = _variant_rule(source_rule.parameters,next_id,source_image,coords)
            domain(rule)
        except (ValueError,UnresolvedSpecificationError):
            skipped += 1
            continue
        rules.append(rule)
        next_id += 1
    _count(counters,'degenerate_histogram_groups_skipped',skipped)
    return rules,next_id,labels.astype(np.int32)


def ray_factors(rule,xy):
    """ASSUMED per-pixel feasible ray factors, not the faulty literal p.52 search.

    Intersect lambda*point with explicit base halfspaces. Source inner branch
    multiplies by delta; outer branch divides by delta, each delta in [1,255].
    Select interval midpoint, retaining a margin from faces. This selects
    factors independently per pixel, a declared extension of source shared delta.
    Zero/nonpositive or unreachable rays are returned invalid, never clipped.
    """
    shape = domain(rule)
    n = len(xy)
    lower,upper = np.zeros(n),np.full(n,np.inf)
    feasible = np.all(xy > 0,axis=1)
    base = shape.planes  # Every face evaluated at z=0 bounds the base polygon.
    for a,b,_,d in base:
        slope = a*xy[:,0]+b*xy[:,1]
        positive,negative = slope > 1e-14,slope < -1e-14
        bound = np.divide(-d,slope,out=np.zeros(n),where=positive|negative)
        upper[positive] = np.minimum(upper[positive],bound[positive])
        lower[negative] = np.maximum(lower[negative],bound[negative])
        feasible &= (positive|negative)|(d <= 1e-10)
    inside = contains(shape.planes,np.column_stack([xy,np.zeros(n)]))
    a,_,_,ap,_,_ = rule.parameters
    inner = ~inside & (xy[:,0]/ap+xy[:,1]/a < 1)
    low = np.maximum(lower,np.where(inner,1.,1/255))
    high = np.minimum(upper,np.where(inner,255.,1.))
    feasible &= inside | (high > low+1e-12)
    lam = (low+high)/2
    factors = np.ones(n)
    selected = feasible & ~inside
    factors[selected & inner] = lam[selected & inner]
    factors[selected & ~inner] = 1/lam[selected & ~inner]
    return factors,feasible,inside


def firing(rules,amplitude,hod,counters):
    """Use the actual thesis two-region kernel in training AND forecast."""
    xy = np.column_stack([np.asarray(hod).ravel(),np.asarray(amplitude).ravel()])
    result = np.zeros((len(xy),len(rules)))
    for j,rule in enumerate(rules):
        factors,valid,inside = ray_factors(rule,xy)
        # Axis-zero exterior policy is explicit zero firing, not fabricated pixels.
        valid &= np.all(xy > 0,axis=1)
        if valid.any():
            trace = thesis_region_coordinate_firing(as_spatial_rule(rule),xy[valid],
                factor=factors[valid],factor_policy='explicit_per_pixel_variant')
            result[valid,j] = trace['firing']
            _count(counters,'inference.firing.thesis_region_coordinate_firing')
        _count(counters,'exterior_point_rule_pairs',np.count_nonzero(~inside))
        _count(counters,'unreachable_or_zero_point_rule_pairs',np.count_nonzero(~valid))
    return result
