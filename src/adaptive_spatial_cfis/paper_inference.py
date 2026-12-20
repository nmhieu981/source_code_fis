"""Assembled [27] inference, with unresolved scientific inputs explicit.

Verified kernels are connected here, independently of the runnable variant.
This is NOT a full Adaptive model: no assumed exterior transform, automatic
kappa/FCM/histogram choices or replacement optimizer are inserted.
"""
import numpy as np
from .paper_parameters import Reference27Parameters
from .rule_generation import reference27_scaled_boundaries
from .types import SpatialRule, Evidence
from .geometry.rule_domain import reference27_domain
from .inference.firing import interior_vertical_firing, thesis_divided_coordinate_firing, thesis_region_coordinate_firing
from .inference.co_spatial_cfis import infer_from_firing
from .inference.neighborhood import representative_image, reconstruct_image, require_odd_reference_block
from .preprocessing import hod_signed, hod_absolute
from .validation import finite_array, same_shape


def clustered_boundaries(samples, memberships, centers, alpha, *, hod_threshold_policy):
    """[27] Eqs.(6)-(11), p.4529, including all SIX alpha coordinates.

    U,V must be supplied from an established initial-clustering result. No
    random center/cluster-count initialization. Alpha changes recompute subset
    thresholds as well as scale; no fixed-antecedent coefficient shortcut.
    """
    x,u,v,a = [finite_array(value,name,2) for value,name in
               ((samples,'cluster samples'),(memberships,'cluster U'),(centers,'cluster V'),(alpha,'alpha'))]
    if x.shape[1] != 2 or u.shape != (len(x),len(v)) or v.shape[1] != 2 or a.shape != (len(v),6):
        raise ValueError('expected samples[N,2], U[N,R], V[R,2], alpha[R,6]')
    if np.any((u < 0)|(u > 1)) or not np.allclose(u.sum(axis=1),1,rtol=0,atol=1e-12) or np.any(a <= 0):
        raise ValueError('normalized U and positive alpha required')
    if hod_threshold_policy not in ('literal_b','separate_b_prime'):
        raise ValueError('explicit HoD threshold policy required (B02)')
    result = []
    for j in range(len(v)):
        b,bp = a[j,1]*v[j,0],a[j,4]*v[j,1]
        result.append(reference27_scaled_boundaries(x[:,0],x[:,1],u[:,j],v[j],a[j],
            hod_threshold=b if hod_threshold_policy == 'literal_b' else bp))
    return np.array(result)


def initialize_reference27_rules(samples, initial_centers, pixels, *, gamma=.5,
                                 fuzzifier, fcm_iterations, hod_threshold_policy, fcm_tolerance=None):
    """Connect [27] initial FCM -> section5.3 parameters -> Eqs.(6)-(11).

    This constructs initial Co-Spatial rules from explicit samples/settings;
    it does not assert those rules have completed FWADAM+ training.
    """
    from .inference.clustering import fcm_from_explicit_centers
    clustering = fcm_from_explicit_centers(samples,initial_centers,fuzzifier=fuzzifier,
                                          iterations=fcm_iterations,tolerance=fcm_tolerance)
    parameters = Reference27Parameters.initialize(pixels,len(clustering['centers']),gamma=gamma)
    bounds = clustered_boundaries(samples,clustering['memberships'],clustering['centers'],parameters.alpha,
                                  hod_threshold_policy=hod_threshold_policy)
    return dict(parameters=parameters,boundaries=bounds,clustering=clustering,
                trained=False,paper_parity=False)


def infer_reference27(current, hod, boundaries, parameters, *, exterior_policy=None, exterior_divisors=None):
    """[27] Appendix B p.4544 domain/firing -> Eqs.(12)-(18) p.4530.

    Current/HoD use matching 2D representative images. Beta remains [N,R+1].
    Exterior points raise B04 by default. An explicitly selected
    thesis_chapter2_division policy requires one supplied divisor per rule;
    thesis_chapter2_regions additionally multiplies points in inner triangle OAA'.
    Full thesis p.77 explicitly inherits Spatial CFIS inference, while divisor
    selection remains unresolved. The chosen division policy is recorded.
    Domain uses declared n.x+d correction (A06); boundaries include alpha.
    """
    if not isinstance(parameters,Reference27Parameters):
        raise TypeError('Reference27Parameters required')
    x,h = finite_array(current,'current',2),finite_array(hod,'HoD',2)
    same_shape(x,h)
    bounds = finite_array(boundaries,'boundaries',2)
    if bounds.shape != parameters.alpha.shape or len(parameters.beta) != x.size:
        raise ValueError('rule count and pixel-specific beta must match inference inputs')
    if exterior_policy is None:
        if exterior_divisors is not None:
            raise ValueError('exterior divisors require an explicit named policy')
    elif exterior_policy in ('thesis_chapter2_division','thesis_chapter2_regions'):
        divisors = finite_array(exterior_divisors,'exterior divisors',1)
        if divisors.shape != (len(bounds),) or np.any(divisors <= 0):
            raise ValueError('one positive exterior divisor per rule required')
    else:
        raise ValueError('unknown exterior policy')
    xy = np.column_stack([h.ravel(),x.ravel()])
    firing = np.empty((x.size,len(bounds)))
    exterior_trace = []
    for j,p in enumerate(bounds):
        rule = SpatialRule(*p,f'cluster:{j}','explicit_cluster',(),(),
            Evidence('conflicting','[27] Appendix B p.4544; A06/B02/B03'))
        domain = reference27_domain(rule)
        if exterior_policy is None:
            firing[:,j] = interior_vertical_firing(domain,xy)
        else:
            trace = (thesis_divided_coordinate_firing(domain,xy,divisor=divisors[j])
                     if exterior_policy == 'thesis_chapter2_division'
                     else thesis_region_coordinate_firing(rule,xy,factor=divisors[j]))
            firing[:,j] = trace['firing']
            exterior_trace.append(trace)
    result = infer_from_firing(x.ravel(),firing,parameters.beta,bounds[:,:3],bounds[:,3:],
                              parameters.h,parameters.h_prime,parameters.gamma)
    result.update(combined=result['combined'].reshape(x.shape),firing=firing,boundaries=bounds.copy(),
                  paper_parity=False,scope='reference27 inference with explicit scientific inputs',
                  exterior_policy=exterior_policy,exterior_trace=exterior_trace)
    return result


def infer_clustered_reference27(current, hod, samples, memberships, centers, parameters, *,
                               hod_threshold_policy, exterior_policy=None, exterior_divisors=None):
    """Recompute alpha-dependent rules before every reference forward pass."""
    bounds = clustered_boundaries(samples,memberships,centers,parameters.alpha,
                                  hod_threshold_policy=hod_threshold_policy)
    return infer_reference27(current,hod,bounds,parameters,exterior_policy=exterior_policy,
                             exterior_divisors=exterior_divisors)


def spatial_reference27_from_pair(pair, previous_kappa, current_kappa, distances,
                                 boundaries, parameters, *, block_width, hod_policy,
                                 exterior_policy=None, exterior_divisors=None):
    """[27] Eqs.(2),(4),(12)-(19) and example p.4546 original-scale reconstruction.

    Causal ImagePair supplies observed previous/current, never target. Kappa,
    distances, scale, HoD choice and learned boundaries are explicit. Return
    raw reconstructed image without clipping; B01/B04 remain unresolved for
    automatic processing. Boundary learning is a separate staged operation.
    """
    require_odd_reference_block(block_width)
    previous = representative_image(pair.previous_gray,previous_kappa,block_width=block_width)/pair.scale
    current = representative_image(pair.current_gray,current_kappa,block_width=block_width)/pair.scale
    policies = {'signed':hod_signed,'absolute':hod_absolute}
    if hod_policy not in policies:
        raise ValueError('explicit signed/absolute HoD policy required (A01)')
    result = infer_reference27(current,policies[hod_policy](previous,current),boundaries,parameters,
                              exterior_policy=exterior_policy,exterior_divisors=exterior_divisors)
    result.update(image=reconstruct_image(result['combined']*pair.scale,current_kappa,distances),
                  scale=pair.scale,previous_representatives=previous,current_representatives=current,
                  cutoff=pair.current_timestamp,hod_policy=hod_policy)
    return result


def initialize_reference27_sample(feature_images, initial_centers, *, fuzzifier,
                                   fcm_iterations, hod_threshold_policy,
                                   fcm_tolerance=None, previous_parameters=None,
                                   rule_parent_indices=None, gamma=.5):
    """Full thesis pp.75,92/PDF89,106: cluster each image, collect sample rules.

    Inputs are observed features [F,H,W,2], explicit centers [F,C,2], with
    stable pixel coordinates. For subsequent samples inherit ALL parameter
    groups; caller must supply the bijection from new to previous rule slots.
    Source does not define this bijection or changing-rule-count migration
    (B10), so neither is guessed. This is initialization, not FWADAM+ training.
    """
    from .inference.clustering import fcm_from_explicit_centers
    from .exceptions import UnresolvedSpecificationError
    images = finite_array(feature_images,'feature images',4)
    centers = finite_array(initial_centers,'initial centers',3)
    frames,height,width,channels = images.shape
    if channels != 2 or centers.shape[0] != frames or centers.shape[2] != 2:
        raise ValueError('expected images[F,H,W,2] and centers[F,C,2]')
    count = frames*centers.shape[1]
    if previous_parameters is None:
        if rule_parent_indices is not None:
            raise ValueError('parent indices require previous parameters')
        parameters = Reference27Parameters.initialize(height*width,count,gamma=gamma)
        parent = None
    else:
        if not isinstance(previous_parameters,Reference27Parameters):
            raise TypeError('previous_parameters must be Reference27Parameters')
        if len(previous_parameters.beta) != height*width:
            raise ValueError('pixel grid must retain the previous parameter indexing')
        if len(previous_parameters.alpha) != count or rule_parent_indices is None:
            raise UnresolvedSpecificationError('explicit equal-count rule inheritance mapping required',['B10'])
        parent = np.asarray(rule_parent_indices)
        if parent.shape != (count,) or parent.dtype.kind not in 'iu' or not np.array_equal(np.sort(parent),np.arange(count)):
            raise ValueError('rule_parent_indices must be a permutation of previous rule indices')
        old = previous_parameters
        # [27] Eq.(12): the last beta column is the pixel-specific bias.
        parameters = Reference27Parameters(old.alpha[parent],
            np.column_stack([old.beta[:,parent],old.beta[:,-1]]),
            old.h[parent],old.h_prime[parent],old.gamma)
    clusterings,boundaries,lineage = [],[],[]
    for frame in range(frames):
        points = images[frame].reshape(-1,2)
        cluster = fcm_from_explicit_centers(points,centers[frame],fuzzifier=fuzzifier,
            iterations=fcm_iterations,tolerance=fcm_tolerance)
        offset = frame*len(centers[frame])
        bounds = clustered_boundaries(points,cluster['memberships'],cluster['centers'],
            parameters.alpha[offset:offset+len(centers[frame])],hod_threshold_policy=hod_threshold_policy)
        clusterings.append(cluster)
        boundaries.extend(bounds)
        lineage.extend(dict(frame_index=frame,cluster_index=j,rule_index=offset+j,
            parent_rule_index=None if parent is None else int(parent[offset+j])) for j in range(len(bounds)))
    return dict(parameters=parameters,boundaries=np.asarray(boundaries),clusterings=clusterings,
        rule_lineage=lineage,image_shape=(height,width),
        parameter_origin='source_initialization' if parent is None else 'explicit_parent_mapping',
        source='Full thesis pp.75,92/PDF89,106',status='verified',automatic_mapping_status='missing',
        trained=False,paper_parity=False)
