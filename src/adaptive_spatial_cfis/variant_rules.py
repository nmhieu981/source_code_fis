"""ASSUMED histogram/pyramid/review policies for the documented variant.

Reuse Adaptive Eqs.(2),(4)-(7),(11),(18)-(20) numerical kernels; choices that
resolve A01-A12/B02-B04/B10 are experimental and listed in variant_config.
"""
from dataclasses import dataclass
import numpy as np
from .membership import gaussian
from .rule_generation import ternary_search, explicit_boundaries
from .geometry.rule_domain import convex_polyhedron
from .geometry.voxel import VoxelGrid
from .geometry.overlap import voxel_overlap
from .geometry.solution_space import solution_space


@dataclass
class VariantRule:
    rule_id: str
    parameters: np.ndarray  # paired triangles (6) or explicit ABCD variant (8)
    support: int
    source_image: str
    coordinates: np.ndarray  # [N,2] row,column in source_image
    beta: float = 0.02
    h: np.ndarray | None = None
    h_prime: np.ndarray | None = None

    def __post_init__(self):
        self.parameters = np.asarray(self.parameters, dtype=np.float64).copy()
        self.coordinates = np.asarray(self.coordinates, dtype=np.int32).copy()
        width = len(self.parameters)//2 if self.parameters.ndim == 1 else 0
        self.h = np.full(width, 0.5) if self.h is None else np.asarray(self.h, dtype=np.float64).copy()
        self.h_prime = np.full(width, 0.5) if self.h_prime is None else np.asarray(self.h_prime, dtype=np.float64).copy()
        p = self.parameters
        valid = p.shape == (6,) and p[0] < p[1] < p[2] and p[3] < p[4] < p[5]
        valid = valid or (p.shape == (8,) and p[0] <= p[1] <= p[2] <= p[3] and p[4] <= p[5] <= p[6] <= p[7])
        if not np.isfinite(p).all() or not valid:
            raise ValueError("variant boundaries must be finite and strictly ordered")
        if type(self.support) is not int or self.support < 1 or not self.rule_id or not self.source_image:
            raise ValueError("rule ID, source and positive support required")
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2 or np.any(self.coordinates < 0):
            raise ValueError("coordinates must be [N,2] nonnegative integers")
        if self.h.shape != (width,) or self.h_prime.shape != (width,) or not np.isfinite(np.r_[self.beta,self.h,self.h_prime]).all() or not 0 < self.beta <= 1 or np.any((np.r_[self.h,self.h_prime] <= 0) | (np.r_[self.h,self.h_prime] > 2)):
            raise ValueError('beta must be in (0,1]; h/h_prime in (0,2]')


def pair_features(previous, current, settings):
    """Signed normalized difference; ddof=0 and sigma floor are ASSUMED."""
    amplitude = np.asarray(current, dtype=np.float64)
    hod = amplitude - np.asarray(previous, dtype=np.float64)
    sigma_i = max(float(amplitude.std(ddof=0)), settings['sigma_floor'])
    sigma_h = max(float(hod.std(ddof=0)), settings['sigma_floor'])
    gi = gaussian(amplitude, float(amplitude.mean()), sigma_i)
    gh = gaussian(hod, float(hod.mean()), sigma_h)
    weights = np.maximum(gi*gh, settings['weight_floor'])
    return amplitude, hod, weights, {
        'm_i': float(amplitude.mean()), 'sigma_i': sigma_i,
        'm_hod': float(hod.mean()), 'sigma_hod': sigma_h, 'ddof': 0,
        'omega_gaussian': solution_space(gi, gh).tolist(),
        'domain_coordinates': 'raw_signed_hod,normalized_amplitude,height',
        'note': 'Gaussian Omega is not the raw-coordinate rule domain',
    }


def weighted_median_key(values, weights):
    order = np.argsort(values, kind='stable')
    sorted_values, sorted_weights = values[order], weights[order]
    i = min(int(np.searchsorted(np.cumsum(sorted_weights), sorted_weights.sum()/2)), len(values)-1)
    key = float(sorted_values[i])
    assert ternary_search(sorted_values, key) >= 0
    return key


def histogram_rules(previous, current, source_image, settings, next_id):
    amplitude, hod, weights, gaussian_state = pair_features(previous, current, settings)
    ni, nh = settings['amplitude_bins'], settings['hod_bins']
    labels = np.minimum((amplitude*ni).astype(int), ni-1)*nh + np.minimum(((hod+1)/2*nh).astype(int), nh-1)
    flat_i, flat_h, flat_w = amplitude.ravel(), hod.ravel(), weights.ravel()
    result = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels.ravel() == label)
        if len(indices) < settings['min_pixels']:
            continue
        b = weighted_median_key(flat_i[indices], flat_w[indices])
        bp = weighted_median_key(flat_h[indices], flat_w[indices])
        a, c, ap, cp = explicit_boundaries(flat_i[indices], flat_h[indices], flat_w[indices],
                                         amplitude_threshold=b, hod_threshold=bp)
        width = settings['min_half_width']
        # Explicit expansion, not sorting/clipping mislabeled paper parameters.
        params = [min(a,b-width), b, max(c,b+width), min(ap,bp-width), bp, max(cp,bp+width)]
        coordinates = np.column_stack(np.unravel_index(indices, amplitude.shape)).astype(np.int32)
        result.append(VariantRule(f'v{next_id}', np.array(params), len(indices), source_image, coordinates))
        next_id += 1
    if not result:
        raise ValueError('histogram contains no group with min_pixels; decrease rules.min_pixels')
    return result, next_id, gaussian_state, labels.astype(np.int32)


def pyramid_domain(rule):
    """Experimental rectangular pyramid; NOT the reference27 pentagonal domain."""
    a,b,c,ap,bp,cp = rule.parameters
    vertices = np.array([[ap,a,0],[cp,a,0],[cp,c,0],[ap,c,0],[bp,b,1.]])
    return convex_polyhedron(vertices, [(0,1,2,3),(0,1,4),(1,2,4),(2,3,4),(3,0,4)],
        interior=vertices.mean(axis=0), evidence='ASSUMED documented_variant rectangular-base pyramid; corrected n.x+d halfspaces')


def variant_firing(rules, amplitude, hod):
    """Vertical height in pyramid, zero outside; explicit experimental B04 policy."""
    xy = np.column_stack([np.asarray(hod).ravel(), np.asarray(amplitude).ravel()])
    firing = np.zeros((len(xy), len(rules)), dtype=np.float64)
    for j, rule in enumerate(rules):
        upper = np.ones(len(xy))
        inside = np.ones(len(xy), dtype=bool)
        for a,b,c,d in pyramid_domain(rule).planes:
            rhs = -(xy[:,0]*a + xy[:,1]*b + d)
            if abs(c) < 1e-14:
                inside &= rhs >= -1e-10
            elif c > 0:
                upper = np.minimum(upper, rhs/c)
        firing[:,j] = np.where(inside & (upper >= 0), np.minimum(upper, 1), 0)
    return firing


def _merge(old, new, rule_id, *, arithmetic=False):
    total = old.support + new.support
    w = old.support/total
    from .rule_review import arithmetic_boundary_merge
    boundaries = arithmetic_boundary_merge(old.parameters,new.parameters) if arithmetic else w*old.parameters+(1-w)*new.parameters
    return VariantRule(rule_id, boundaries, total,
        new.source_image, new.coordinates, w*old.beta+(1-w)*new.beta,
        w*old.h+(1-w)*new.h, w*old.h_prime+(1-w)*new.h_prime)


def review_rules(old_rules, candidates, config, next_id, *, domain_builder=None, certification=None, arithmetic=False):
    """Deterministic first-match updates; common voxel grid is rebuilt after merge.

    A normalized L1 parameter distance replaces the contradictory printed
    self-ratios only in this variant. Low distance is required for all merge/drop
    branches. Support cap eviction and zero-volume keep are explicit policies.
    """
    rules, events = list(old_rules), []
    domain_builder = pyramid_domain if domain_builder is None else domain_builder
    threshold = config['review']['parameter_distance_threshold']
    for candidate in candidates:
        consumed = False
        for j, old in enumerate(rules):
            if old.parameters.shape != candidate.parameters.shape:
                raise ValueError('cannot review mixed triangle/ABCD rule layouts')
            scales = [1,1,1,2,2,2] if len(old.parameters) == 6 else np.ones(8)
            distance = float(np.mean(np.abs(old.parameters-candidate.parameters)/scales))
            if distance > threshold:
                continue  # All variant merge/drop branches require low distance.
            p, q = domain_builder(old), domain_builder(candidate)
            if np.any(np.minimum(p.bounds[:,1],q.bounds[:,1]) <= np.maximum(p.bounds[:,0],q.bounds[:,0])):
                continue
            bounds = np.column_stack([np.minimum(p.bounds[:,0],q.bounds[:,0]), np.maximum(p.bounds[:,1],q.bounds[:,1])])
            grid = VoxelGrid.from_bounds(bounds, config['geometry']['theta'])
            if grid.size > config['geometry']['max_voxels']:
                raise ValueError('review voxel budget exceeded; increase geometry.theta or max_voxels explicitly')
            if certification is None:
                overlap = voxel_overlap(p,q,grid,max_voxels_per_chunk=config['geometry']['chunk_size'])
            else:
                from .geometry.accuracy import certified_overlap,polyhedron_volume,VolumeAccuracyError
                try:
                    certified = certified_overlap(p,q,bounds,
                        reference_volumes=[polyhedron_volume(p),polyhedron_volume(q)],
                        reference_volume_evidence='explicit [27] pentagonal pyramid S*h/3; A11 conflicting',
                        initial_theta=config['geometry']['theta'],epsilon=certification['volume_epsilon'],
                        max_refinements=certification['volume_max_refinements'],
                        max_voxels=certification['volume_max_voxels'],chunk_size=config['geometry']['chunk_size'])
                    overlap = certified.overlap
                except VolumeAccuracyError as error:
                    events.append(dict(action='keep_both_uncertified',old=old.rule_id,new=candidate.rule_id,
                        reason=str(error),status='conflicting'))
                    continue
            if overlap.degenerate:
                events.append(dict(action='keep_both_zero_voxel_volume', old=old.rule_id, new=candidate.rule_id))
                continue
            high_old = overlap.r_p >= config['review']['overlap_threshold']
            high_new = overlap.r_q >= config['review']['overlap_threshold']
            event = dict(old=old.rule_id, new=candidate.rule_id, source_image=candidate.source_image,
                         distance=distance, r_old=overlap.r_p, r_new=overlap.r_q,
                         volume_old=overlap.volume_p, volume_new=overlap.volume_q,
                         intersection=overlap.intersection, grid_signature=overlap.grid_signature,
                         volume_certified=certification is not None)
            if high_old and high_new:
                merged = _merge(old,candidate,f'v{next_id}',arithmetic=arithmetic)
                next_id += 1
                rules[j] = merged
                events.append(dict(event, action='merge', result=merged.rule_id, coefficients='support_weighted'))
                consumed = True
            elif high_new:
                # Preserve domain but account for support and coefficient provenance.
                rules[j] = VariantRule(old.rule_id,old.parameters,old.support+candidate.support,
                    old.source_image,old.coordinates,old.beta,old.h,old.h_prime)
                events.append(dict(event, action='drop_new'))
                consumed = True
            elif high_old:
                replacement = _merge(old,candidate,candidate.rule_id,arithmetic=arithmetic)
                replacement.parameters = candidate.parameters.copy()
                rules[j] = replacement
                events.append(dict(event, action='drop_old', coefficients='support_weighted'))
                consumed = True
            if consumed:
                break
        if not consumed:
            rules.append(candidate)
            events.append(dict(action='add', result=candidate.rule_id, source_image=candidate.source_image))
    cap = config['rules']['max_rules']
    if len(rules) > cap:
        ranked = sorted(rules, key=lambda r: (-r.support, -int(r.rule_id[1:])))
        kept = {r.rule_id for r in ranked[:cap]}
        events.extend(dict(action='evict_support_cap', old=r.rule_id) for r in rules if r.rule_id not in kept)
        rules = [r for r in rules if r.rule_id in kept]
    return rules, next_id, events
