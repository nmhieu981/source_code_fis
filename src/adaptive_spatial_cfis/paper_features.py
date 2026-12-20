"""Adaptive Gaussian estimation supported by the full thesis pp.110,120-121.

The mean/std instruction is explicit. ddof=1 is inferred from BOTH printed
standard deviations, not an explicit universal convention in the source.
"""
import numpy as np
from .types import GaussianParameters
from .preprocessing import make_features, normalize_amplitude, hod_absolute, hod_signed
from .exceptions import UnresolvedSpecificationError


def estimate_adaptive_gaussians(pair, *, hod_policy, estimation_policy):
    """Estimate only from observed current image and current-minus-previous.

    Named thesis_example_sample_std uses ddof=1, consistent with p.120-121
    sigma=(.291,.232); explicit_population_std supplies the competing ddof=0
    interpretation for audits. No rounding/clipping or invented sigma floor.
    """
    if pair.scale != 255:
        raise ValueError('source example uses scale=255')
    policies = {'signed':hod_signed,'absolute':hod_absolute}
    ddofs = {'thesis_example_sample_std':1,'explicit_population_std':0}
    if hod_policy not in policies or estimation_policy not in ddofs:
        raise ValueError('explicit HoD and Gaussian estimation policies required')
    ddof = ddofs[estimation_policy]
    amplitude = normalize_amplitude(pair.current_gray)
    hod = policies[hod_policy](pair.previous_gray,pair.current_gray)/255
    if amplitude.size <= ddof:
        raise UnresolvedSpecificationError('insufficient samples for Gaussian variance',['A02'])
    sigma_i,sigma_hod = float(np.std(amplitude,ddof=ddof)),float(np.std(hod,ddof=ddof))
    if sigma_i <= 0 or sigma_hod <= 0:
        raise UnresolvedSpecificationError('zero Gaussian sigma; no source floor specified',['A02'])
    return GaussianParameters(float(amplitude.mean()),sigma_i,float(hod.mean()),sigma_hod,
        f'Full thesis p.110: mean/std; pp.120-121: rounded example; policy={estimation_policy}; '
        'ddof is explicit numerical policy, sample ddof inferred from example',ddof)


def prepare_adaptive_features(pair, *, hod_policy, estimation_policy):
    """Connect observed-pair estimation to Adaptive Eq.(4.2) Gaussian channels.

    Does not infer complex phase, histogram labels, U, center keys, or V.
    Pixel coordinates and observation cutoff are retained by ImageFeatures.
    """
    parameters = estimate_adaptive_gaussians(pair,hod_policy=hod_policy,
        estimation_policy=estimation_policy)
    features = make_features(pair,parameters,hod_policy=hod_policy,hod_scale_policy='divide_255')
    return dict(parameters=parameters,features=features,estimation_policy=estimation_policy,
        status='assumed',estimation_status=dict(mean_std='verified',ddof_generalization='assumed',sigma_zero='missing'),
        paper_parity=False)
