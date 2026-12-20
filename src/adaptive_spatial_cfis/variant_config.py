"""Explicit, user-authorized experimental policies; never certify paper parity."""
from copy import deepcopy
import math

POLICIES = {
    "hod": "signed_divide_255",
    "gaussian": "per_observed_pair_ddof0_sigma_floor",
    "complex_channels": "paired_real_hod_no_exponential_phase",
    "histogram": "joint_amplitude_signed_hod_fixed_bins",
    "center": "gaussian_weighted_observed_median_key",
    "weights": "product_of_two_gaussians_with_floor",
    "hod_threshold": "separate_b_prime",
    "domain": "rectangular_base_pyramid_raw_hod_amplitude",
    "exterior": "zero_firing_outside_domain",
    "review": "overlap_then_normalized_l1_weighted_merge",
    "schedule": "sequential_observed_pairs_support_cap",
    "inference": "reference27_equations_12_to_18_global_coefficients",
    "neighborhood": "full_resolution_no_block_reconstruction",
    "optimizer": "bounded_moment_surrogate_backtracking_variant",
    "antecedent_learning": "histogram_structure_not_gradient_alpha",
    "loss": "standard_rmse",
    "feedback": "clip_predictions_0_1_only_for_recursive_input",
    "split": "chronological_no_target_in_features",
}

THESIS_VARIANT_NAME = 'thesis_integrated_v2'
THESIS_POLICIES = dict(POLICIES, **{
    'hod':'absolute_divide_255_example_policy',
    'gaussian':'thesis_example_sample_std_with_explicit_zero_sigma_fallback',
    'histogram':'joint_raw_amplitude_absolute_hod_fixed_bins',
    'domain':'reference27_pentagonal_raw_hod_amplitude',
    'exterior':'thesis_regions_explicit_per_pixel_ray_factor_zero_if_unreachable',
    'review':'certified_shared_grid_arithmetic_boundaries_support_weighted_coefficients',
    'schedule':'initial_per_image_fcm_then_observed_histogram_support_cap',
    'antecedent_learning':'source_fcm_initial_alpha_one_then_histogram_fixed_alpha',
})
THESIS_DEFAULTS = {
    'initial_fcm_pairs':2,'fcm_clusters':5,'fcm_iterations':30,'fcm_tolerance':1e-4,
    'sample_window_size':4,'sample_overlap_ratio':.5,
    'sample_tail_policy':'drop_incomplete_with_audit',
    'volume_epsilon':.04,'volume_max_refinements':3,'volume_max_voxels':50000,
    'degenerate_rules':'skip_without_boundary_expansion',
}


FWADAM_VARIANT_NAME = 'thesis_fwadam_plus_explicit_v3'
FWADAM_POLICIES = dict(THESIS_POLICIES, optimizer='fwadam_plus_explicit_policy_v1',
                      loss='reference27_sqrt_sse_training_standard_rmse_reporting')

FOUR_POINT_VARIANT_NAME = 'user_abcd_fwadam_v4'
FOUR_POINT_POLICIES = dict(FWADAM_POLICIES, **{
    'center':'weighted_inverse_cdf_median_and_quartiles',
    'domain':'min_of_two_trapezoids_exact_polyhedron',
    'exterior':'zero_firing_outside_trapezoid_support',
    'review':'shared_voxel_grid_normalized_l1_support_weighted_eight_boundary_merge',
    'schedule':'sequential_observed_histogram_pairs_support_cap',
    'inference':'four_boundary_weighted_defuzzification_reference27_channel_combination',
    'antecedent_learning':'user_quantile_abcd_formula_fixed_rho_k_no_alpha_gradient',
})
FOUR_POINT_DEFAULTS = dict(rho=.5,k=2.,boundary_tolerance=1e-12,tail_policy='left_le_b_right_ge_c_subset_normalized',
                          degeneracy_policy='collapse_core_and_expand_ramps_within_boundary_tolerance')

FCM_ABCD_VARIANT_NAME = 'user_abcd_joint_fcm_v5'
FCM_ABCD_POLICIES = dict(FOUR_POINT_POLICIES, histogram='joint_fcm_no_histogram',
    weights='joint_fcm_membership_no_gaussian_product',
    schedule='joint_fcm_each_observed_or_feedback_pair_support_cap')
FCM_SIGNED_VARIANT_NAME = 'user_abcd_joint_fcm_signed_v6'
FCM_SIGNED_POLICIES = dict(FCM_ABCD_POLICIES, hod='signed_raw255_fcm_divide255_inference', gaussian='not_used_joint_fcm')
FCM_ABCD_DEFAULTS = dict(clusters=5, fuzzifier=2., iterations=30, tolerance=1e-4)
CHAPTER2_VARIANT_NAME = 'user_abcd_thesis_chapter2_v9'
CHAPTER2_HOD_POLICIES = (
    'signed_eq2_2_divide_255_before_fcm',
    'absolute_difference_divide_255_before_fcm',
)
CHAPTER2_POLICIES = dict(FCM_SIGNED_POLICIES,
    hod='signed_eq2_2_divide_255_before_fcm',
    center='fcm_center_v_user_confirmed_with_weighted_quartiles',
    domain='abcd_intersection_of_two_prisms_min_membership',
    exterior='thesis_abs_then_two_region_per_pixel_delta_zero_if_unreachable',
    review='no_review_accumulate_fifo_resource_cap',
    schedule='joint_fcm_each_training_pair_rules_frozen_after_training',
    inference='thesis_eq2_13_to_2_19_rulewise_defuzzification_no_beta',
    optimizer='thesis_algorithm_2_1_adam_explicit_box',
    antecedent_learning='user_abcd_formula_fixed_rho_k',
    loss='thesis_eq2_17_sqrt_sse_h_then_alpha_standard_rmse_reporting')
PFS_VARIANT_NAME = 'user_abcd_picture_fuzzy_v10'
PFS_POLICIES = dict(CHAPTER2_POLICIES,
    exterior='original_point_nearest_base_exponential',
    inference='picture_fuzzy_no_bias_shared_def',
    optimizer='picture_projected_adam',
    loss='combined_image_rmse')
PFS_DEFAULTS = dict(mode='A', beta_scope='pixel', neutral_share=.5, alpha=.5,
                    learn_alpha=False, beta_initial=[1., .5, .2, .3],
                    h_initial=[1., 2., 2., 1.], h_prime_initial=[1.]*4)
CHAPTER2_DEGENERACY_POLICY = 'keep_line_triangle_trapezoid_collapse_within_tolerance'
# Algorithm 2.1 p.43 printed values.
CHAPTER2_TRAINING_DEFAULTS = dict(adam_alpha=1e-4,adam_beta1=.1,adam_beta2=.9,adam_epsilon=1e-8,alpha_epochs=100)


DEFAULT_CONFIG = {
    "project": {"fidelity_mode": "documented_variant", "seed": 42,
                "variant_name": "histogram_pyramid_box_moment_v1"},
    "variant": {"policies": dict(POLICIES)},
    "data": {"interval_seconds": 1800, "color_policy": "rgb_or_gray", "manifest": None},
    "rules": {"amplitude_bins": 4, "hod_bins": 4, "min_pixels": 1,
              "max_rules": 24, "sigma_floor": 0.02, "weight_floor": 1e-6,
              "min_half_width": 0.04, "adapt_every": 1},
    "geometry": {"theta": 0.04, "max_voxels": 500000, "chunk_size": 50000},
    "review": {"overlap_threshold": 0.8, "parameter_distance_threshold": 0.08},
    "training": {"epochs": 15, "max_pixels_per_pair": 4096, "train_ratio": 0.7,
                 "rho1": 0.9, "rho2": 0.99, "decay": 0.99,
                 "eta": 0.1, "surrogate_l2": 0.1, "moment_floor": 1e-6,
                 "step_scale": 0.1, "line_search_steps": 16,
                 "patience": 5, "min_improvement": 1e-7},
    "forecast": {"horizon": 5, "adapt_recursive": True, "chunk_pixels": 32768},
}


def validate_variant_config(config):
    """Require named scientific policies; fill only documented technical defaults."""
    if config.get("project", {}).get("fidelity_mode") != "documented_variant":
        raise ValueError("experimental model requires fidelity_mode=documented_variant")
    picture = config['project'].get('variant_name') == PFS_VARIANT_NAME
    chapter2 = picture or config['project'].get('variant_name') == CHAPTER2_VARIANT_NAME
    signed_fcm = config['project'].get('variant_name') == FCM_SIGNED_VARIANT_NAME
    joint_fcm = picture or config['project'].get('variant_name') in (FCM_ABCD_VARIANT_NAME,FCM_SIGNED_VARIANT_NAME,CHAPTER2_VARIANT_NAME)
    four_point = picture or config['project'].get('variant_name') in (FOUR_POINT_VARIANT_NAME,FCM_ABCD_VARIANT_NAME,FCM_SIGNED_VARIANT_NAME,CHAPTER2_VARIANT_NAME)
    fwadam = config['project'].get('variant_name') in (FWADAM_VARIANT_NAME,FOUR_POINT_VARIANT_NAME,FCM_ABCD_VARIANT_NAME,FCM_SIGNED_VARIANT_NAME)
    upgraded = config['project'].get('variant_name') in (THESIS_VARIANT_NAME,FWADAM_VARIANT_NAME)
    expected_policies = PFS_POLICIES if picture else CHAPTER2_POLICIES if chapter2 else FCM_SIGNED_POLICIES if signed_fcm else FCM_ABCD_POLICIES if joint_fcm else FOUR_POINT_POLICIES if four_point else FWADAM_POLICIES if fwadam else THESIS_POLICIES if upgraded else POLICIES
    if chapter2:
        hod_policy = config.get('variant',{}).get('policies',{}).get('hod')
        if hod_policy not in CHAPTER2_HOD_POLICIES:
            raise ValueError(f'Chapter 2 hod policy must be one of {CHAPTER2_HOD_POLICIES}')
        expected_policies = dict(expected_policies, hod=hod_policy)
    if config.get('variant',{}).get('policies') != expected_policies:
        raise ValueError('variant.policies must explicitly match the named variant')
    if not upgraded and not four_point and config['project'].get('variant_name') != 'histogram_pyramid_box_moment_v1':
        raise ValueError('unknown variant_name')
    result = deepcopy(DEFAULT_CONFIG)
    if upgraded:
        result['project']['variant_name'] = THESIS_VARIANT_NAME
        result['variant']['policies'] = deepcopy(THESIS_POLICIES)
        result['thesis_integration'] = deepcopy(THESIS_DEFAULTS)
        result['training']['defuzzifier_upper'] = 2.
    if fwadam:
        from .optimization.fwadam_runtime import DEFAULTS
        result['project']['variant_name'] = FWADAM_VARIANT_NAME
        result['variant']['policies'] = deepcopy(FWADAM_POLICIES)
        result['fwadam'] = deepcopy(DEFAULTS)
        for key in ('surrogate_l2','moment_floor','step_scale','line_search_steps'):
            result['training'].pop(key)
    if four_point:
        result['project']['variant_name'] = FOUR_POINT_VARIANT_NAME
        result['variant']['policies'] = deepcopy(FOUR_POINT_POLICIES)
        result['four_point'] = deepcopy(FOUR_POINT_DEFAULTS)
        result['training']['defuzzifier_upper'] = 2.
    if joint_fcm:
        result['project']['variant_name'] = FCM_ABCD_VARIANT_NAME
        result['variant']['policies'] = deepcopy(FCM_ABCD_POLICIES)
        result['fcm'] = deepcopy(FCM_ABCD_DEFAULTS)
    if signed_fcm:
        result['project']['variant_name'] = FCM_SIGNED_VARIANT_NAME
        result['variant']['policies'] = deepcopy(FCM_SIGNED_POLICIES)
    if chapter2:
        result['project']['variant_name'] = CHAPTER2_VARIANT_NAME
        result['variant']['policies'] = deepcopy(expected_policies)
        result['training'].update(CHAPTER2_TRAINING_DEFAULTS)
        result['four_point']['degeneracy_policy'] = CHAPTER2_DEGENERACY_POLICY
    if picture:
        result['project']['variant_name'] = PFS_VARIANT_NAME
        result['picture'] = deepcopy(PFS_DEFAULTS)
    for section, values in config.items():
        if section not in result or not isinstance(values, dict):
            raise ValueError(f"unknown/non-mapping variant section: {section}")
        unknown = set(values) - set(result[section])
        if unknown:
            raise ValueError(f"unknown {section} keys: {sorted(unknown)}")
        result[section].update(deepcopy(values))
    if joint_fcm:
        f = result['fcm']
        for key in ('clusters','iterations'):
            if type(f[key]) is not int or f[key] < 1:
                raise ValueError(f'fcm.{key} must be a positive integer')
        for key in ('fuzzifier','tolerance'):
            if isinstance(f[key],bool) or not isinstance(f[key],(int,float)) or not math.isfinite(f[key]):
                raise ValueError(f'fcm.{key} must be finite numeric')
        if f['fuzzifier'] <= 1 or f['tolerance'] < 0:
            raise ValueError('FCM requires fuzzifier>1 and tolerance>=0')
    integers = [("project", "seed", 0), ("data", "interval_seconds", 1),
        ("rules", "amplitude_bins", 1), ("rules", "hod_bins", 1),
        ("rules", "min_pixels", 1), ("rules", "max_rules", 1), ("rules", "adapt_every", 1),
        ("geometry", "max_voxels", 1), ("geometry", "chunk_size", 1),
        ("training", "epochs", 1), ("training", "max_pixels_per_pair", 1),
        ("training", "line_search_steps", 1), ("training", "patience", 1),
        ("forecast", "horizon", 1), ("forecast", "chunk_pixels", 1)]
    for section, key, minimum in integers:
        if key not in result[section]:
            continue
        value = result[section][key]
        if type(value) is not int or value < minimum:
            raise ValueError(f"{section}.{key} must be an integer >= {minimum}")
    for section, key in [("rules", "sigma_floor"), ("rules", "weight_floor"),
        ("rules", "min_half_width"), ("geometry", "theta"), ("training", "eta"),
        ("training", "surrogate_l2"), ("training", "moment_floor"), ("training", "step_scale")]:
        if key not in result[section]:
            continue
        value = result[section][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{section}.{key} must be finite and positive")
    for section, key in [("training", "train_ratio"), ("training", "rho1"),
                         ("training", "rho2"), ("training", "decay")]:
        value = result[section][key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
            raise ValueError(f"{section}.{key} must be in (0,1)")
    for key in ("overlap_threshold", "parameter_distance_threshold"):
        if not 0 <= result["review"][key] <= 1:
            raise ValueError(f"review.{key} must be in [0,1]")
    if result["rules"]["weight_floor"] > 1 or result["rules"]["min_half_width"] > 1:
        raise ValueError("weight_floor/min_half_width must be <= 1")
    if not isinstance(result["training"]["min_improvement"], (int, float)) or not math.isfinite(result["training"]["min_improvement"]) or result["training"]["min_improvement"] < 0:
        raise ValueError("min_improvement must be finite and nonnegative")
    if result["data"]["color_policy"] not in ("strict_rgb", "rgb_or_gray"):
        raise ValueError("color_policy must be strict_rgb or rgb_or_gray")
    if type(result["forecast"]["adapt_recursive"]) is not bool:
        raise ValueError("adapt_recursive must be boolean")
    if upgraded:
        settings = result['thesis_integration']
        for key in ('initial_fcm_pairs','fcm_clusters','fcm_iterations','sample_window_size','volume_max_refinements','volume_max_voxels'):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f'thesis_integration.{key} must be a positive integer')
        if settings['sample_window_size'] < 3 or not 0 <= settings['sample_overlap_ratio'] < 1:
            raise ValueError('source sample windows need size>=3 and overlap in [0,1)')
        stride = settings['sample_window_size']*(1-settings['sample_overlap_ratio'])
        if stride != int(stride) or stride < 1:
            raise ValueError('integral positive sample stride required')
        if not 0 < settings['volume_epsilon'] < .05 or not math.isfinite(settings['fcm_tolerance']) or settings['fcm_tolerance'] < 0:
            raise ValueError('invalid volume epsilon or FCM tolerance')
        if settings['sample_tail_policy'] != THESIS_DEFAULTS['sample_tail_policy'] or settings['degenerate_rules'] != THESIS_DEFAULTS['degenerate_rules']:
            raise ValueError('unsupported thesis integration policy')
        if result['training']['defuzzifier_upper'] != 2.:
            raise ValueError('named thesis variant uses explicit h/hprime upper bound2')
    if picture:
        opt = result['picture']
        if opt['mode'] not in ('A', 'B') or opt['beta_scope'] not in ('pixel', 'rule'):
            raise ValueError('picture requires mode A/B and beta_scope pixel/rule')
        if type(opt['learn_alpha']) is not bool:
            raise ValueError('picture.learn_alpha must be boolean')
        if any(result['four_point'][key] != .5 for key in ('rho', 'k')):
            raise ValueError('PFS requires fixed rho=0.5 and k=0.5')
        for key in ('alpha', 'neutral_share'):
            if type(opt[key]) not in (int, float) or not 0 <= opt[key] <= 1:
                raise ValueError(f'picture.{key} must be in [0,1]')
        for key in ('beta_initial', 'h_initial', 'h_prime_initial'):
            values = opt[key]
            limit = 1 if key == 'beta_initial' else 2
            if not isinstance(values, list) or len(values) != 4 or any(
                    type(v) not in (int,float) or not .001 <= v <= limit for v in values):
                raise ValueError(f'picture.{key} needs four values in [0.001,{limit}]')
    if chapter2:
        training = result['training']
        if type(training['alpha_epochs']) is not int or training['alpha_epochs'] < 1:
            raise ValueError('training.alpha_epochs must be a positive integer')
        for key in ('adam_alpha','adam_epsilon'):
            if isinstance(training[key],bool) or not isinstance(training[key],(int,float)) or not math.isfinite(training[key]) or training[key] <= 0:
                raise ValueError(f'training.{key} must be finite and positive')
        for key in ('adam_beta1','adam_beta2'):
            if isinstance(training[key],bool) or not isinstance(training[key],(int,float)) or not 0 <= training[key] < 1:
                raise ValueError(f'training.{key} must be in [0,1)')
        if result['forecast']['adapt_recursive']:
            raise ValueError('Chapter 2 rulebase is fixed after training; set forecast.adapt_recursive=false')
    if four_point:
        shape = result['four_point']
        for key in ('rho','k','boundary_tolerance'):
            if isinstance(shape[key],bool) or not isinstance(shape[key],(int,float)) or not math.isfinite(shape[key]):
                raise ValueError(f'four_point.{key} must be finite numeric')
        if not 0 <= shape['rho'] <= 1 or shape['k'] <= 0:
            raise ValueError('four_point requires rho in [0,1] and k>0')
        if not 0 <= shape['boundary_tolerance'] < result['rules']['min_half_width']:
            raise ValueError('boundary_tolerance must be nonnegative and smaller than min_half_width')
        for key in ('tail_policy','degeneracy_policy'):
            expected = CHAPTER2_DEGENERACY_POLICY if chapter2 and key == 'degeneracy_policy' else FOUR_POINT_DEFAULTS[key]
            if shape[key] != expected:
                raise ValueError(f'unsupported four_point.{key}')
        if result['training']['defuzzifier_upper'] != 2.:
            raise ValueError('four_point uses explicit defuzzifier upper bound2')
    if fwadam:
        from .optimization.fwadam_runtime import POLICIES as FW_POLICIES
        fw = result['fwadam']
        if fw['policies'] != FW_POLICIES:
            raise ValueError('fwadam.policies must match explicit_policy_v1')
        if type(fw['threshold_period']) is not int or fw['threshold_period'] < 1:
            raise ValueError('fwadam.threshold_period must be positive integer')
        for key in ('omega_min','omega_max','coefficient_lower','beta_upper','h_upper'):
            if isinstance(fw[key],bool) or not isinstance(fw[key],(int,float)) or not math.isfinite(fw[key]):
                raise ValueError(f'fwadam.{key} must be finite numeric')
        if not 0 <= fw['omega_min'] <= fw['omega_max'] <= 1:
            raise ValueError('invalid FWADAM+ initial cosine window')
        if not 0 < fw['coefficient_lower'] < 1 or fw['beta_upper'] != 1 or fw['h_upper'] != 2:
            raise ValueError('explicit FWADAM+ coefficient box requires lower in (0,1), beta upper1, h upper2')
    return result
