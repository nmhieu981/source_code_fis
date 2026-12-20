"""Fail-closed audited configuration; config text cannot certify missing implementations."""
from pathlib import Path
import yaml
from .exceptions import UnresolvedSpecificationError

REQUIRED_POLICIES = {
    "preprocessing.hod_policy":"A01", "preprocessing.hod_scale_policy":"A02",
    "preprocessing.resize_policy":"B01", "membership.parameter_estimation_policy":"A02",
    "membership.complex_phase_mapping":"A03", "rule_generation.grouping_policy":"A05",
    "rule_generation.histogram_variable":"A05", "rule_generation.center_key_policy":"A04",
    "rule_generation.membership_weight_policy":"A05", "geometry.domain_policy":"B03",
    "geometry.halfspace_policy":"A06", "rule_review.parameter_comparison_policy":"A07",
    "rule_review.branch_precedence_policy":"A09", "rule_review.pair_order_policy":"B10",
    "inference.exterior_point_policy":"B04", "optimization.feasible_set":"B05",
    "optimization.penalty_policy":"B07", "optimization.selection_policy":"B06",
    "experiment.protocol":"A15", "experiment.dataset_manifest":"A16",
    "experiment.metric_scale_policy":"B09", "experiment.split_policy":"A16"}


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config,dict):
        raise ValueError("configuration must be a mapping")
    if config.get("project",{}).get("fidelity_mode") not in ("audited","literal_diagnostic","documented_variant"):
        raise ValueError("unknown fidelity_mode")
    if config["project"]["fidelity_mode"] == "documented_variant":
        from .variant_config import validate_variant_config
        return validate_variant_config(config)
    return config


def unresolved_fields(config):
    missing = []
    for path,identifier in REQUIRED_POLICIES.items():
        value = config
        for name in path.split("."):
            value = value.get(name) if isinstance(value,dict) else None
        if value is None:
            missing.append({"field":path,"ambiguity":identifier})
    return missing


def require_full_model(config):
    if config.get("project",{}).get("fidelity_mode") == "documented_variant":
        from .variant_config import validate_variant_config
        validate_variant_config(config)
        return
    ids = [entry["ambiguity"] for entry in unresolved_fields(config)]
    # Even user-filled configuration is not executable source verification.
    ids += ["A04","A05","A07","A09","B03","B04","B05","B06","B07","B10"]
    raise UnresolvedSpecificationError("full Adaptive model",sorted(set(ids)))
