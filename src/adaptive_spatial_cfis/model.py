"""Public model API: audited guards or an explicitly documented experimental model."""
from datetime import timedelta
from .config import require_full_model


def horizon_timestamps(cutoff, horizon, *, interval_seconds):
    if cutoff.tzinfo is None or type(horizon) is not int or horizon < 1 or interval_seconds <= 0:
        raise ValueError("aware cutoff, positive integer horizon and positive interval required")
    return [cutoff+timedelta(seconds=interval_seconds*k) for k in range(1,horizon+1)]


class AdaptiveSpatialCFIS:
    def __init__(self,config):
        self.config = config
        self._backend = None
        if config.get("project",{}).get("fidelity_mode") == "documented_variant":
            from .variant_model import VariantModel
            self._backend = VariantModel(config)
            self.config = self._backend.config

    def _ready(self):
        require_full_model(self.config)
        if self._backend is None:
            raise ValueError("no executable backend for this fidelity mode")
        return self._backend

    def fit(self,observed_frames,*,training_cutoff,progress=None):
        self._ready().fit(observed_frames,training_cutoff=training_cutoff,progress=progress)
        return self

    def observe(self,frame):
        return self._ready().observe(frame)

    def update_rulebase(self,features):
        """Variant caller supplies previous,current normalized arrays and source_image."""
        return self._ready().update_rules(features["previous"],features["current"],features["source_image"])

    def predict_next(self,*,cutoff):
        return self._ready().predict_next(cutoff=cutoff)

    def forecast(self,*,cutoff,horizon,protocol):
        if protocol not in ("online_observed","recursive_predicted"):
            raise ValueError("protocol must be online_observed or recursive_predicted")
        return self._ready().forecast(cutoff=cutoff,horizon=horizon,protocol=protocol)

    def save(self,path,*,provenance=None):
        return self._ready().save(path,provenance=provenance)

    @classmethod
    def load(cls,path):
        from .variant_model import VariantModel
        backend = VariantModel.load(path)
        model = cls(backend.config)
        model._backend = backend
        return model

    @property
    def state(self):
        return self._ready()
