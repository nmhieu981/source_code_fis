import numpy as np
from ..validation import finite_array, same_shape


def evaluate_arrays(target,prediction,*,scale,pooling="all_pixels",constant_target="error"):
    """Standard RMSE/SSE-SST R². Not [27]'s mislabeled Eq.(20) sqrt(SSE)."""
    target,prediction = finite_array(target,"target"),finite_array(prediction,"prediction")
    same_shape(target,prediction)
    if scale not in (1,255) or pooling != "all_pixels" or constant_target not in ("error","null"):
        raise ValueError("explicit scale 1/255, all_pixels pooling and error/null SST policy required")
    if np.any((target < 0) | (target > scale)):
        raise ValueError("target outside declared scale; predictions are not clipped")
    sse = float(np.sum((target-prediction)**2))
    sst = float(np.sum((target-target.mean())**2))
    if sst == 0 and constant_target == "error":
        raise ValueError("R² undefined for constant target (SST=0)")
    return {"rmse":float(np.sqrt(sse/target.size)),"r2":1-sse/sst if sst else None,
            "sse":sse,"sst":sst,"n":target.size,"scale":scale,"pooling":pooling,
            "definition":"RMSE=sqrt(SSE/n); R2=1-SSE/SST"}


def reference27_literal_loss(target,prediction):
    """[27] Eq.(20), p.4531: sqrt(sum squared errors), without 1/n."""
    target,prediction = finite_array(target),finite_array(prediction)
    same_shape(target,prediction)
    return float(np.linalg.norm((prediction-target).ravel()))


def reference27_loss_gradient_wrt_prediction(target,prediction):
    """Derivative of literal Eq.(20), valid away from zero residual norm."""
    target,prediction = finite_array(target),finite_array(prediction)
    same_shape(target,prediction)
    norm = reference27_literal_loss(target,prediction)
    if norm == 0:
        raise ValueError("norm loss nondifferentiable at zero residual")
    return (prediction-target)/norm
