"""Standard metrics plus explicitly supplementary image/change diagnostics.

Paper comparison: Adaptive Section V, pp.39344-39348 (RMSE/R²).
MAE/bias/PSNR and observed-change masks are additional diagnostics, not paper
metrics. Masks are formed AFTER prediction and never influence the model.
"""
import math
import numpy as np
from .metrics import evaluate_arrays


def image_metrics(target, prediction, *, previous, change_threshold=5/255):
    result = evaluate_arrays(target,prediction,scale=1,constant_target='null')
    previous = np.asarray(previous,dtype=np.float64)
    if previous.shape != target.shape or not np.isfinite(previous).all():
        raise ValueError('previous actual image must match target shape')
    if not np.isfinite(change_threshold) or not 0 < change_threshold <= 1:
        raise ValueError('change threshold must be in (0,1]')
    error = np.asarray(prediction)-target
    dynamic = np.abs(target-previous) >= change_threshold
    result.update(rmse_255=result['rmse']*255,mae=float(np.mean(np.abs(error))),
        mae_255=float(np.mean(np.abs(error)))*255,bias=float(error.mean()),
        abs_error_sum=float(np.abs(error).sum()),error_sum=float(error.sum()),
        target_mean=float(target.mean()),
        psnr_db=20*math.log10(1/result['rmse']) if result['rmse'] else None,
        psnr_zero_error_policy='null_instead_of_infinity',
        dynamic_pixels=int(dynamic.sum()),dynamic_sse=float(np.sum(error[dynamic]**2)),
        dynamic_rmse=float(np.sqrt(np.mean(error[dynamic]**2))) if dynamic.any() else None,
        dynamic_threshold=change_threshold,raw_predictions_clipped=False)
    return result


def pool_rows(rows):
    """Welford merge from per-image sufficient statistics; not mean of RMSEs."""
    rows = list(rows)
    if not rows:
        raise ValueError('no measurement rows to pool')
    n,mean,sst,sse,absolute,signed,dynamic_sse,dynamic_n = 0,0.,0.,0.,0.,0.,0.,0
    for row in rows:
        k = int(row['n'])
        m = float(row['target_mean'])
        delta = m-mean
        sst += float(row['sst'])+delta*delta*n*k/(n+k)
        mean += delta*k/(n+k)
        n += k
        sse += float(row['sse'])
        absolute += float(row['abs_error_sum'])
        signed += float(row['error_sum'])
        dynamic_sse += float(row['dynamic_sse'])
        dynamic_n += int(row['dynamic_pixels'])
    rmse = math.sqrt(sse/n)
    r2s = [float(r['r2']) for r in rows if r['r2'] is not None]
    return dict(frames=len(rows),n=n,sse=sse,sst=sst,rmse=rmse,rmse_255=rmse*255,
        r2=1-sse/sst if sst else None,mae=absolute/n,mae_255=absolute/n*255,bias=signed/n,
        psnr_db=20*math.log10(1/rmse) if rmse else None,
        mean_frame_rmse=float(np.mean([r['rmse'] for r in rows])),
        std_frame_rmse=float(np.std([r['rmse'] for r in rows],ddof=0)),
        mean_frame_r2=float(np.mean(r2s)) if r2s else None,
        dynamic_pixels=dynamic_n,dynamic_rmse=math.sqrt(dynamic_sse/dynamic_n) if dynamic_n else None,
        pooling='all_pixels_across_evaluated_frames',raw_predictions_clipped=False)
