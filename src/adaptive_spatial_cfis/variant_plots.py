"""Measured experiment plots, with a run-local Matplotlib cache."""
import csv
import os
from pathlib import Path
import numpy as np


def _pyplot(directory):
    cache = Path(directory).resolve()/'.matplotlib'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot
    return pyplot


def comparison_plot(target, prediction, directory, *, filename='last_target_comparison.png',
                    variant_name='', cutoff='', target_timestamp='', protocol='', horizon=1):
    """Display raw scale-1 forecast/target/error after target access is authorized.

    Visualization only: error/metrics use unrounded floats; both grayscale
    panels share [0,255]. Missing future truth is explicitly left unavailable.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.ndim != 2 or not prediction.size or not np.isfinite(prediction).all():
        raise ValueError('comparison requires a nonempty finite 2D prediction')
    if target is not None:
        target = np.asarray(target, dtype=np.float64)
        if target.shape != prediction.shape or not np.isfinite(target).all():
            raise ValueError('comparison target must be finite and match prediction shape')
    plt = _pyplot(directory)
    figure, axes = plt.subplots(1,3,figsize=(17,5.8),constrained_layout=True)
    try:
        axes[0].imshow(prediction*255,cmap='gray',vmin=0,vmax=255)
        axes[0].set_title('Ảnh dự đoán',fontsize=14)
        axes[1].set_title('Ảnh thực tại thời điểm đích (xám)',fontsize=14)
        axes[2].set_title('Sai khác tuyệt đối |dự đoán − thực|',fontsize=14)
        if target is not None:
            axes[1].imshow(target*255,cmap='gray',vmin=0,vmax=255)
            difference = (prediction-target)*255
            error = axes[2].imshow(np.abs(difference),cmap='inferno',vmin=0,
                                   vmax=max(float(np.abs(difference).max()),1e-12))
            figure.colorbar(error,ax=axes[2],fraction=.046,pad=.025,
                            label='Sai khác cường độ (thang 0–255)')
            rmse = float(np.sqrt(np.mean(difference**2)))
            mae = float(np.mean(np.abs(difference)))
            footer = (f'RMSE = {rmse:.2f}/255 | MAE = {mae:.2f}/255 • '
                      'Hai ảnh dùng chung thang xám 0–255; màu sáng = sai số lớn')
        else:
            for axis in axes[1:]:
                axis.text(.5,.5,'Chưa có ảnh thực tại thời điểm đích',
                          ha='center',va='center',wrap=True,transform=axis.transAxes)
            footer = 'Dự báo tương lai: chưa có ảnh thực để tính sai khác, RMSE hoặc MAE.'
        for axis in axes:
            axis.set_axis_off()
        title = f'{variant_name} • {protocol} • horizon = {horizon}'
        if cutoff or target_timestamp:
            title += f'\nCutoff: {cutoff} → Đích: {target_timestamp}'
        figure.suptitle(title,fontsize=13)
        figure.supxlabel(footer,fontsize=10)
        path = Path(directory)/filename
        figure.savefig(path,dpi=150)
        return path
    finally:
        plt.close(figure)


def training_and_metric_plots(run):
    run = Path(run)
    plt = _pyplot(run)
    history_path = run/'training_history.csv'
    if history_path.exists():
        with history_path.open(encoding='utf-8',newline='') as stream:
            rows = list(csv.DictReader(stream))
        epochs = sorted({int(r['epoch']) for r in rows})
        scores = [np.mean([float(r['rmse_after']) for r in rows if int(r['epoch']) == e]) for e in epochs]
        figure, axis = plt.subplots(figsize=(7,4),constrained_layout=True)
        axis.plot(epochs,scores,'o-')
        axis.set(xlabel='Epoch',ylabel='Mean post-update sampled batch RMSE (scale 1)',
                 title='Measured training history — documented variant')
        axis.grid(alpha=.25)
        figure.savefig(run/'training_curve.png',dpi=150)
        plt.close(figure)
    figure, axis = plt.subplots(figsize=(8,4),constrained_layout=True)
    plotted = False
    for directory in ('online','recursive'):
        path = run/directory/'metrics.csv'
        if path.exists():
            with path.open(encoding='utf-8',newline='') as stream:
                rows = list(csv.DictReader(stream))
            axis.plot(range(1,len(rows)+1),[float(r['rmse']) for r in rows],label=directory)
            plotted = True
    if plotted:
        axis.set(xlabel='Held-out frame offset from training cutoff',ylabel='All-pixels RMSE (scale 1)',
                 title='Measured forecasts — separate observation protocols')
        axis.legend()
        axis.grid(alpha=.25)
        figure.savefig(run/'forecast_errors.png',dpi=150)
    plt.close(figure)
