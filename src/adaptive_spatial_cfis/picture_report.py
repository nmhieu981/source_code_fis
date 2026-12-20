"""PFS V10 diagnostics on the last observed pair. Design §6, without target data."""
from pathlib import Path
import csv
import numpy as np
from .audit import write_json


def write_picture_report(run, model):
    """Counts use all pixels, including flat rules. Trace uses three fixed pixel indices."""
    run = Path(run)
    opt, state = model.config['picture'], model.picture_state
    values = state.values
    shape = model.config['four_point']
    previous, current = [obs[0] for obs in model.observations]
    hod = model._hod(previous, current)
    counts = np.zeros((len(model.rules), 4), dtype=np.int64)
    outside_all = 0
    size = model.config['forecast']['chunk_pixels']
    for start in range(0, current.size, size):
        out = model.picture_details(slice(start, start+size))
        for k, label in enumerate((1, 0, -1)):
            counts[:, k] += (out['position'] == label).sum(axis=0)
        counts[:, 3] += (out['scores'] > 0).sum(axis=0)
        outside_all += int((out['position'] < 0).all(axis=1).sum())
    indices = np.unique([0, current.size//2, current.size-1])
    out = model.picture_details(indices)
    beta = values['beta'][indices] if state.per_pixel else np.broadcast_to(values['beta'], out['q'].shape)
    rows = []
    for i, index in enumerate(indices):
        row, col = divmod(int(index), current.shape[1])
        for j, rule in enumerate(model.rules):
            mu, neutral, negative, refusal = out['q'][i, j]
            b1, b2, b3, b4 = beta[i,j]
            rows.append(dict(pixel=index, row=row, col=col, X=current[row,col], HoD=hod[row,col],
                rule=rule.rule_id, position={-1:'outside', 0:'edge', 1:'inside'}[out['position'][i,j]],
                distance=out['distance'][i,j], mu=mu, neutral=neutral, negative=negative, refusal=refusal,
                beta1=b1, beta2=b2, beta3=b3, beta4=b4, S=out['scores'][i,j],
                W=out['w'][i] if opt['mode']=='A' else out['w'][i,j],
                DEF_weight=out['weights'][i,j], DEF_X=out['amplitude_def'][j], DEF_HoD=out['hod_def'][j],
                real=out['real'][i], phase=out['phase'][i], phase_prediction=out['phase_prediction'][i],
                alpha=model.gamma, prediction=out['combined'][i]))
    with (run/'picture_pixels.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(run/'picture_summary.json', dict(paper_parity=False, status='assumed', options=opt,
        observations=[obs[1] for obs in model.observations], pixels=current.size,
        outside_all=outside_all, h=values['h'], h_prime=values['h_prime'], alpha=model.gamma,
        beta_shape=list(values['beta'].shape), component_order=['positive','neutral','negative','refusal'],
        rules=[dict(rule_id=r.rule_id, rho=shape['rho'], k=shape['k'], boundaries=r.parameters,
                    inside=n[0], edge=n[1], outside=n[2], positive_score=n[3])
               for r, n in zip(model.rules, counts, strict=True)]))
