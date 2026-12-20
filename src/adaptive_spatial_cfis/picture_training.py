"""PFS V10 experimental training. Policies in docs/paper/pfs_v10.md.
Learn beta and shared h/h' with fixed V9 ABCD boundaries (rho = k = 0.5).
"""
from time import perf_counter
import numpy as np

from .picture_inference import infer_picture, loss_gradient
from .validation import finite_array


class PictureState:
    """Named PFS tensors; checkpoints are frozen prediction snapshots."""
    def __init__(self, config, count, pixels, saved=None):
        self.options = opt = config['picture']
        self.per_pixel = opt['beta_scope'] == 'pixel'
        shape = (pixels if self.per_pixel else 1, count, 4)
        initial = dict(beta=opt['beta_initial'], h=opt['h_initial'], h_prime=opt['h_prime_initial'],
                       alpha=opt['alpha'])
        self.shapes = dict(beta=shape, h=(4,), h_prime=(4,), alpha=())
        self.values = {}
        for name, dims in self.shapes.items():
            if saved is None:
                value = np.broadcast_to(np.asarray(initial[name], dtype=float), dims).copy()
            else:
                value = finite_array(saved['picture_'+name], name)
                if value.shape != dims:
                    raise ValueError('invalid PFS checkpoint dimensions: '+name)
            self.values[name] = value
        v = self.values
        if (np.any((v['beta'] < .001) | (v['beta'] > 1)) or not 0 <= v['alpha'] <= 1
                or any(np.any((v[k] < .001) | (v[k] > 2)) for k in ('h','h_prime'))):
            raise ValueError('invalid PFS parameters')
        if saved is not None:
            self.freeze()

    def freeze(self):
        for value in self.values.values():
            value.setflags(write=False)

    def __deepcopy__(self, memo):
        # Forecast copies can share the frozen, potentially large beta tensor.
        from copy import deepcopy
        other = type(self).__new__(type(self))
        other.options = deepcopy(self.options, memo)
        other.per_pixel = self.per_pixel
        other.shapes = self.shapes.copy()
        other.values = {k: v.copy() if v.flags.writeable else v for k, v in self.values.items()}
        return other

    def arguments(self, p, x, hod, indices):
        v, opt = self.values, self.options
        beta = v['beta'][indices] if self.per_pixel else v['beta']
        return (p, x, hod, beta, v['h'], v['h_prime'], float(v['alpha']),
                opt['neutral_share'], opt['mode'])


class PictureAdam:
    """Projected Adam, meeting 2 20:32. Local clocks for sparse coordinate rows.
    Unobserved beta rows are untouched, including moments and bias correction.
    """
    def __init__(self, state, cfg):
        self.cfg = cfg
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in state.values.items()}
        self.v = {k: np.zeros_like(v) for k, v in state.values.items()}
        self.steps = np.zeros(len(state.values['beta']), dtype=np.int64)

    def step(self, state, grads, indices):
        self.t += 1
        cfg = self.cfg
        b1, b2 = cfg['adam_beta1'], cfg['adam_beta2']
        for name, grad in grads.items():
            if not np.isfinite(grad).all():
                raise ValueError('nonfinite PFS gradient: '+name)
            idx, step = Ellipsis, self.t
            if name == 'beta' and state.per_pixel:
                idx = indices
                self.steps[idx] += 1
                step = self.steps[idx, None, None]
            m = b1*self.m[name][idx]+(1-b1)*grad
            v = b2*self.v[name][idx]+(1-b2)*grad**2
            self.m[name][idx], self.v[name][idx] = m, v
            update = (m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+cfg['adam_epsilon'])
            values = state.values[name]
            new = values[idx] - cfg['adam_alpha']*update
            new = np.clip(new, 0 if name == 'alpha' else .001, 2 if name.startswith('h') else 1)
            values[idx] = new


def fit_picture(model, source, cutoff, progress):
    """Final-image batch RMSE, design §7. Fixed epoch count, no test selection."""
    start = perf_counter()
    cfg, opt = model.config['training'], model.config['picture']
    state = PictureState(model.config, len(model.rules), model.observations[-1][0].size)
    model.picture_state = state
    adam = PictureAdam(state, cfg)
    bounds = np.array([r.parameters for r in model.rules])
    for epoch in range(1, cfg['epochs']+1):
        scores = []
        for iid, tid, previous, current, target in model._training_triples(source, cutoff):
            n = min(current.size, cfg['max_pixels_per_pair'])
            idx = np.sort(model.rng.choice(current.size, n, replace=False)) if n < current.size else np.arange(n)
            x, y = current.ravel()[idx], target.ravel()[idx]
            hod = model._hod(previous.ravel()[idx], x)
            loss, grads = loss_gradient(*state.arguments(bounds, x, hod, idx), y)
            if not opt['learn_alpha']:
                del grads['alpha']
            adam.step(state, grads, idx)
            out = infer_picture(*state.arguments(bounds, x, hod, idx))
            score = float(np.sqrt(np.mean((out['combined']-y)**2)))
            scores.append(score)
            model.training_history.append(dict(stage='picture_rmse', epoch=epoch, input_image=iid,
                target_image=tid, sampled_pixels=n, rule_count=len(bounds), optimizer_step=adam.t,
                rmse_before=loss, rmse_after=score, defined_pixels=int(out['defined'].sum()),
                outside_all=int((out['position'] < 0).all(axis=1).sum())))
        if progress:
            progress(dict(epoch=epoch, mean_post_update_batch_rmse=float(np.mean(scores)), rule_count=len(bounds)))
    for rule in model.rules:
        rule.h, rule.h_prime = state.values['h'], state.values['h_prime']
    model.gamma = float(state.values['alpha'])
    model.selection_summary = dict(selection='last_epoch', steps=adam.t, active_groups=list(grads),
                                   beta_rows_updated=int(np.count_nonzero(adam.steps)) if state.per_pixel else 1,
                                   beta_shape=list(state.values['beta'].shape))
    state.freeze()
    model.trained = True
    model.fit_timings['coefficient_seconds_including_io'] = perf_counter()-start
    return model
