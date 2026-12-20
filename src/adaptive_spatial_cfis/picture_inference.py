"""Experimental PFS. Sources and assumed policies: docs/paper/de_xuat_nang_cap_pfs.md §§2–5.
The component order is positive, neutral, negative, refusal. No delta movement.
"""
import numpy as np
from .validation import finite_array, same_shape
from .thesis_chapter2 import channel_membership, defuzzify


def _arrays(boundaries, amplitude, hod):
    p = finite_array(boundaries, 'ABCD', 2)
    x = finite_array(amplitude, 'amplitude', 1)
    y = finite_array(hod, 'HoD', 1)
    same_shape(x, y)
    if p.shape[1] != 8 or np.any(np.diff(p.reshape(-1, 4), axis=1) < 0):
        raise ValueError('expected ordered ABCD on both channels')
    return p, x, y


def picture_membership(boundaries, amplitude, hod, neutral_share):
    """Meeting 1 05:19–08:22, 15:10–19:36 and board 23:38.

    Assumed: shortest Euclidean distance to the closed V9 base, exact edges.
    Positive height on vertical shoulders and singletons takes precedence.
    """
    p, x, y = _arrays(boundaries, amplitude, hod)
    if not 0 <= neutral_share <= 1:
        raise ValueError('neutral_share must be in [0,1]')
    mx = np.column_stack([channel_membership(x, *b[:4]) for b in p])
    my = np.column_stack([channel_membership(y, *b[4:]) for b in p])
    z = np.minimum(mx, my)
    x, y = x[:, None], y[:, None]
    dx = x - np.clip(x, p[:, 0], p[:, 3])
    dy = y - np.clip(y, p[:, 4], p[:, 7])
    distance = np.hypot(dx, dy)
    outside = distance > 0
    edge = (x == p[:, 0]) | (x == p[:, 3]) | (y == p[:, 4]) | (y == p[:, 7])
    position = np.where(outside, -1, np.where(edge, 0, 1)).astype(np.int8)
    q = np.empty((*z.shape, 4))
    q[..., 0] = z
    q[..., 1] = np.where(outside, 0., neutral_share * (1-z))
    q[..., 2] = np.where(outside, -np.expm1(-distance), (1-neutral_share) * (1-z))
    q[..., 3] = np.where(outside, np.exp(-distance), 0.)
    if np.any((q < 0) | (q > 1)) or not np.allclose(q.sum(axis=2), 1., rtol=0, atol=1e-12):
        raise ValueError('invalid picture memberships')
    return dict(q=q, position=position, distance=distance, mx=mx, my=my)


def infer_picture(boundaries, amplitude, hod, beta, h, h_prime, alpha, neutral_share, mode):
    """Meeting 2 16:20–18:39, 21:54–22:20. A: [27] pp.4530/4545, no bias.
    B: experimental rule-wise normalization, design §3. h/h_prime are shared.
    """
    p, x, y = _arrays(boundaries, amplitude, hod)
    out = picture_membership(p, x, y, neutral_share)
    q = out['q']
    beta = finite_array(beta, 'picture beta', 3)
    if beta.shape not in (q.shape, (1, len(p), 4)) or np.any(beta < 0):
        raise ValueError('expected nonnegative beta [pixels or 1,rules,4]')
    h = finite_array(h, 'shared h', 1)
    hp = finite_array(h_prime, 'shared h_prime', 1)
    if h.shape != (4,) or hp.shape != (4,) or np.any(h < 0) or np.any(hp < 0) or not 0 <= alpha <= 1:
        raise ValueError('invalid shared h, h_prime or alpha')
    da = defuzzify(p[:, :4], np.broadcast_to(h, (len(p), 4)))
    dh = defuzzify(p[:, 4:], np.broadcast_to(hp, (len(p), 4)))
    s = np.einsum('ijc,ijc->ij', q, beta)
    mass = beta.sum(axis=2)
    if np.any(mass <= 0) or not np.isfinite(mass.sum()):
        raise ValueError('each rule needs positive finite beta mass')
    if mode == 'A':
        w = s.sum(axis=1) / mass.sum(axis=1)
        # Same W_i multiplies each DEF, including rules with smaller S_ij.
        weights = np.broadcast_to(w[:, None]/len(p), s.shape)
        defined = np.ones(len(x), dtype=bool)
    elif mode == 'B':
        w = s / mass
        total = w.sum(axis=1)
        defined = total > 0
        weights = np.divide(w, total[:, None], out=np.zeros_like(w), where=defined[:, None])
    else:
        raise ValueError('PFS mode must be A or B')
    real = np.where(defined, np.einsum('ij,j->i', weights, da), x)
    phase = np.einsum('ij,j->i', weights, dh)
    phase_prediction = x * (1+phase)
    combined = alpha*real + (1-alpha)*phase_prediction
    return dict(**out, scores=s, w=w, weights=weights, defined=defined,
                amplitude_def=da, hod_def=dh, real=real, phase=phase,
                phase_prediction=phase_prediction, combined=combined)


def loss_gradient(boundaries, amplitude, hod, beta, h, h_prime, alpha, neutral_share, mode, target):
    """Chain rule for final-image RMSE (meeting 2 22:21, design §§3,7).
    Returns derivatives w.r.t. full beta or its shared row, h, h' and alpha. ABCD is fixed.
    """
    p, x, y = _arrays(boundaries, amplitude, hod)
    beta, h, hp = map(np.asarray, (beta, h, h_prime))
    out = infer_picture(p, x, y, beta, h, hp, alpha, neutral_share, mode)
    target = finite_array(target, 'target', 1)
    same_shape(target, x)
    err = out['combined'] - target
    loss = float(np.sqrt(np.mean(err**2)))
    g = err / (loss*len(x)) if loss else np.zeros_like(x)
    da, dh = out['amplitude_def'], out['hod_def']
    ga = g * alpha
    ghod = g * (1-alpha) * x
    dweights = ga[:, None]*da + ghod[:, None]*dh
    mass = beta.sum(axis=2)
    if mode == 'A':
        ds = (dweights.mean(axis=1)/mass.sum(axis=1))[:, None]
        db = ds[..., None] * (out['q'] - out['w'][:, None, None])
    else:
        centered = dweights - (dweights*out['weights']).sum(axis=1, keepdims=True)
        total = out['w'].sum(axis=1, keepdims=True)
        ds = np.divide(centered, total*mass, out=np.zeros_like(centered), where=total > 0)
        db = ds[..., None] * (out['q'] - out['w'][..., None])
    if len(beta) == 1:
        db = db.sum(axis=0, keepdims=True)
    gradients = dict(beta=db, alpha=np.array(g @ (out['real']-out['phase_prediction'])))
    for name, sl, coeff, grad, centers in (('h', slice(0, 4), h, ga, da),
                                           ('h_prime', slice(4, 8), hp, ghod, dh)):
        d_def = np.einsum('i,ij->j', grad, out['weights'])
        gradients[name] = d_def @ (p[:, sl]-centers[:, None]) / coeff.sum()
    return loss, gradients
