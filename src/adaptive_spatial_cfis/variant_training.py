"""Reference27 inference derivatives and a DOCUMENTED experimental optimizer.

The box surrogate, bounds, moment floor, projection, and loss backtracking are
ASSUMED policies, not the unresolved FWADAM+ oracle/penalty in Table3/Eq21.
No Adam, bias correction, ANFIS or TSK implementation is used.
"""
import numpy as np
from .inference.co_spatial_cfis import infer_from_firing
from .optimization.fwadam_plus import moment_update, parameter_update
from .inference.interpolation import interpolate
from .inference.dependency import combine_channels

COEFFICIENT_FLOOR = 1e-3


def pack_parameters(rules, bias, gamma):
    return np.r_[[r.beta for r in rules], bias,
                 np.array([r.h for r in rules]).ravel(),
                 np.array([r.h_prime for r in rules]).ravel(), gamma]


def unpack_parameters(parameters, count, width=3):
    p = np.asarray(parameters, dtype=np.float64)
    if width not in (3,4) or p.shape != ((1+2*width)*count+2,) or not np.isfinite(p).all():
        raise ValueError('coefficient vector has invalid shape/values')
    split = (width+1)*count+1
    return p[:count+1], p[count+1:split].reshape(count,width), p[split:-1].reshape(count,width), float(p[-1])


def _details(parameters, boundaries, current, firing):
    """[27] triangle kernel or F04 explicit four-coefficient weighted extension."""
    boundaries = np.asarray(boundaries,dtype=float)
    if boundaries.ndim != 2 or boundaries.shape[1] not in (6,8) or not np.isfinite(boundaries).all():
        raise ValueError('paired boundary matrix must have 6 or 8 columns')
    width = boundaries.shape[1]//2
    beta,h,hp,gamma = unpack_parameters(parameters,len(boundaries),width)
    if width == 3:
        return infer_from_firing(current,firing,beta,boundaries[:,:3],boundaries[:,3:],h,hp,gamma)
    if np.any(h < 0) or np.any(hp < 0) or np.any(h.sum(axis=1) <= 0) or np.any(hp.sum(axis=1) <= 0):
        raise ValueError('positive four-point defuzzification denominator required')
    w = interpolate(firing,beta)
    da = np.sum(h*boundaries[:,:4],axis=1)/h.sum(axis=1)
    dh = np.sum(hp*boundaries[:,4:],axis=1)/hp.sum(axis=1)
    return dict(interpolation=w,def_amplitude=da,def_hod=dh,**combine_channels(current,w,da,dh,gamma))


def infer(parameters, boundaries, current, firing):
    result = _details(parameters,boundaries,current,firing)
    return result['combined']


def loss_gradient(parameters, boundaries, current, firing, target):
    """Analytic gradient of standard RMSE through [27] Eqs12-18.

    Rule boundaries/firing are fixed during coefficient learning. This variant
    adapts antecedents from observed histograms, not Table3's alpha gradient.
    """
    count = len(boundaries)
    width = np.asarray(boundaries).shape[1]//2
    beta,h,hp,gamma = unpack_parameters(parameters, count,width)
    details = _details(parameters,boundaries,current,firing)
    prediction = details['combined']
    residual = prediction - np.asarray(target)
    if residual.shape != prediction.shape or not np.isfinite(residual).all() or not len(residual):
        raise ValueError('finite matching nonempty target required')
    loss = float(np.sqrt(np.mean(residual**2)))
    if loss == 0:
        return loss, np.zeros_like(parameters)
    dl = residual/(len(residual)*loss)
    w = details['interpolation']
    da,dh = details['def_amplitude'],details['def_hod']
    x = np.asarray(current)
    dw = (np.column_stack([firing,np.ones(len(firing))])-w[:,None])/beta.sum()
    gbeta = dw.T @ (dl*(gamma*da.mean()+(1-gamma)*x*dh.mean()))
    gh = np.sum(dl*gamma*w)*(boundaries[:,:width]-da[:,None])/(count*h.sum(axis=1)[:,None])
    ghp = np.sum(dl*(1-gamma)*x*w)*(boundaries[:,width:]-dh[:,None])/(count*hp.sum(axis=1)[:,None])
    ggamma = np.sum(dl*(w*da.mean()-x*(1+w*dh.mean())))
    return loss, np.r_[gbeta,gh.ravel(),ghp.ravel(),ggamma]


class BoxMomentOptimizer:
    """Moment kernels + exact bounded quadratic oracle + projected backtracking.

    Oracle argmin_s eta*<cumulative_m,s> + lambda*||s-current||^2,
    subject to coefficient boxes. If the moment direction is not descending,
    the current-gradient oracle is tried. Actual batch RMSE controls acceptance.
    """
    def __init__(self, size, settings):
        self.settings = settings
        self.t = 0
        self.m = np.zeros(size)
        self.v = np.zeros(size)
        self.cumulative = np.zeros(size)

    def step(self, parameters, objective):
        loss,gradient = objective(parameters)
        self.t += 1
        cfg = self.settings
        self.m,self.v = moment_update(gradient,self.m,self.v,rho1=cfg['rho1'],rho2=cfg['rho2'],decay=cfg['decay'],t=self.t)
        self.cumulative += self.m
        lower = np.full(len(parameters), COEFFICIENT_FLOOR)
        lower[-1] = 0
        upper = np.ones(len(parameters))
        count = (len(parameters)-2)//7
        upper[count+1:-1] = cfg.get('defuzzifier_upper',1.)
        best, after, accepted = parameters.copy(), loss, False
        for direction in (self.cumulative, gradient):
            oracle = np.clip(parameters-cfg['eta']*direction/(2*cfg['surrogate_l2']),lower,upper)
            proposal = parameter_update(parameters,oracle,np.maximum(self.v,cfg['moment_floor']),t=self.t)
            step = cfg['step_scale']
            for _ in range(cfg['line_search_steps']):
                candidate = np.clip(parameters+step*(proposal-parameters), lower, upper)
                candidate_loss,_ = objective(candidate)
                if candidate_loss < after:
                    best,after,accepted = candidate,candidate_loss,True
                    break
                step *= 0.5
            if accepted:
                break
        return best, {'rmse_before': loss, 'rmse_after': after, 'accepted': accepted, 'optimizer_step': self.t}
