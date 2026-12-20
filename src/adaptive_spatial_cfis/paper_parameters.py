"""[27] Eqs.(6)-(18), section 5.3 p.4535: unshared parameter groups.

This is a parameter container and initializer, not a full FWADAM+ trainer.
Full user thesis p.97/PDF111 explicitly initializes gamma=0.5 in its example.
This source-backed initialization does not specify a full feasible training set.
"""
from dataclasses import dataclass
import numpy as np
from .validation import finite_array


@dataclass
class Reference27Parameters:
    alpha: np.ndarray       # [R,6], a,b,c,a',b',c'
    beta: np.ndarray        # [N,R+1], includes pixel-specific bias
    h: np.ndarray          # [R,3], allowed to exceed one
    h_prime: np.ndarray    # [R,3]
    gamma: float

    def __post_init__(self):
        self.alpha = finite_array(self.alpha, 'alpha', 2).copy()
        self.beta = finite_array(self.beta, 'beta', 2).copy()
        self.h = finite_array(self.h, 'h', 2).copy()
        self.h_prime = finite_array(self.h_prime, 'h_prime', 2).copy()
        count = len(self.alpha)
        if self.alpha.shape != (count, 6) or self.beta.shape[1] != count+1 or self.h.shape != (count, 3) or self.h_prime.shape != (count, 3):
            raise ValueError('expected alpha[R,6], beta[N,R+1], h/h_prime[R,3]')
        if np.any(self.alpha <= 0) or np.any(self.beta < 0) or np.any(self.beta > 1) or np.any(self.beta.sum(axis=1) == 0) or np.any(self.h < 0) or np.any(self.h_prime < 0) or np.any(self.h.sum(axis=1) == 0) or np.any(self.h_prime.sum(axis=1) == 0):
            raise ValueError('invalid alpha/beta or zero defuzzification denominator')
        self.gamma = float(self.gamma)
        if not np.isfinite(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError('explicit gamma in [0,1] required')

    @classmethod
    def initialize(cls, pixels, rules, *, gamma=.5):
        """[27] section5.3: alpha=beta=1, h=h'=(1,2,1); thesis p.97: gamma=.5."""
        if type(pixels) is not int or type(rules) is not int or pixels < 1 or rules < 1:
            raise ValueError('positive integer pixel and rule counts required')
        h = np.tile([1., 2., 1.], (rules, 1))
        return cls(np.ones((rules, 6)), np.ones((pixels, rules+1)), h, h.copy(), gamma)

    def vector(self):
        """Lossless group order alpha,beta,h,h_prime,gamma; no coefficient tying."""
        return np.r_[self.alpha.ravel(), self.beta.ravel(), self.h.ravel(), self.h_prime.ravel(), self.gamma]

    def with_vector(self, vector):
        """Restore all groups, preserving their rule/pixel indices."""
        p = finite_array(vector, 'parameter vector', 1)
        r, n = len(self.alpha), len(self.beta)
        sizes = [6*r, n*(r+1), 3*r, 3*r, 1]
        if len(p) != sum(sizes):
            raise ValueError('parameter vector size does not match this structure')
        a,b,h,hp,g = np.split(p, np.cumsum(sizes)[:-1])
        return type(self)(a.reshape(r,6), b.reshape(n,r+1), h.reshape(r,3), hp.reshape(r,3), float(g[0]))
