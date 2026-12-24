import numpy as np


class GradientDescent:

    def __init__(self, lr=0.1):
        self.lr = lr

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class Momentum:

    def __init__(self, lr=0.1, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.beta
            v += (1 - self.beta) * g
            p -= self.lr * v


class RMSProp:

    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.s = None

    def step(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        for p, g, s in zip(params, grads, self.s):
            s *= self.beta
            s += (1 - self.beta) * g ** 2
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam:

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        c1 = 1 - self.beta1 ** self.t
        c2 = 1 - self.beta2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g ** 2
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def get_optimizer(name, lr, **kwargs):
    if name in ('gd', 'batch_gd', 'sgd', 'minibatch_gd'):
        return GradientDescent(lr=lr)
    if name == 'momentum':
        return Momentum(lr=lr, **kwargs)
    if name == 'rmsprop':
        return RMSProp(lr=lr, **kwargs)
    if name == 'adam':
        return Adam(lr=lr, **kwargs)
    raise ValueError("Unknown optimizer: " + name)
