"""策略价值网络的 numpy 推理。"""
import numpy as np

HEADS, LAYERS = 4, 2


def ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


class Net:
    def __init__(self, path):
        z = np.load(path)
        self.p = {k: z[k].astype(np.float32) for k in z.files}

    def lin(self, n, x):
        return x @ self.p[n + '.weight'].T + self.p[n + '.bias']

    def __call__(self, e, m, want_v=False):
        p = self.p
        n = int(e['mask'].sum())
        F, G = e['F'][:n], e['G']
        ei, ew = e['ei'][:n], e['ew'][:n]
        ee = (p['ee.weight'][ei] * (ew * (ei > 0))[..., None]).sum(1)
        su = p['ee.weight'][e['su'][:n]] * (e['su'][:n] > 0)[:, None]
        x = np.concatenate([p['es.weight'][e['sp'][:n]], ee, su, F, np.repeat(G[None], n, 0)], -1)
        x = np.maximum(self.lin('inp', x), 0)
        D = x.shape[1]
        for i in range(LAYERS):
            b = f'blocks.{i}.'
            y = ln(x, p[b + 'n1.weight'], p[b + 'n1.bias'])
            q, k, v = self.lin(b + 'qkv', y).reshape(n, 3, HEADS, D // HEADS).transpose(1, 2, 0, 3)
            a = q @ k.transpose(0, 2, 1) / np.sqrt(D // HEADS)
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            x = x + self.lin(b + 'o', (a @ v).transpose(1, 0, 2).reshape(n, D))
            y = ln(x, p[b + 'n2.weight'], p[b + 'n2.bias'])
            x = x + self.lin(b + 'f2', np.maximum(self.lin(b + 'f1', y), 0))
        x = ln(x, p['nf.weight'], p['nf.bias'])
        o = F[:, 0:1]
        po = (x * o).sum(0) / max(o.sum(), 1); pe = (x * (1 - o)).sum(0) / max((1 - o).sum(), 1)
        act = x[int(e['actor'])] if int(e['actor']) < n else x[0]
        val = None
        if want_v:
            val = float(self.lin('v2', np.maximum(self.lin('v1', np.concatenate([po, pe, act, G])), 0))[0])
        xt = np.concatenate([p['none'][None], x], 0)
        At = np.minimum(e['At'][:m], n)
        ea = p['ea.weight']
        h = np.concatenate([np.repeat(act[None], m, 0), xt[At], np.repeat((po + pe)[None], m, 0), ea[e['A'][:m]],
                            ea[e['Ao'][:m]] * (e['Ao'][:m] > 0)[:, None], e['AF'][:m]], -1)
        h = np.maximum(self.lin('a1', h), 0); h = np.maximum(self.lin('a2', h), 0)
        return self.lin('a3', h)[:, 0] + e['H'][:m], val


class Ensemble:
    """多份权重取平均打分。"""
    def __init__(self, paths):
        self.nets = [Net(p) for p in paths]

    def __call__(self, e, m):
        return sum(n(e, m)[0] for n in self.nets) / len(self.nets), None
