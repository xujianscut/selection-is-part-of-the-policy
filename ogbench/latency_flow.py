"""Revision: per-step inference latency of the OGBench flow policy + 10-head critic vs N (batch of one state)."""
import json, time, sys
import numpy as np, torch, torch.nn as nn
ckpt, out = sys.argv[1], sys.argv[2]
dev = 'cuda'


class ELinear(nn.Module):
    def __init__(self, K, i, o):
        super().__init__(); self.w = nn.Parameter(torch.empty(K, i, o)); self.b = nn.Parameter(torch.zeros(K, 1, o))
    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class EMLP(nn.Module):
    def __init__(self, K, i, o, h=512, L=4):
        super().__init__(); dims = [i] + [h] * L
        self.layers = nn.ModuleList([ELinear(K, a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.norms = nn.ModuleList([nn.LayerNorm(h, elementwise_affine=False) for _ in range(L)])
        self.gains = nn.ParameterList([nn.Parameter(torch.ones(K, 1, h)) for _ in range(L)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(K, 1, h)) for _ in range(L)])
        self.head = ELinear(K, h, o); self.K = K
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.K, -1, -1)
        for l, nm, ga, be in zip(self.layers, self.norms, self.gains, self.biases):
            x = torch.nn.functional.gelu(nm(l(x)) * ga + be)
        return self.head(x)


st = torch.load(ckpt, map_location=dev)
K = st['args']['K']
w0 = st['policy']['layers.0.w']; act_dim = st['policy']['head.w'].shape[-1]; obs_dim = w0.shape[1] - act_dim - 1
policy = EMLP(1, obs_dim + act_dim + 1, act_dim).to(dev); policy.load_state_dict(st['policy'])
qnet = EMLP(K, obs_dim + act_dim, 1).to(dev); qnet.load_state_dict(st['q'])
s = torch.randn(1, obs_dim, device=dev)


@torch.no_grad()
def step(N, rule):
    ss = s.repeat_interleave(N, 0); a = torch.randn(N, act_dim, device=dev)
    for i in range(10):
        a = a + 0.1 * policy(torch.cat([ss, a, torch.full((N, 1), i * 0.1, device=dev)], -1))[0]
    a = a.clamp(-1, 1); q = qnet(torch.cat([ss, a], -1)).view(K, N).mean(0)
    if rule == 'argmax':
        j = q.argmax()
    else:
        z = (q - q.mean()) / (q.std() + 1e-6) if N > 1 else q * 0
        j = torch.multinomial(torch.softmax(z, -1), 1)
    out = a[j].cpu()
    return out


for N in [1, 4, 16, 64, 256]:
    for rule in ['argmax', 'soft']:
        for _ in range(10):
            step(N, rule)
        torch.cuda.synchronize(); ts = []
        for _ in range(100):
            t0 = time.perf_counter(); step(N, rule); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        row = dict(model='flow policy (OGBench)', N=N, rule=rule, ms_median=1e3 * float(np.median(ts)), ms_p90=1e3 * float(np.percentile(ts, 90)),
                   device=torch.cuda.get_device_name())
        print(json.dumps(row), flush=True); open(out, 'a').write(json.dumps(row) + '\n')
