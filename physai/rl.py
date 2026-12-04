"""PPO and SAC from scratch in PyTorch, with experiment tracking (TensorBoard + JSONL + config) and a
deployable policy module (observation normalisation baked in, so the ONNX graph is self-contained)."""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter


def mlp(i, o, h=(128, 128), act=nn.ELU):
    layers, d = [], i
    for w in h:
        layers += [nn.Linear(d, w), act()]
        d = w
    return nn.Sequential(*layers, nn.Linear(d, o))


class RunningNorm:
    def __init__(self, n):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), len(x)
        delta, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


class Logger:
    def __init__(self, run_dir, cfg):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
        self.tb, self.f, self.t0 = SummaryWriter(str(self.dir)), open(self.dir / "metrics.jsonl", "a"), time.time()

    def log(self, step, **kv):
        for k, v in kv.items():
            self.tb.add_scalar(k, v, step)
        self.f.write(json.dumps(dict(step=step, wall=round(time.time() - self.t0, 1), **kv)) + "\n")
        self.f.flush()
        print(f"[{step:>8}] " + " ".join(f"{k}={v:.3f}" for k, v in kv.items()), flush=True)


class EpisodeStats:
    def __init__(self, n):
        self.ret, self.len, self.done = np.zeros(n), np.zeros(n), deque(maxlen=20)

    def add(self, r, ended):
        self.ret += r
        self.len += 1
        for k in np.where(ended)[0]:
            self.done.append(self.ret[k])
            self.ret[k] = self.len[k] = 0

    def mean(self):
        return float(np.mean(self.done)) if self.done else float("nan")


# ====================================================================== PPO
def train_ppo(make_env, run_dir, cfg):
    c = dict(total=1_000_000, n_envs=8, n_steps=256, epochs=8, minibatch=1024, gamma=0.99, lam=0.95, clip=0.2,
             lr=3e-4, ent=0.0, vf=0.5, max_grad=0.5, seed=0, device="cpu")
    c.update(cfg)
    torch.manual_seed(c["seed"])
    envs = [make_env(c["seed"] + k) for k in range(c["n_envs"])]
    obs = np.stack([e.reset(seed=c["seed"] + k)[0] for k, e in enumerate(envs)])
    od, ad, N, T = obs.shape[1], envs[0].action_space.shape[0], c["n_envs"], c["n_steps"]
    dev = torch.device(c["device"])
    pi, vf = mlp(od, ad).to(dev), mlp(od, 1).to(dev)
    log_std = nn.Parameter(torch.full((ad,), -0.5, device=dev))
    params = list(pi.parameters()) + list(vf.parameters()) + [log_std]
    opt = torch.optim.Adam(params, c["lr"])
    norm, stats, log = RunningNorm(od), EpisodeStats(N), Logger(run_dir, dict(algo="ppo", **c))
    iters = int(c["total"] // (N * T))
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    for it in range(iters):
        for g in opt.param_groups:
            g["lr"] = c["lr"] * (1 - it / iters)
        B = {k: np.zeros((T, N) + s, np.float32) for k, s in
             dict(o=(od,), a=(ad,), logp=(), r=(), done=(), v=()).items()}
        t0 = time.time()
        for s in range(T):
            norm.update(obs)
            o = norm(obs)
            with torch.no_grad():
                dist = Normal(pi(t(o)), log_std.exp())
                a = dist.sample()
                B["logp"][s] = dist.log_prob(a).sum(-1).cpu().numpy()
                B["v"][s] = vf(t(o))[:, 0].cpu().numpy()
            a = a.cpu().numpy()
            B["o"][s], B["a"][s] = o, a
            for k, e in enumerate(envs):
                o2, r, term, trunc, _ = e.step(a[k])
                if trunc and not term:   # bootstrap through time-limit truncation
                    with torch.no_grad():
                        r += c["gamma"] * float(vf(t(norm(o2[None])))[0, 0])
                if term or trunc:
                    o2 = e.reset()[0]
                obs[k], B["r"][s, k], B["done"][s, k] = o2, r, term or trunc
            stats.add(B["r"][s], B["done"][s].astype(bool))
        with torch.no_grad():
            nv = vf(t(norm(obs)))[:, 0].cpu().numpy()
        adv, last = np.zeros((T, N), np.float32), 0
        for s in reversed(range(T)):     # GAE(lambda)
            nxt = nv if s == T - 1 else B["v"][s + 1]
            delta = B["r"][s] + c["gamma"] * nxt * (1 - B["done"][s]) - B["v"][s]
            last = delta + c["gamma"] * c["lam"] * (1 - B["done"][s]) * last
            adv[s] = last
        ret = adv + B["v"]
        o, a, lp, ad_, rt = (t(x.reshape(T * N, *x.shape[2:])) for x in (B["o"], B["a"], B["logp"], adv, ret))
        ad_ = (ad_ - ad_.mean()) / (ad_.std() + 1e-8)
        for _ in range(c["epochs"]):
            for idx in torch.randperm(T * N, device=dev).split(c["minibatch"]):
                dist = Normal(pi(o[idx]), log_std.exp())
                ratio = (dist.log_prob(a[idx]).sum(-1) - lp[idx]).exp()
                pg = -torch.min(ratio * ad_[idx], ratio.clamp(1 - c["clip"], 1 + c["clip"]) * ad_[idx]).mean()
                vl = ((vf(o[idx])[:, 0] - rt[idx]) ** 2).mean()
                loss = pg + c["vf"] * vl - c["ent"] * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, c["max_grad"])
                opt.step()
        step = (it + 1) * N * T
        log.log(step, ep_return=stats.mean(), pg_loss=pg.item(), v_loss=vl.item(),
                std=log_std.exp().mean().item(), fps=N * T / (time.time() - t0))
        if (it + 1) % 10 == 0 or it == iters - 1:
            save(run_dir, "ppo", pi, od, ad, norm.mean, np.sqrt(norm.var + 1e-8))
    return run_dir


# ====================================================================== SAC
def train_sac(make_env, run_dir, cfg):
    c = dict(total=100_000, start=5000, batch=256, lr=3e-4, gamma=0.99, tau=0.005, buffer=1_000_000, seed=0,
             device="cpu", n_envs=4, utd=1.0)
    c.update(cfg)
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    envs = [make_env(c["seed"] + k) for k in range(c["n_envs"])]
    obs = np.stack([e.reset(seed=c["seed"] + k)[0] for k, e in enumerate(envs)])
    od, ad, N = obs.shape[1], envs[0].action_space.shape[0], c["n_envs"]
    dev = torch.device(c["device"])
    actor = mlp(od, 2 * ad).to(dev)
    q1, q2 = mlp(od + ad, 1).to(dev), mlp(od + ad, 1).to(dev)
    q1t, q2t = mlp(od + ad, 1).to(dev), mlp(od + ad, 1).to(dev)
    q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
    log_alpha = torch.zeros(1, requires_grad=True, device=dev)
    opt_pi = torch.optim.Adam(actor.parameters(), c["lr"])
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), c["lr"])
    opt_a = torch.optim.Adam([log_alpha], c["lr"])
    size = int(min(c["buffer"], c["total"]))
    buf = {k: np.zeros((size, d), np.float32) for k, d in dict(o=od, a=ad, r=1, o2=od, d=1).items()}
    ptr, full = 0, False
    stats, log = EpisodeStats(N), Logger(run_dir, dict(algo="sac", **c))

    def sample_action(o):
        mu, ls = actor(o).chunk(2, -1)
        dist = Normal(mu, ls.clamp(-5, 2).exp())
        u = dist.rsample()
        a = torch.tanh(u)
        return a, (dist.log_prob(u) - torch.log(1 - a ** 2 + 1e-6)).sum(-1, keepdim=True)

    step, t0 = 0, time.time()
    while step < c["total"]:
        if step < c["start"]:
            a = rng.uniform(-1, 1, (N, ad))
        else:
            with torch.no_grad():
                a = sample_action(torch.as_tensor(obs, device=dev))[0].cpu().numpy()
        for k, e in enumerate(envs):
            o2, r, term, trunc, _ = e.step(a[k])
            for key, val in dict(o=obs[k], a=a[k], r=r, o2=o2, d=float(term)).items():
                buf[key][ptr] = val
            ptr = (ptr + 1) % size
            full |= ptr == 0
            stats.ret[k] += r
            if term or trunc:
                stats.done.append(stats.ret[k])
                stats.ret[k] = 0
            obs[k] = e.reset()[0] if term or trunc else o2
        step += N
        if step < c["start"]:
            continue
        for _ in range(max(1, int(N * c["utd"]))):     # update-to-data ratio
            idx = rng.integers(0, size if full else ptr, c["batch"])
            o, a_, r, o2, d = (torch.as_tensor(buf[k][idx], device=dev) for k in ("o", "a", "r", "o2", "d"))
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                a2, lp2 = sample_action(o2)
                x2 = torch.cat([o2, a2], -1)
                y = r + c["gamma"] * (1 - d) * (torch.min(q1t(x2), q2t(x2)) - alpha * lp2)
            x = torch.cat([o, a_], -1)
            lq = ((q1(x) - y) ** 2).mean() + ((q2(x) - y) ** 2).mean()
            opt_q.zero_grad(); lq.backward(); opt_q.step()
            an, lp = sample_action(o)
            xn = torch.cat([o, an], -1)
            lpi = (alpha * lp - torch.min(q1(xn), q2(xn))).mean()
            opt_pi.zero_grad(); lpi.backward(); opt_pi.step()
            la = -(log_alpha * (lp.detach() - ad).mean())     # target entropy = -|A|
            opt_a.zero_grad(); la.backward(); opt_a.step()
            with torch.no_grad():
                for net, tgt in ((q1, q1t), (q2, q2t)):
                    for p, pt in zip(net.parameters(), tgt.parameters()):
                        pt.mul_(1 - c["tau"]).add_(c["tau"] * p)
        if step % 2000 < N:
            log.log(step, ep_return=stats.mean(), q_loss=lq.item(), pi_loss=lpi.item(), alpha=alpha.item(),
                    sps=step / (time.time() - t0))
        if step % 10000 < N or step >= c["total"]:
            save(run_dir, "sac", actor, od, ad, np.zeros(od), np.ones(od))
    return run_dir


# ====================================================================== deployable policy
def save(run_dir, algo, net, od, ad, mean, std):
    torch.save(dict(algo=algo, od=od, ad=ad, net={k: v.cpu() for k, v in net.state_dict().items()},
                    mean=np.asarray(mean, np.float32), std=np.asarray(std, np.float32)), Path(run_dir) / "policy.pt")


class DeployPolicy(nn.Module):
    """obs -> action in [-1, 1], deterministic. This is what gets exported to ONNX / TensorRT."""

    def __init__(self, ckpt):
        super().__init__()
        ck = torch.load(ckpt, map_location="cpu", weights_only=False) if isinstance(ckpt, (str, Path)) else ckpt
        self.sac, self.ad = ck["algo"] == "sac", ck["ad"]
        self.net = mlp(ck["od"], 2 * ck["ad"]) if self.sac else mlp(ck["od"], ck["ad"])
        self.net.load_state_dict(ck["net"])
        self.register_buffer("mean", torch.as_tensor(ck["mean"]))
        self.register_buffer("std", torch.as_tensor(ck["std"]))
        self.eval()

    def forward(self, obs):
        y = self.net(torch.clamp((obs - self.mean) / self.std, -10, 10))
        return torch.tanh(y[..., :self.ad]) if self.sac else torch.clamp(y, -1, 1)

    def act(self, obs):
        with torch.no_grad():
            return self(torch.as_tensor(obs, dtype=torch.float32)).numpy()
