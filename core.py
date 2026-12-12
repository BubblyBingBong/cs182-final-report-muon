"""Shared code: data, model, training loop, and the optimizers (Muon, Newton-Muon, Snowball, Snowflake).

Model: bias-free MLP d_in -> 512 -> 512 -> 10 (ReLU). Batch 128, linear learning-rate decay to 0.
Notation follows the report: a weight W has shape (d_out, d_in); G is its gradient; U the Nesterov momentum of G.
All matrix methods use Nesterov momentum 0.95 and decoupled weight decay W <- (1 - lr*wd) W.

Muon:        dW = -lr * sqrt(d_out/d_in) * polar(U)
Newton-Muon (Du & Su, arXiv 2604.01472, Alg. 1): K = EMA of Z Z^T / N (K0 = 1e-3 I), and the raw gradient is
             replaced by G (K + gamma tr(K)/d_in I)^-1 before momentum; then the Muon update.
Snowball:    dW = -lr * sqrt(d_out/d_in) * polar(U Mbar^-1/2) Mbar^-1/2,   Mbar = d_in * H
Snowflake:   dW = -eps * U H^-1 / sqrt(tr(U H^-1 U^T)),   eps = lr * sqrt(d_out/d_in)
where M = EMA of E[u u^T], u = x/||x|| (M0 = I/d_in), and H = (M + gamma tr(M)/d_in I) / (1 + gamma) is the damped
second moment (trace 1). At each refresh the EMA (decay 0.95) uses the current minibatch, then the preconditioner
is recomputed. The paper refreshes every 10 steps for Snowball and Snowflake and every 32 steps for Newton-Muon.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets

torch.backends.cuda.matmul.allow_tf32 = False
DEV = "cuda"
BATCH, HIDDEN, EVAL_EVERY = 128, 512, 50


# ---------------------------------------------------------------- data
def load(name, *, device=None):
    """Return (inputs, labels) for the fixed training, validation and official test sets."""
    if name != "mnist":
        raise ValueError(name)
    if device is None:
        device = DEV
    train = datasets.MNIST("data", train=True, download=True)
    test = datasets.MNIST("data", train=False, download=True)

    def standardized_images(dataset):
        pixels = dataset.data.float() / 255
        return ((pixels - 0.1307) / 0.3081).reshape(len(pixels), -1)

    images = standardized_images(train)
    indices = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))
    validation_indices = indices[:5000]
    training_indices = indices[5000:]
    return (
        (images[training_indices].to(device), train.targets[training_indices].to(device)),
        (images[validation_indices].to(device), train.targets[validation_indices].to(device)),
        (standardized_images(test).to(device), test.targets.to(device)),
    )


class MLP(nn.Module):
    """The three weight matrices and the layer inputs used by the matrix optimizers."""

    def __init__(self, d_in):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(d_in, HIDDEN, bias=False),
            nn.Linear(HIDDEN, HIDDEN, bias=False),
            nn.Linear(HIDDEN, 10, bias=False),
        ])
        self.inputs = [None] * len(self.layers)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            self.inputs[i] = x.detach()
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


# ---------------------------------------------------------------- optimizers
@torch.no_grad()
def polar(G, steps=5):
    """Approximate polar factor U V^T of G (five reference quintics followed by one bounding cubic)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    # The reference quintic can overshoot 1. On its output range, the
    # classical cubic maps each singular value s to (3*s - s**3)/2 <= 1.
    X = 1.5 * X - 0.5 * ((X @ X.T) @ X)
    return X.T if transposed else X


def damped_inverse(K, gamma, rescale=False):
    """(K + gamma*tr(K)/n * I)^-1. rescale=True first divides the damped matrix by (1 + gamma), giving H^-1 with
    H = (K + gamma*tr(K)/n * I) / (1 + gamma), which keeps K's trace (Snowflake)."""
    n = K.size(0)
    A = K + gamma * K.trace() / n * torch.eye(n, device=K.device, dtype=K.dtype)
    if rescale:
        A = A / (1 + gamma)
    return torch.cholesky_inverse(torch.linalg.cholesky(A))


def inv_sqrt(A):
    """A^-1/2 for a symmetric positive-definite A, by eigendecomposition."""
    ev, V = torch.linalg.eigh(A)
    return (V * ev.clamp_min(1e-12).pow(-0.5)) @ V.T


def snowball_metric(M, gamma):
    """Mbar = d_in * H: the damped second moment rescaled to trace d_in (Mbar = I for isotropic inputs)."""
    d = M.size(0)
    A = M + gamma * M.trace() / d * torch.eye(d, device=M.device)
    return A * (d / A.trace())


class MatrixOpt(torch.optim.Optimizer):
    """Muon, Newton-Muon, Snowball and Snowflake for the weights of an MLP.
    model.inputs[i] must hold layer i's input for the current step (MLP.forward stores it).
    Per weight, state holds the momentum buffer "buf" and, except for Muon, the running second moment "M"
    (K for Newton-Muon) and the preconditioner "P" computed from it:
      Newton-Muon: (K + gamma tr(K)/d_in I)^-1,   Snowball: Mbar^-1/2,   Snowflake: H^-1."""
    KINDS = ("muon", "newton_muon", "snowball", "snowflake")

    def __init__(self, model, kind, lr, wd, gamma=0.2, beta=0.95, k=10, momentum=0.95, metric_dtype=None):
        assert kind in self.KINDS, kind
        self.model = model
        self.kind = kind
        self.beta = beta
        self.k = k
        self.gamma = gamma
        self.t = 0
        weights = [layer.weight for layer in model.layers]
        super().__init__(weights, dict(lr=lr, weight_decay=wd, momentum=momentum))
        for p in self.param_groups[0]["params"]:
            d_in = p.size(1)
            st = self.state[p]
            st["buf"] = torch.zeros_like(p)
            if kind == "newton_muon":
                st["M"] = 1e-3 * torch.eye(d_in, device=p.device)
            elif kind in ("snowball", "snowflake"):
                st["M"] = torch.eye(d_in, device=p.device, dtype=metric_dtype or p.dtype) / d_in
            if kind == "snowball":
                st["P"] = torch.eye(d_in, device=p.device)           # Mbar^-1/2 of the prior M = I/d_in
            elif kind != "muon":
                st["P"] = self.preconditioner(st["M"])

    def preconditioner(self, M):
        if self.kind == "newton_muon":
            return damped_inverse(M, self.gamma)
        if self.kind == "snowflake":
            return damped_inverse(M, self.gamma, rescale=True)
        return inv_sqrt(snowball_metric(M, self.gamma))

    @torch.no_grad()
    def refresh(self, i, st):
        """Update the running second moment from layer i's current minibatch inputs and recompute P."""
        Z = self.model.inputs[i].to(st["M"].dtype)
        if self.kind != "newton_muon":
            Z = Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-12)       # length-normalized inputs u
        st["M"].mul_(self.beta).add_(Z.T @ Z / len(Z), alpha=1 - self.beta)
        st["P"] = self.preconditioner(st["M"])

    @torch.no_grad()
    def step(self):
        self.t += 1
        group = self.param_groups[0]
        lr = group["lr"]
        for i, weight in enumerate(group["params"]):
            state = self.state[weight]
            G = weight.grad
            d_out, d_in = weight.shape
            eps = lr * math.sqrt(d_out / d_in)

            if self.kind != "muon" and self.t % self.k == 0:
                self.refresh(i, state)
            if self.kind == "newton_muon":
                G = G @ state["P"]  # Precondition before accumulating momentum.
            buf = state["buf"].mul_(group["momentum"]).add_(G)
            U = G.add(buf, alpha=group["momentum"])

            weight.mul_(1 - lr * group["weight_decay"])
            if self.kind == "snowflake":
                U = U.to(state["P"].dtype)
                D = U @ state["P"]
                norm_squared = (D * U).sum()  # tr(U H^-1 U^T)
                weight.add_(-D * (eps * norm_squared.clamp_min(1e-30).rsqrt()))
            elif self.kind == "snowball":
                P = state["P"]
                weight.sub_(eps * (polar(U @ P) @ P))
            else:
                weight.add_(polar(U) * (-eps))


# ---------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, X, Y):
    out = torch.cat([model(X[i:i + 5000]) for i in range(0, len(X), 5000)])
    return F.cross_entropy(out, Y).item(), (out.argmax(1) == Y).float().mean().item()


def train(kind, cfg, data, epochs, seed=0, callback=None, make_opt=None, *, lr_schedule="linear"):
    """Train an MLP with optimizer `kind` ("adamw" or one of MatrixOpt.KINDS) and cfg = dict(lr, wd[, gamma]).
    callback(step, total, model, opt) is called right after opt.step(), before the learning-rate scheduler advances.
    make_opt(model) -> optimizer overrides the built-in construction (used by the oracle variants).
    lr_schedule="constant" keeps the configured learning rate for every update."""
    if lr_schedule not in ("linear", "constant"):
        raise ValueError(f"Unknown learning-rate schedule: {lr_schedule}")
    (Xtr, Ytr), (Xva, Yva), _ = data
    torch.manual_seed(seed)
    model = MLP(Xtr.size(1)).to(DEV)
    if make_opt is not None:
        opt = make_opt(model)
    elif kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    else:
        gamma = cfg.get("gamma", 0.2)
        # With no damping, the decaying prior may be the only curvature in some directions.
        metric_dtype = torch.float64 if kind == "snowflake" and gamma == 0 else None
        opt = MatrixOpt(model, kind, cfg["lr"], cfg["wd"], gamma=gamma, k=cfg.get("k", 10), metric_dtype=metric_dtype)
    batches_per_epoch = len(Xtr) // BATCH
    total = epochs * batches_per_epoch
    if lr_schedule == "linear":
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / total)
    else:
        schedule = None
    history = dict(step=[], train_loss=[], eval_step=[], val_loss=[], val_acc=[])
    step = 0
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEV)
        for b in range(batches_per_epoch):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if callback is not None:
                callback(step, total, model, opt)
            if schedule is not None:
                schedule.step()
            history["step"].append(step)
            history["train_loss"].append(loss.item())
            if step % EVAL_EVERY == 0 or step == total:
                val_loss, val_acc = evaluate(model, Xva, Yva)
                history["eval_step"].append(step)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                if not math.isfinite(val_loss):
                    return model, history
    return model, history


def cfg_str(c):
    return ", ".join(f"{k}={v:g}" for k, v in c.items())
