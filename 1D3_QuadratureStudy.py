"""
1D3_QuadratureStudy.py
======================
Reviewer Comment 4 (CiCP revision): effect of the Gaussian quadrature in Eq. (28).

Trains Case 1 (1D Bolza problem) three times with identical network, seed,
optimizer and epochs. Only the estimator of the Gaussian integral changes:

  grid_unnorm : uniform grid on [-2,2], weights exp(-xi^2/2)     (original, Eq. 28)
  grid_norm   : same grid, weights exp(-xi^2/2) / mean(exp(-xi^2/2))  (normalized)
  mc          : xi ~ N(0,1), redrawn every epoch, equal weights   (Monte Carlo)

The model, the initialization and the loss structure are the same as in
1D3Final.py. All variants use ReduceLROnPlateau with patience 50 by default.
(1D3Final.py used patience 5. With patience 5 the normalized variant stalls:
the learning rate drops to 1e-8 before the network leaves the initial state
dF/dxi ~ 0, which is a critical point of the double-well energy. Use
--patience 5 to reproduce the original scheduler.) The loss is vectorized (a cumulative sum replaces the double loop),
and --selftest checks it against the original loop implementation.

After training, every variant is evaluated with samples from the FULL standard
Gaussian, including the tails outside [-2,2]:
  energy       E_g[((dF/dxi)^2 - 1)^2]                averaged over x
  bary_abs     |E_g[dF/dxi]|                          averaged over x
  frac_pos     P(dF/dxi > 0)                          averaged over x (target 0.5)
  W2sq_target  W2^2(nu_x, 1/2 delta_-1 + 1/2 delta_1)  averaged over x (1D quantile formula)
  dist2_wells  E_g[dist(dF/dxi, {-1,1})^2]            averaged over x (cf. corrected Eq. 25')
  dist2_tails  same as dist2_wells, restricted to |xi| > 2 (extrapolation region)
  u_max        max_x |u(x)|, u from the normalized barycenter

Usage
-----
  python 1D3_QuadratureStudy.py                    # all three variants, 2000 epochs
  python 1D3_QuadratureStudy.py --variant mc       # a single variant
  python 1D3_QuadratureStudy.py --compare          # comparison figure from saved .mat files
  python 1D3_QuadratureStudy.py --selftest         # check vectorized loss == original loop

Outputs (working directory)
---------------------------
  quad_<variant>_data.mat      loss histories, dF/dxi at x=0.5 on xi in [-4,4],
                               10k histogram samples at x=0.5, metrics
  quadrature_summary.csv       one row per variant (for Table R1 in the response letter)
  quad_<variant>_loss.png, quad_compare.pdf/.png
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat, savemat

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VARIANTS = ["grid_unnorm", "grid_norm", "mc"]
LABELS = {"grid_unnorm": "grid, unnormalized (original)",
          "grid_norm": "grid, normalized",
          "mc": r"Monte Carlo, $\xi\sim\mathcal{N}(0,1)$"}


# --------------------------------------------------------------------------
# Reproducibility (same as 1D3Final.py)
# --------------------------------------------------------------------------
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------
# Network (same as 1D3Final.py)
# --------------------------------------------------------------------------
class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, out_channels)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(out_channels, out_channels)
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Linear(in_channels, out_channels)

    def forward(self, x):
        out = self.fc1(x)
        out = self.activation(out)
        out = self.fc2(out)
        out = self.activation(out)
        out += self.shortcut(x)
        return out


class PINN(nn.Module):
    def __init__(self, hidden_size=25):
        super().__init__()
        self.input_layer = nn.Linear(2, hidden_size)
        self.resnet_blocks = nn.Sequential(*[ResNetBlock(hidden_size, hidden_size) for _ in range(4)])
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        return self.output_layer(self.resnet_blocks(self.input_layer(x)))


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def dF_dxi(model, X, Z):
    """X, Z: (N, M) tensors; Z must require grad. Returns dF/dxi, shape (N, M)."""
    inputs = torch.stack([X, Z], dim=-1).view(-1, 2)
    F = model(inputs).view(X.shape)
    return torch.autograd.grad(F.sum(), Z, create_graph=True)[0]


def loss_vectorized(dF, w, lam):
    """Same structure as loss_function() in 1D3Final.py.
    dF: (N, M); w: weights broadcastable to (N, M)."""
    N, M = dF.shape
    t1 = ((((dF ** 2 - 1) ** 2) * w).sum(dim=1) / M).mean()   # energy term
    s = (dF * w).sum(dim=1)                                    # (N,)
    cum_excl = torch.cumsum(s, dim=0) - s                       # sum_{j<i}, as range(i) in the original
    t2 = ((cum_excl / (N * M)) ** 2).mean()                     # u^2 term
    t3 = (s.sum() / (N * M)) ** 2                               # u(1)=0 term
    return t1 + t2 + lam * t3, t1, t2, t3


def loss_original_loop(dF, z_row, lam):
    """Verbatim logic of 1D3Final.py (used only by --selftest)."""
    N, M = dF.shape
    term1C = term2C = term3C = 0
    for i in range(N):
        term1C += ((dF[i, :] ** 2 - 1) ** 2 * torch.exp(-(z_row ** 2) / 2)).sum() / M
        term2 = 0
        for j in range(i):
            term2 += (dF[j, :] * torch.exp(-(z_row ** 2) / 2)).sum()
        term2C += (term2 / (N * M)) ** 2
        term3C += (dF[i, :] * torch.exp(-(z_row ** 2) / 2)).sum()
    term1C, term2C = term1C / N, term2C / N
    term3C = (term3C / (N * M)) ** 2
    return term1C + term2C + lam * term3C


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(variant, epochs, seed, N, M, lam, lr, patience_grid, patience_mc, ema, verbose=True):
    set_seed(seed)
    model = PINN().to(DEVICE)
    model.apply(init_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    patience = patience_mc if variant == "mc" else patience_grid
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=patience)

    x = torch.linspace(0, 1, N, device=DEVICE)
    if variant in ("grid_unnorm", "grid_norm"):
        z = torch.linspace(-2, 2, M, device=DEVICE)
        X, Z = torch.meshgrid(x, z, indexing="ij")
        Z = Z.clone().requires_grad_(True)
        w = torch.exp(-z ** 2 / 2)
        if variant == "grid_norm":
            w = w / w.mean()
        w = w.view(1, M)
    else:
        X = x.view(N, 1).expand(N, M)
        w = torch.ones(1, M, device=DEVICE)

    hist = {"loss": [], "t1": [], "t2": [], "t3": [], "lr": []}
    smooth = None
    t0 = time.time()
    for epoch in range(epochs):
        optimizer.zero_grad()
        if variant == "mc":
            Z = torch.randn(N, M, device=DEVICE).requires_grad_(True)  # fresh samples every epoch
        dF = dF_dxi(model, X, Z)
        loss, t1, t2, t3 = loss_vectorized(dF, w, lam)
        loss.backward()
        optimizer.step()

        L = loss.item()
        if variant == "mc":  # the MC loss is noisy; the scheduler sees an exponential moving average
            smooth = L if smooth is None else ema * smooth + (1 - ema) * L
            scheduler.step(smooth)
        else:                # deterministic loss: identical to 1D3Final.py
            scheduler.step(L)

        hist["loss"].append(L); hist["t1"].append(t1.item()); hist["t2"].append(t2.item())
        hist["t3"].append(t3.item()); hist["lr"].append(optimizer.param_groups[0]["lr"])
        if verbose and epoch % 100 == 0:
            print(f"[{variant}] epoch {epoch:5d}  loss {L:.4e}  lr {hist['lr'][-1]:.1e}  ({time.time()-t0:.0f}s)", flush=True)
    return model, {k: np.array(v) for k, v in hist.items()}


# --------------------------------------------------------------------------
# Evaluation against the full Gaussian
# --------------------------------------------------------------------------
def grad_at(model, xval, xi):
    """dF/dxi at a single x for a 1D numpy array of xi values (in chunks)."""
    out = []
    for chunk in np.array_split(xi, max(1, len(xi) // 200000)):
        z = torch.tensor(chunk, dtype=torch.float32, device=DEVICE).view(-1, 1).requires_grad_(True)
        xx = torch.full_like(z, float(xval))
        F = model(torch.cat([xx, z], dim=1))
        g = torch.autograd.grad(F.sum(), z)[0]
        out.append(g.detach().cpu().numpy().ravel())
    return np.concatenate(out)


def w2sq_to_target(s):
    """W2^2 between the empirical measure of s and 1/2 delta_-1 + 1/2 delta_1 (1D quantile coupling)."""
    s = np.sort(s)
    n = len(s)
    p = (np.arange(n) + 0.5) / n
    q = np.where(p < 0.5, -1.0, 1.0)
    return float(np.mean((s - q) ** 2))


def evaluate(model, n_x, n_samples, seed):
    rng = np.random.default_rng(seed + 12345)
    xs = np.linspace(0, 1, n_x)
    rec = {k: [] for k in ["energy", "bary", "frac_pos", "W2sq", "dist2", "dist2_tails"]}
    for xv in xs:
        xi = rng.standard_normal(n_samples)
        g = grad_at(model, xv, xi)
        d2 = (np.abs(g) - 1.0) ** 2
        tails = np.abs(xi) > 2
        rec["energy"].append(np.mean((g ** 2 - 1) ** 2))
        rec["bary"].append(np.mean(g))
        rec["frac_pos"].append(np.mean(g > 0))
        rec["W2sq"].append(w2sq_to_target(g))
        rec["dist2"].append(np.mean(d2))
        rec["dist2_tails"].append(np.mean(d2[tails]) if tails.any() else np.nan)
    rec = {k: np.array(v) for k, v in rec.items()}
    # u(x) = int_0^x barycenter (trapezoid rule)
    u = np.concatenate([[0.0], np.cumsum(0.5 * (rec["bary"][1:] + rec["bary"][:-1]) * np.diff(xs))])
    metrics = {
        "energy": float(rec["energy"].mean()),
        "bary_abs": float(np.abs(rec["bary"]).mean()),
        "frac_pos": float(rec["frac_pos"].mean()),
        "frac_pos_min": float(rec["frac_pos"].min()),
        "frac_pos_max": float(rec["frac_pos"].max()),
        "W2sq_target": float(rec["W2sq"].mean()),
        "dist2_wells": float(rec["dist2"].mean()),
        "dist2_tails": float(np.nanmean(rec["dist2_tails"])),
        "u_max": float(np.abs(u).max()),
    }
    return metrics, xs, rec, u


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_loss(variant, hist):
    plt.figure(figsize=(3.5, 2.2))
    plt.plot(hist["loss"], label="Total", color="blue")
    plt.plot(hist["t1"], label="Energy", color="red")
    plt.plot(hist["t2"] + hist["t3"], label="BC + $u^2$", color="green")
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(fontsize=7)
    plt.title(LABELS[variant], fontsize=8)
    plt.tight_layout(); plt.savefig(f"quad_{variant}_loss.png", dpi=200); plt.close()


def compare_plot():
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    colors = {"grid_unnorm": "tab:blue", "grid_norm": "tab:orange", "mc": "tab:green"}
    styles = {"grid_unnorm": "-", "grid_norm": "--", "mc": ":"}
    found = False
    for v in VARIANTS:
        f = f"quad_{v}_data.mat"
        if not os.path.exists(f):
            continue
        found = True
        d = loadmat(f)
        ax[0].plot(d["xi_line"].ravel(), d["dFdxi_line"].ravel(), color=colors[v], ls=styles[v],
                   label=LABELS[v], lw=1.4)
        ax[1].hist(d["hist_samples"].ravel(), bins=40, range=(-1.6, 1.6), density=True,
                   histtype="step", color=colors[v], ls=styles[v], lw=1.4)
    if not found:
        print("No quad_*_data.mat files found; run the training first.")
        return
    ax[0].axvspan(-4, -2, color="grey", alpha=0.15, lw=0)
    ax[0].axvspan(2, 4, color="grey", alpha=0.15, lw=0)
    ax[0].set_xlim(-4, 4)
    ax[0].set_xlabel(r"$\xi$"); ax[0].set_ylabel(r"$\partial F/\partial\xi$ at $x=0.5$")
    ax[1].set_xlabel(r"$\partial F/\partial\xi$ at $x=0.5$, $\xi\sim\mathcal{N}(0,1)$"); ax[1].set_ylabel("Density")
    # one shared legend above both panels, so it covers no data
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig("quad_compare.pdf"); fig.savefig("quad_compare.png", dpi=200)
    plt.close(fig)
    print("Saved quad_compare.pdf / .png  (shaded: |xi|>2, outside the training interval of the grid variants)")


# --------------------------------------------------------------------------
# Self-test: vectorized loss == original double loop
# --------------------------------------------------------------------------
def selftest():
    set_seed(0)
    model = PINN().to(DEVICE); model.apply(init_weights)
    N, M = 17, 13
    x = torch.linspace(0, 1, N, device=DEVICE)
    z = torch.linspace(-2, 2, M, device=DEVICE)
    X, Z = torch.meshgrid(x, z, indexing="ij")
    Z = Z.clone().requires_grad_(True)
    dF = dF_dxi(model, X, Z)
    w = torch.exp(-z ** 2 / 2).view(1, M)
    a = loss_vectorized(dF, w, 10.0)[0].item()
    b = loss_original_loop(dF, z, 10.0).item()
    print(f"vectorized loss = {a:.10e}\noriginal loop   = {b:.10e}\nrel. diff       = {abs(a-b)/abs(b):.2e}")
    assert abs(a - b) / abs(b) < 1e-5, "Mismatch between vectorized and original loss!"
    print("Self-test passed.")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", choices=VARIANTS + ["all"])
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20)          # seed of the original Case 1 run
    ap.add_argument("--N", type=int, default=201)            # x-grid
    ap.add_argument("--M", type=int, default=201)            # xi grid points / MC samples per x
    ap.add_argument("--lam", type=float, default=10.0)       # weightvalue in 1D3Final.py
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=50)      # ReduceLROnPlateau, grid variants (original 1D3Final.py: 5)
    ap.add_argument("--patience_mc", type=int, default=50)   # MC variant (noisy loss)
    ap.add_argument("--ema", type=float, default=0.9)        # EMA of the MC loss seen by the scheduler
    ap.add_argument("--eval_nx", type=int, default=101)
    ap.add_argument("--eval_samples", type=int, default=100000)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    print(f"Device: {DEVICE}")
    if args.selftest:
        selftest(); return
    if args.compare:
        compare_plot(); return

    variants = VARIANTS if args.variant == "all" else [args.variant]
    rows = []
    for v in variants:
        model, hist = train(v, args.epochs, args.seed, args.N, args.M, args.lam, args.lr,
                            args.patience, args.patience_mc, args.ema)
        model.eval()
        metrics, xs, rec, u = evaluate(model, args.eval_nx, args.eval_samples, args.seed)
        metrics["final_loss"] = float(hist["loss"][-1])
        print(f"[{v}] " + ", ".join(f"{k}={val:.4g}" for k, val in metrics.items()), flush=True)

        xi_line = np.linspace(-4, 4, 801)
        dline = grad_at(model, 0.5, xi_line)
        hs = grad_at(model, 0.5, np.random.default_rng(args.seed).standard_normal(10000))
        savemat(f"quad_{v}_data.mat", {
            "variant": v, "loss_history": hist["loss"], "term1_history": hist["t1"],
            "term2_history": hist["t2"], "term3_history": hist["t3"], "lr_history": hist["lr"],
            "xi_line": xi_line, "dFdxi_line": dline, "hist_samples": hs,
            "x_eval": xs, "energy_x": rec["energy"], "bary_x": rec["bary"], "frac_pos_x": rec["frac_pos"],
            "W2sq_x": rec["W2sq"], "dist2_x": rec["dist2"], "u_eval": u,
            **{f"metric_{k}": val for k, val in metrics.items()},
            "settings": str(vars(args)),
        })
        torch.save(model.state_dict(), f"quad_{v}_model.pth")
        plot_loss(v, hist)
        rows.append({"variant": v, **metrics})

    keys = ["variant", "final_loss", "energy", "bary_abs", "frac_pos", "frac_pos_min", "frac_pos_max",
            "W2sq_target", "dist2_wells", "dist2_tails", "u_max"]
    exists = os.path.exists("quadrature_summary.csv")
    with open("quadrature_summary.csv", "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if not exists:
            wr.writeheader()
        wr.writerows(rows)
    print("Appended results to quadrature_summary.csv")
    compare_plot()


if __name__ == "__main__":
    main()
