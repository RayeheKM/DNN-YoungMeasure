"""
1D3_Robustness.py
=================
Robustness evaluation of the PINN (h=25) across 3 random seeds.
Seeds: 20 (original), 42, 99.
Each run: 2000 epochs, identical hyperparameters to 1D3Final.py.

Outputs:
  review_robust_loss_curves.png
  review_robust_boxplots.png
  review_robust_data.mat
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib; matplotlib.use('Agg')

import torch, torch.nn as nn, torch.optim as optim
import numpy as np, matplotlib.pyplot as plt
from scipy.io import savemat
import random

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')

# ─── seed ────────────────────────────────────────────────────────────────────
def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ─── model (verbatim from 1D3Final.py) ───────────────────────────────────────
class ResNetBlock(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.fc1 = nn.Linear(ic, oc); self.act = nn.GELU()
        self.fc2 = nn.Linear(oc, oc)
        self.shortcut = nn.Linear(ic, oc) if ic != oc else nn.Sequential()
    def forward(self, x):
        return self.act(self.fc2(self.act(self.fc1(x)))) + self.shortcut(x)

class PINN(nn.Module):
    def __init__(self, hidden_size=25):
        super().__init__()
        self.input_layer   = nn.Linear(2, hidden_size)
        self.resnet_blocks = nn.Sequential(
            ResNetBlock(hidden_size, hidden_size),
            ResNetBlock(hidden_size, hidden_size),
            ResNetBlock(hidden_size, hidden_size),
            ResNetBlock(hidden_size, hidden_size),
        )
        self.output_layer  = nn.Linear(hidden_size, 1)
    def forward(self, x):
        return self.output_layer(self.resnet_blocks(self.input_layer(x)))

# ─── loss (verbatim from 1D3Final.py) ────────────────────────────────────────
def loss_function(x, z, F):
    weightvalue = 10
    N, M = x.shape[0], z.shape[1]
    dF_dz = torch.autograd.grad(F.sum(), z, create_graph=True)[0]
    t1 = t2 = t3 = 0
    for i in range(N):
        t1 += ((dF_dz[i,:]**2 - 1)**2 * torch.exp(-(z[0,:]**2)/2)).sum() / M
        s = sum((dF_dz[j,:] * torch.exp(-(z[0,:]**2)/2)).sum() for j in range(i))
        t2 += (s / (N * M))**2
        t3 += (dF_dz[i,:] * torch.exp(-(z[0,:]**2)/2)).sum()
    t1 /= N; t2 /= N; t3 = (t3 / (N * M))**2
    return t1 + t2 + weightvalue * t3, t1.item(), t2.item(), t3.item()

# ─── train one run ───────────────────────────────────────────────────────────
def train_model(seed, epochs=2000):
    set_seed(seed)
    model = PINN(hidden_size=25).to(DEVICE)
    def init_w(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: nn.init.zeros_(m.bias)
    model.apply(init_w)

    opt = optim.Adam(model.parameters(), lr=0.001)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=5)

    x1 = torch.linspace(0, 1, 201).to(DEVICE)
    z1 = torch.linspace(-2, 2, 201).to(DEVICE); z1.requires_grad_(True)
    X, Z = torch.meshgrid(x1, z1, indexing='ij')

    loss_hist = []
    for ep in range(epochs):
        opt.zero_grad()
        F = model(torch.stack([X, Z], dim=-1).view(-1, 2)).view(X.shape)
        loss, t1, t2, t3 = loss_function(X, Z, F)
        loss_hist.append(loss.item())
        loss.backward(); opt.step(); sch.step(loss)
        if ep % 200 == 0:
            print(f'  [seed={seed}] ep={ep:4d}  loss={loss.item():.4e}  '
                  f'lr={opt.param_groups[0]["lr"]:.2e}')
    return model, loss_hist, x1, z1

# ─── compute dF/dz on grid ───────────────────────────────────────────────────
def get_dFdz(model, x1, z1):
    model.eval()
    X, Z0 = torch.meshgrid(x1.detach().to(DEVICE),
                            z1.detach().to(DEVICE), indexing='ij')
    Z2 = Z0.detach().requires_grad_(True)
    with torch.enable_grad():
        F = model(torch.stack([X.detach(), Z2], dim=-1).view(-1, 2)).view(*X.shape)
        dF = torch.autograd.grad(F.sum(), Z2, create_graph=False)[0]
    return z1.detach().cpu().numpy(), F.detach().cpu().numpy(), dF.detach().cpu().numpy()

# ─── main ────────────────────────────────────────────────────────────────────
SEEDS  = [20, 76, 203]
EPOCHS = 2000

final_losses, e_errs, bc_errs, all_curves = [], [], [], []

for s in SEEDS:
    print(f'\n{"="*60}\nSeed = {s}\n{"="*60}')
    model, lh, x1, z1 = train_model(seed=s, epochs=EPOCHS)
    final_losses.append(lh[-1])
    all_curves.append(lh)

    z_np, _, dF_np = get_dFdz(model, x1, z1)
    w = np.exp(-z_np**2 / 2)

    # energy error: |∫(∂F/∂z)² w dz − 1| per x-row; exact push-forward → 1
    ee = np.abs(np.trapezoid(dF_np**2 * w, z_np, axis=1) - 1.0)
    # BC error:    |∫(∂F/∂z) w dz|       per x-row; exact → 0
    be = np.abs(np.trapezoid(dF_np    * w, z_np, axis=1))

    e_errs.append(ee.mean()); bc_errs.append(be.mean())
    print(f'  final_loss={lh[-1]:.4e}  '
          f'energy_err={ee.mean():.4e}  bc_err={be.mean():.4e}')

    # save per-seed weights in case you need them
    torch.save(model.state_dict(), f'model_robust_seed{s}.pth')

final_losses = np.array(final_losses)
e_errs       = np.array(e_errs)
bc_errs      = np.array(bc_errs)
curves       = np.array(all_curves)
ep_axis      = np.arange(EPOCHS)
mean_c       = curves.mean(0)
std_c        = curves.std(0)

# ─── plot 1: loss curves ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 3.5))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
for i, (c, s) in enumerate(zip(all_curves, SEEDS)):
    ax.semilogy(ep_axis, c, color=colors[i], lw=1.5, alpha=0.8,
                label=f'seed = {s}')
ax.semilogy(ep_axis, mean_c, color='black', lw=2.2, ls='--', label='Mean')
# clip lower bound so log-scale band stays visible
lower = np.maximum(mean_c - std_c, mean_c * 0.05)
upper = mean_c + std_c
ax.fill_between(ep_axis, lower, upper, alpha=0.15, color='black',
                label=r'$\pm$1 std')
ax.set_xlabel('Epoch', fontsize=10)
ax.set_ylabel('Total Loss', fontsize=10)
ax.set_title(f'Robustness – {len(SEEDS)} Seeds  (h=25, {EPOCHS} epochs)', fontsize=10)
ax.legend(fontsize=8); ax.grid(True, which='both', ls='--', alpha=0.35)
plt.tight_layout()
plt.savefig('review_robust_loss_curves.png', dpi=150); plt.close()
print('\nSaved: review_robust_loss_curves.png')

# ─── plot 2: boxplots ────────────────────────────────────────────────────────
fig2, axes = plt.subplots(1, 3, figsize=(9, 3.5))
metrics = [final_losses, e_errs, bc_errs]
titles  = ['Final Loss',
           r'Energy Error  $|\int(\partial_z F)^2 w\,dz - 1|$',
           r'BC Error  $|\int\partial_z F\,w\,dz|$']
bcolors = ['#c0392b', '#2980b9', '#27ae60']

for ax, data, ttl, col in zip(axes, metrics, titles, bcolors):
    ax.boxplot(data, patch_artist=True,
               boxprops=dict(facecolor=col, alpha=0.4),
               medianprops=dict(color='black', lw=2),
               whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2))
    jitter = np.random.uniform(-0.04, 0.04, len(data))
    ax.scatter(np.ones(len(data)) + jitter, data,
               color=col, zorder=5, s=55, edgecolors='k', lw=0.7)
    for j, (jit, val, s) in enumerate(zip(jitter, data, SEEDS)):
        ax.annotate(f's={s}', xy=(1+jit, val),
                    xytext=(6, 0), textcoords='offset points', fontsize=7)
    ax.set_yscale('log'); ax.set_title(ttl, fontsize=8)
    ax.set_xticks([]); ax.grid(True, which='both', ls='--', alpha=0.4)

fig2.suptitle(f'Robustness Evaluation  ({len(SEEDS)} seeds, h=25, {EPOCHS} epochs)',
              fontsize=10)
plt.tight_layout()
plt.savefig('review_robust_boxplots.png', dpi=150); plt.close()
print('Saved: review_robust_boxplots.png')

# ─── save .mat ───────────────────────────────────────────────────────────────
savemat('review_robust_data.mat', {
    'seeds':              np.array(SEEDS, dtype=float),
    'epochs':             float(EPOCHS),
    'final_losses':       final_losses,
    'energy_errors_mean': e_errs,
    'bc_errors_mean':     bc_errs,
    'loss_curves':        curves,
    'epochs_axis':        ep_axis.astype(float),
    'mean_loss_curve':    mean_c,
    'std_loss_curve':     std_c,
})
print('Saved: review_robust_data.mat')

print(f'\nSummary:')
print(f'  Seeds         : {SEEDS}')
print(f'  Final losses  : {np.round(final_losses, 6)}')
print(f'  Energy errors : {np.round(e_errs, 6)}')
print(f'  BC errors     : {np.round(bc_errs, 6)}')
