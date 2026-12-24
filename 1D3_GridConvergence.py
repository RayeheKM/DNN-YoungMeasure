"""
1D3_GridConvergence.py
======================
Grid convergence study for the 1D Bolza PINN (Case 1 in the paper).

Trains four models on N×N grids: N ∈ {51, 101, 201, 401}.
Everything else is verbatim from 1D3Final.py:
  seed=20, h=25, 4 ResNet blocks, GELU, Xavier init,
  Adam lr=0.001, ReduceLROnPlateau, 2000 epochs, z ∈ [-2, 2].

The N=201 run reproduces the paper result exactly.

Outputs
-------
Per-grid:
  1D3_grid_N<N>_fields.mat          x, z, F, dFdz, loss curves, errors
  model_grid_N<N>.pth               saved weights

Summary plots (PNG):
  1D3_grid_loss_curves.png          loss vs epoch, all four grids
  1D3_grid_final_loss_bar.png       final loss vs N
  1D3_grid_energy_error.png         energy error vs N  (log-log)
  1D3_grid_bc_error.png             BC error vs N      (log-log)
  1D3_grid_dFdz_slice.png           dF/dz at x=0.5 vs z, all N
  1D3_grid_dFdz_histograms.png      histogram of dF/dz at x=0.5, all N

Summary data:
  1D3_grid_convergence_data.mat     all scalar metrics + loss curves stacked
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib; matplotlib.use('Agg')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat
import random

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')

# ─────────────────────────────────────────────────────────────────────────────
# SEED  (verbatim)
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (verbatim)
# ─────────────────────────────────────────────────────────────────────────────
class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fc1        = nn.Linear(in_channels, out_channels)
        self.activation = nn.GELU()
        self.fc2        = nn.Linear(out_channels, out_channels)
        self.shortcut   = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Linear(in_channels, out_channels)

    def forward(self, x):
        out  = self.fc1(x)
        out  = self.activation(out)
        out  = self.fc2(out)
        out  = self.activation(out)
        out += self.shortcut(x)
        return out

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
        x = self.input_layer(x)
        x = self.resnet_blocks(x)
        return self.output_layer(x)

# ─────────────────────────────────────────────────────────────────────────────
# LOSS  (verbatim — only removed hardcoded 'cuda' so it works on any device)
# ─────────────────────────────────────────────────────────────────────────────
def loss_function(x, z, F):
    weightvalue = 10
    N = x.shape[0]
    M = z.shape[1]

    dF_dz = torch.autograd.grad(
        F.sum(), z, create_graph=True
    )[0]

    term1Complete = 0
    term2Complete = 0
    term3Complete = 0

    for i in range(N):
        term1_vector   = (dF_dz[i, :]**2 - 1)**2 * torch.exp(-(z[0, :]**2) / 2)
        term1Complete += term1_vector.sum() / M

        term2 = 0
        for j in range(i):
            term2_vector = dF_dz[j, :] * torch.exp(-(z[0, :]**2) / 2)
            term2       += term2_vector.sum()
        term2Complete += (term2 / (N * M))**2

        term3_vector   = dF_dz[i, :] * torch.exp(-(z[0, :]**2) / 2)
        term3Complete += term3_vector.sum()

    term1Complete = term1Complete / N
    term2Complete = term2Complete / N
    term3Complete = (term3Complete / (N * M))**2

    loss = term1Complete + term2Complete + weightvalue * term3Complete
    return loss, term1Complete.item(), term2Complete.item(), term3Complete.item()

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN  (verbatim — N_grid replaces the hardcoded 201)
# ─────────────────────────────────────────────────────────────────────────────
def train_model(N_grid, epochs=2000, seed=20):
    set_seed(seed)

    model = PINN(hidden_size=25).to(DEVICE)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    model.apply(init_weights)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=5
    )

    # ── only these two lines change across runs ──
    x = torch.linspace(0, 1, N_grid).to(DEVICE)
    z = torch.linspace(-2, 2, N_grid).to(DEVICE)
    z.requires_grad_(True)

    X, Z = torch.meshgrid(x, z, indexing='ij')

    loss_hist  = []
    term1_hist = []
    term2_hist = []
    term3_hist = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        inputs = torch.cat([X.unsqueeze(-1), Z.unsqueeze(-1)], dim=-1).view(-1, 2)
        F      = model(inputs).view(X.shape)

        loss, t1, t2, t3 = loss_function(X, Z, F)
        loss_hist.append(loss.item())
        term1_hist.append(t1)
        term2_hist.append(t2)
        term3_hist.append(t3)

        loss.backward()
        optimizer.step()
        scheduler.step(loss)

        if epoch % 200 == 0:
            print(f'  [N={N_grid:3d}] ep={epoch:4d}  '
                  f'loss={loss.item():.4e}  '
                  f'lr={optimizer.param_groups[0]["lr"]:.2e}')

    return (model,
            np.array(loss_hist), np.array(term1_hist),
            np.array(term2_hist), np.array(term3_hist),
            x, z)

# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING — F and dF/dz on the training grid
# ─────────────────────────────────────────────────────────────────────────────
def compute_fields(model, x1d, z1d):
    model.eval()
    N   = len(x1d)
    x_d = x1d.detach().to(DEVICE)
    z_d = z1d.detach().to(DEVICE)
    X, Z0 = torch.meshgrid(x_d, z_d, indexing='ij')
    Z2 = Z0.detach().requires_grad_(True)
    with torch.enable_grad():
        F  = model(torch.stack([X.detach(), Z2], dim=-1).view(-1, 2)).view(N, N)
        dF = torch.autograd.grad(F.sum(), Z2, create_graph=False)[0]
    return (x_d.cpu().numpy(), z_d.cpu().numpy(),
            F.detach().cpu().numpy(), dF.detach().cpu().numpy())

# ─────────────────────────────────────────────────────────────────────────────
# ERROR METRICS
# energy error : mean_x |∫(∂F/∂z)² w dz − 1|   exact push-forward → 1
# BC error     : mean_x |∫(∂F/∂z) w dz|          exact → 0
# w(z) = exp(-z²/2)
# ─────────────────────────────────────────────────────────────────────────────
def compute_errors(z_np, dF_np):
    w  = np.exp(-z_np**2 / 2)
    ee = np.abs(np.trapezoid(dF_np**2 * w, z_np, axis=1) - 1.0)
    be = np.abs(np.trapezoid(dF_np    * w, z_np, axis=1))
    return float(ee.mean()), float(be.mean())

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
GRID_SIZES = [51, 101, 201, 401]
EPOCHS     = 2000

results = {}

for N in GRID_SIZES:
    print(f'\n{"="*60}')
    print(f'  Training  N = {N} × {N}  ({N**2} collocation points)')
    print(f'{"="*60}')

    model, lh, t1h, t2h, t3h, x1d, z1d = train_model(N, epochs=EPOCHS)

    x_np, z_np, F_np, dF_np = compute_fields(model, x1d, z1d)
    ee, be = compute_errors(z_np, dF_np)

    results[N] = dict(
        loss_hist=lh, term1_hist=t1h, term2_hist=t2h, term3_hist=t3h,
        final_loss=lh[-1],
        energy_err=ee, bc_err=be,
        x_np=x_np, z_np=z_np, F_np=F_np, dF_np=dF_np,
    )

    print(f'  final_loss  = {lh[-1]:.4e}')
    print(f'  energy_err  = {ee:.4e}')
    print(f'  bc_err      = {be:.4e}')

    # per-grid .mat  (everything MATLAB needs to replot)
    savemat(f'1D3_grid_N{N}_fields.mat', {
        'x':          x_np,
        'z':          z_np,
        'F':          F_np,
        'dFdz':       dF_np,
        'loss_hist':  lh,
        'term1_hist': t1h,
        'term2_hist': t2h,
        'term3_hist': t3h,
        'final_loss': np.array([lh[-1]]),
        'energy_err': np.array([ee]),
        'bc_err':     np.array([be]),
        'N_grid':     np.array([float(N)]),
    })
    print(f'  Saved: 1D3_grid_N{N}_fields.mat')

    torch.save(model.state_dict(), f'model_grid_N{N}.pth')
    print(f'  Saved: model_grid_N{N}.pth')

# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────
ep      = np.arange(EPOCHS)
colors  = ['#e41a1c', '#ff7f00', '#4daf4a', '#377eb8']
markers = ['o', 's', '^', 'D']

# ── 1. loss curves ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3.8))
for N, c in zip(GRID_SIZES, colors):
    ax.semilogy(ep, results[N]['loss_hist'], color=c, lw=1.8,
                label=f'N = {N}')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Total Loss', fontsize=11)
ax.set_title('Grid Convergence – Loss vs Epoch', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, which='both', ls='--', alpha=0.35)
plt.tight_layout()
plt.savefig('1D3_grid_loss_curves.png', dpi=150)
plt.close()
print('\nSaved: 1D3_grid_loss_curves.png')

# ── 2. final loss bar ─────────────────────────────────────────────────────────
final_losses = [results[N]['final_loss'] for N in GRID_SIZES]
fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar([str(N) for N in GRID_SIZES], final_losses,
              color=colors, edgecolor='k', lw=0.8, width=0.55)
for bar, v in zip(bars, final_losses):
    ax.text(bar.get_x() + bar.get_width()/2, v * 1.4,
            f'{v:.2e}', ha='center', fontsize=8)
ax.set_yscale('log')
ax.set_xlabel('Grid size  N', fontsize=11)
ax.set_ylabel('Final Loss  (epoch 2000)', fontsize=11)
ax.set_title('Final Loss vs Grid Size', fontsize=11)
ax.grid(True, which='both', ls='--', alpha=0.35)
plt.tight_layout()
plt.savefig('1D3_grid_final_loss_bar.png', dpi=150)
plt.close()
print('Saved: 1D3_grid_final_loss_bar.png')

# ── 3. energy error vs N  (log-log) ──────────────────────────────────────────
energy_errs = [results[N]['energy_err'] for N in GRID_SIZES]
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.loglog(GRID_SIZES, energy_errs, 'o-', color='#377eb8', lw=2, ms=8)
for N, v in zip(GRID_SIZES, energy_errs):
    ax.annotate(f'{v:.2e}', xy=(N, v), xytext=(6, 4),
                textcoords='offset points', fontsize=8)
ax.set_xlabel('Grid size N', fontsize=11)
ax.set_ylabel(r'Mean energy error  $|\int(\partial_z F)^2\,w\,dz - 1|$',
              fontsize=9)
ax.set_title('Energy Error vs Grid Size', fontsize=11)
ax.grid(True, which='both', ls='--', alpha=0.35)
plt.tight_layout()
plt.savefig('1D3_grid_energy_error.png', dpi=150)
plt.close()
print('Saved: 1D3_grid_energy_error.png')

# ── 4. BC error vs N  (log-log) ───────────────────────────────────────────────
bc_errs = [results[N]['bc_err'] for N in GRID_SIZES]
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.loglog(GRID_SIZES, bc_errs, 's-', color='#e41a1c', lw=2, ms=8)
for N, v in zip(GRID_SIZES, bc_errs):
    ax.annotate(f'{v:.2e}', xy=(N, v), xytext=(6, 4),
                textcoords='offset points', fontsize=8)
ax.set_xlabel('Grid size N', fontsize=11)
ax.set_ylabel(r'Mean BC error  $|\int\partial_z F\,w\,dz|$', fontsize=9)
ax.set_title('BC Error vs Grid Size', fontsize=11)
ax.grid(True, which='both', ls='--', alpha=0.35)
plt.tight_layout()
plt.savefig('1D3_grid_bc_error.png', dpi=150)
plt.close()
print('Saved: 1D3_grid_bc_error.png')

# ── 5. dF/dz slice at x = 0.5 ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for ax, N, c in zip(axes, GRID_SIZES, colors):
    x_np  = results[N]['x_np']
    z_np  = results[N]['z_np']
    dF_np = results[N]['dF_np']
    idx   = np.argmin(np.abs(x_np - 0.5))
    ax.plot(z_np, dF_np[idx, :], color=c, lw=1.8)
    ax.axhline( 1, color='k', ls='--', lw=1.2, label='exact (±1)')
    ax.axhline(-1, color='k', ls='--', lw=1.2)
    ax.set_title(f'N = {N}', fontsize=10)
    ax.set_xlabel(r'$z$', fontsize=10)
    ax.grid(True, ls='--', alpha=0.3)
axes[0].set_ylabel(r'$\partial_z F\,(x{=}0.5,\,z)$', fontsize=10)
axes[0].legend(fontsize=8)
fig.suptitle(r'Push-forward map $\partial_z F$ at $x = 0.5$ — Grid Convergence',
             fontsize=11)
plt.tight_layout()
plt.savefig('1D3_grid_dFdz_slice.png', dpi=150)
plt.close()
print('Saved: 1D3_grid_dFdz_slice.png')

# ── 6. dF/dz histograms at x = 0.5 ───────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for ax, N, c in zip(axes, GRID_SIZES, colors):
    x_np  = results[N]['x_np']
    z_np  = results[N]['z_np']
    dF_np = results[N]['dF_np']
    idx   = np.argmin(np.abs(x_np - 0.5))
    ax.hist(dF_np[idx, :], bins=30, density=True,
            color=c, alpha=0.75, edgecolor='k', lw=0.5)
    ax.axvline(-1, color='k', ls='--', lw=1.2, label='exact (±1)')
    ax.axvline( 1, color='k', ls='--', lw=1.2)
    ax.set_title(f'N = {N}', fontsize=10)
    ax.set_xlabel(r'$\partial_z F$', fontsize=10)
    ax.grid(True, ls='--', alpha=0.3)
axes[0].set_ylabel('Density', fontsize=10)
axes[0].legend(fontsize=8)
fig.suptitle(
    r'Distribution of $\partial_z F$ at $x = 0.5$ — Grid Convergence',
    fontsize=11)
plt.tight_layout()
plt.savefig('1D3_grid_dFdz_histograms.png', dpi=150)
plt.close()
print('Saved: 1D3_grid_dFdz_histograms.png')

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY .mat  (all scalar metrics + stacked loss curves for MATLAB)
# ─────────────────────────────────────────────────────────────────────────────
savemat('1D3_grid_convergence_data.mat', {
    'grid_sizes':   np.array(GRID_SIZES, dtype=float),
    'final_losses': np.array(final_losses),
    'energy_errs':  np.array(energy_errs),
    'bc_errs':      np.array(bc_errs),
    # rows = grid sizes in order, cols = epochs
    'loss_curves':  np.stack([results[N]['loss_hist']  for N in GRID_SIZES]),
    'term1_curves': np.stack([results[N]['term1_hist'] for N in GRID_SIZES]),
    'term2_curves': np.stack([results[N]['term2_hist'] for N in GRID_SIZES]),
    'term3_curves': np.stack([results[N]['term3_hist'] for N in GRID_SIZES]),
    'epochs_axis':  ep.astype(float),
})
print('Saved: 1D3_grid_convergence_data.mat')

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print('\n' + '='*58)
print('GRID CONVERGENCE SUMMARY')
print('='*58)
print(f"{'N×N':<10} {'Final Loss':>14} {'Energy Error':>14} {'BC Error':>12}")
print('-'*52)
for N in GRID_SIZES:
    r      = results[N]
    marker = '  <- paper' if N == 201 else ''
    print(f"{f'{N}×{N}':<10} {r['final_loss']:>14.4e} "
          f"{r['energy_err']:>14.4e} {r['bc_err']:>12.4e}{marker}")
