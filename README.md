# DNN-YoungMeasure

Code and data for

> R. Karimi Mahabadi, J. Lu, H. Salahshoor, *Approximating Young Measures With Deep Neural Networks* (accepted in Communications in Computational Physics).

Each Young measure is represented as the push-forward of a standard Gaussian, $\nu_x = (\nabla_\xi F(x,\cdot))_{\sharp}\gamma$, where $F$ is a ResNet (4 residual blocks, width 25, GELU). The network is trained by minimizing the relaxed energy, with penalties for the boundary conditions and the curl-free condition.

## Requirements

- Python 3.10+, PyTorch 2.x with CUDA (the training scripts run on a GPU, `device='cuda'`)
- numpy, scipy, matplotlib, seaborn
- MATLAB (only for the publication figures, `Visualization1D.m`, `Visualization2D.m`); `Visualization2D.m` uses the colormap `viridis.m` from the MATLAB File Exchange package *MatPlotLib Perceptually Uniform Colormaps* (Stephen Cobeldick), which must be on the MATLAB path

```bash
pip install -r requirements.txt
```

## Scripts and figures

| Script | Problem | Paper | Seed |
|---|---|---|---|
| `1D3Final.py` | Case 1, 1D Bolza problem | Sec. 4.2, Fig. 2 | 20 |
| `1D3_QuadratureStudy.py` | Case 1 with three estimators of the Gaussian integral (grid, normalized grid, Monte Carlo) | Remark 4.1, response letter | 20 |
| `Semi2DFinal_rev2.py` | Case 2, quasi-1D problem (cosine learning-rate decay) | Sec. 4.3, Figs. 5-6 | 42 |
| `2D1Final_rev.py` | Case 3, symmetric four-well problem (cosine learning-rate decay) | Sec. 4.4, Figs. 7-8 | 23 |
| `2Dxy2F_rev.py` | Case 4, non-symmetric two-well problem, $u=\alpha y$ / $\alpha x$ on right/top, $\alpha=10^{-2}$ | Sec. 4.5, Figs. 9-10 | 110 |
| `1D3_Robustness.py` | Case 1, independent runs with different seeds | Fig. 3 | 20, 76, 203 |
| `1D3_GridConvergence.py` | Case 1, grid convergence, $N=51,101,201,401$ | Fig. 4 | 20 |
| `Visualization1D.m`, `Visualization2D.m` | Publication figures from the `.mat` files | all | |

`Run*.sh` are the SLURM scripts used on the cluster (edit the conda path). The revised runs used `Run_Semi2Drev2.sh`, `Run_2D1rev.sh`, `Run_2Dxy2rev.sh` and `Run_Quad.sh` (one GPU, 1000 epochs, under 10 h each).

```bash
python 1D3Final.py            # or: sbatch Run1D3F.sh
python Semi2DFinal_rev2.py    # run each 2D case in its own folder (outputs share file names)
python 1D3_QuadratureStudy.py # all three estimators; writes quadrature_summary.csv and quad_compare.pdf
python 1D3_QuadratureStudy.py --selftest   # checks the vectorized loss against the original loop
```

Each script writes the loss history, $F$, $\partial F/\partial\xi$ (and $\partial F/\partial\tau$ in 2D), histograms of the push-forward samples and the reconstructed $u$ as `.mat` files and `.png` previews. `Data/` contains the `.mat` files of the original submission (Case 1, and the original runs of Cases 2-4) and the Case 1 weights `model_parameters1D3.pth`. It also contains the data behind Figures 3 and 4 (`review_robust_data.mat`, `1D3_grid_*.mat`). `Data_revised/` contains the `.mat` files behind Figures 5-10 of the revised manuscript, from the revised runs (`Semi2DFinal_rev2.py`, `2D1Final_rev.py`, `2Dxy2F_rev.py`), the trained weights `model_parameters{Semi2D,2D1,2Dxy2}.pth`, and `quad_*_data.mat` and `quadrature_summary.csv` from `1D3_QuadratureStudy.py`. To make Figures 5-10, set `filename` in line 8 of `Visualization2D.m` to `Semi2D`, `2D1` or `2Dxy2` and run it in the folder with the corresponding `.mat` files. The surfaces of $F$ in Figures 5, 7 and 9 were redrawn with softer lighting by `make_F_surfaces.m` (run it in the same folder).

## Changes in the revision (`*_rev.py`)

The 2D scripts were revised in response to the review:

1. **Normalized Gaussian weights.** The weights $e^{-(\xi^2+\tau^2)/2}$ are divided by their mean over the $[-2,2]^2$ sampling grid ($\approx 0.355$), so that inhomogeneous boundary data (Case 4) are imposed exactly.
2. **Left and bottom boundary conditions.** A penalty on the tangential barycenter on the edges $x=0$ and $y=0$ (`edge_penalty`) imposes $u(0,y)=0$ and $u(x,0)=0$. The right/top terms only fix $u(1,y)-u(0,y)$ and $u(x,1)-u(x,0)$.
3. **Curl term (Cases 2 and 3).** The curl term of the second mini-batch was differentiated with respect to the coordinates of the first mini-batch (`x1`, `y1`), which made the curl penalty identically zero; it now uses `x2`, `y2`.
4. **Post-processing.** `U2` integrates $\partial_x u$ along $x$ (it previously integrated along $y$).
5. **Learning rate (Cases 2 and 3).** `Semi2DFinal_rev2.py` and `2D1Final_rev.py` use a cosine decay of the learning rate from $10^{-3}$ to $10^{-5}$ over 1000 epochs. With `ReduceLROnPlateau` (patience 5) the learning rate fell to $10^{-8}$ within the first 50 epochs.
6. **Wall time.** Each epoch prints the elapsed time, a checkpoint (`checkpoint.pth`) is written every epoch, and a re-submitted job resumes from it. Training stops after `MAX_HOURS` (environment variable, default 22) and the script still writes all results.
7. **Sampling (Cases 2-4).** The loss multiplies two estimates from two mini-batches. The two mini-batches now share the same $(x,y)$ points and use independent $(\xi,\tau)$ samples, so the right, top and curl-free terms penalize the residual at each point, as in the paper. Previously the $(x,y)$ points were also independent, which penalized the square of the averaged residual. `Data_revised/` contains the runs with this correction.

The original scripts (`Semi2DFinal.py`, `2D1Final.py`, `2Dxy2F.py`) are kept for reference.

## License

MIT (see `LICENSE`).
