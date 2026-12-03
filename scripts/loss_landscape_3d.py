# free signals: https://194-242-56-10.sslip.io/m/gh
import os
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from diffbt.backtest import BacktestConfig, simulate
from diffbt.data import load_prices
from diffbt.losses import negative_sharpe
from experiments.phase1_ema import TRAIN_FRAC, ema_crossover_signal

GRID_POINTS = 100
LOG_HL_FAST_FIXED = float(jnp.log(15.0))
RAW_GAP_RANGE = (-2.0, 2.0)
RAW_SCALE_RANGE = (-2.0, 2.0)

def evaluate_grid(train, tau=None, hard=False):
    fast_grid = jnp.array([LOG_HL_FAST_FIXED])
    gap_grid = jnp.linspace(*RAW_GAP_RANGE, GRID_POINTS)
    scale_grid = jnp.linspace(*RAW_SCALE_RANGE, GRID_POINTS)
    
    mesh = jnp.stack(
        jnp.meshgrid(fast_grid, gap_grid, scale_grid, indexing="ij"), axis=-1
    )
    grid_points_flat = mesh.reshape(-1, 3)

    def _params_from_array(arr):
        return {"log_hl_fast": arr[0], "raw_gap": arr[1], "raw_scale": arr[2]}
        
    def _evaluate_point(arr):
        params = _params_from_array(arr)
        signal = ema_crossover_signal(train.close, params)
        config = BacktestConfig(tau=tau) if tau is not None else BacktestConfig(hard=hard)
        if hard:
            config = BacktestConfig(hard=True)
        result = simulate(signal, train.log_returns, config)
        # return positive sharpe for surface plot
        return -negative_sharpe(result.net_returns)
        
    print(f"Evaluating grid of size {grid_points_flat.shape[0]}...")
    t0 = time.time()
    sharpes = jax.vmap(_evaluate_point)(grid_points_flat)
    sharpes = jax.block_until_ready(sharpes)
    print(f"Done in {time.time() - t0:.2f}s")
    
    # Reshape back to 2D for surface plotting (since fast_grid has size 1)
    return sharpes.reshape(GRID_POINTS, GRID_POINTS)

from matplotlib.colors import LightSource
from visualization.styles import publication_style

def plot_loss_landscape():
    print("Loading data...")
    dataset = load_prices("BTCUSDT")
    train, test = dataset.train_test_split(TRAIN_FRAC)

    print("Evaluating Hard Sharpe Surface...")
    Z_hard = evaluate_grid(train, hard=True)
    
    print("Evaluating Soft Sharpe Surface (tau=1.0)...")
    Z_soft_1 = evaluate_grid(train, tau=1.0)

    print("Evaluating Soft Sharpe Surface (tau=0.01)...")
    Z_soft_01 = evaluate_grid(train, tau=0.01)

    X, Y = np.meshgrid(
        np.linspace(*RAW_GAP_RANGE, GRID_POINTS),
        np.linspace(*RAW_SCALE_RANGE, GRID_POINTS),
        indexing="ij"
    )

    with publication_style():
        fig = plt.figure(figsize=(18, 6))
        
        # Define a light source for shading
        ls = LightSource(270, 45)
        
        def plot_beautiful_surface(ax, Z, title):
            # Convert JAX array to pure Numpy array to avoid Matplotlib shading errors
            Z = np.array(Z)
            # Create shaded RGB facecolors
            rgb = ls.shade(Z, cmap=plt.cm.viridis, vert_exag=0.1, blend_mode='soft')
            
            # Plot the main 3D surface
            surf = ax.plot_surface(X, Y, Z, facecolors=rgb, 
                                   linewidth=0, antialiased=True, shade=False, alpha=0.95)
                                   
            # Add contour floor projection
            z_min = np.min(Z)
            z_max = np.max(Z)
            offset = z_min - (z_max - z_min) * 0.2
            
            # We use levels to make it look like a smooth map
            ax.contourf(X, Y, Z, zdir='z', offset=offset, cmap='viridis', alpha=0.6, antialiased=True, levels=20)
            
            ax.set_zlim(offset, z_max)
            ax.set_title(title, pad=15)
            ax.set_xlabel("raw_gap", labelpad=10)
            ax.set_ylabel("raw_scale", labelpad=10)
            ax.set_zlabel("Sharpe Ratio", labelpad=10)
            
            # Set optimal viewing angle
            ax.view_init(elev=25, azim=130)
            
            # Clean up pane backgrounds to make it modern
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('w')
            ax.yaxis.pane.set_edgecolor('w')
            ax.zaxis.pane.set_edgecolor('w')
            ax.grid(True, linestyle=':', alpha=0.4)

        # Hard
        ax1 = fig.add_subplot(131, projection='3d')
        plot_beautiful_surface(ax1, Z_hard, "Discrete Objective (Hard)")
        
        # Soft tau=1.0
        ax2 = fig.add_subplot(132, projection='3d')
        plot_beautiful_surface(ax2, Z_soft_1, r"Smooth Surrogate ($\tau=1.0$)")
        
        # Soft tau=0.01
        ax3 = fig.add_subplot(133, projection='3d')
        plot_beautiful_surface(ax3, Z_soft_01, r"Smooth Surrogate ($\tau=0.01$)")

        plt.tight_layout()
    
    out_path_pdf = "figures/publication/figure_09_loss_landscape.pdf"
    out_path_png = "figures/publication/figure_09_loss_landscape.png"
    os.makedirs(os.path.dirname(out_path_pdf), exist_ok=True)
    plt.savefig(out_path_pdf)
    plt.savefig(out_path_png, dpi=300)
    print(f"Saved figure to {out_path_pdf} and {out_path_png}")
    plt.close()

if __name__ == "__main__":
    plot_loss_landscape()
