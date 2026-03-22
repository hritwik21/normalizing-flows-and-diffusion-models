from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "structured_2d_data.csv"
RESULTS_DIR = ROOT / "results" / "diffusion"


def load_data(path: Path = DATA_PATH) -> tuple[np.ndarray, jnp.ndarray]:
    data = pd.read_csv(path).to_numpy(dtype=np.float32)
    return data, jnp.asarray(data)


def build_noise_schedule(L, beta0_sq=1e-4, beta1_sq=0.02):
    return np.sqrt(beta0_sq + (np.arange(1, L + 1) / L) * (beta1_sq - beta0_sq)).astype(np.float32)


def precompute_alphas(beta_list):
    alpha_list = np.sqrt(1.0 - beta_list**2).astype(np.float32)
    alpha_bars = np.cumprod(alpha_list).astype(np.float32)
    return alpha_list, alpha_bars


def validate_q_compute_to_L(x0, L, alpha_bars):
    eps = np.random.normal(size=x0.shape).astype(np.float32)
    alpha_bar_L = alpha_bars[L - 1]
    return alpha_bar_L * x0 + np.sqrt(1.0 - alpha_bar_L**2) * eps


def timestep_embedding(t, dimension, max_steps=10000):
    d = dimension // 2
    frequencies = jnp.exp(-jnp.arange(d, dtype=jnp.float32) * jnp.log(max_steps) / d)
    args = t.astype(jnp.float32)[:, None] * frequencies[None, :]
    embed = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if dimension % 2 == 1:
        embed = jnp.concatenate([embed, jnp.zeros((embed.shape[0], 1), dtype=jnp.float32)], axis=-1)
    return embed


def init_mlp(key, input_dim, output_dim, n_hidden, n_units):
    dims = [input_dim] + n_hidden * [n_units] + [output_dim]
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    for i in range(len(dims) - 1):
        dim_in, dim_out = dims[i], dims[i + 1]
        w = jax.random.normal(keys[i], (dim_in, dim_out)) * jnp.sqrt(1.0 / dim_in)
        b = jnp.zeros((dim_out,), dtype=jnp.float32)
        params.append((w, b))
    return params


def forward_mlp(params, x):
    x_in = x
    for w, b in params[:-1]:
        x_in = jnp.dot(x_in, w) + b
        x_in = jax.nn.relu(x_in)
    w_final, b_final = params[-1]
    return jnp.dot(x_in, w_final) + b_final


def compute_batch_loss(params, x0_batch, i_batch, eps_batch, beta_list, alpha_list, alpha_bars, time_dim):
    t_batch = i_batch + 1
    alpha_bar_t = alpha_bars[t_batch - 1][:, None]
    var_t = 1.0 - alpha_bar_t**2
    x_t = alpha_bar_t * x0_batch + jnp.sqrt(var_t) * eps_batch

    beta_t = beta_list[i_batch]
    alpha_t = alpha_list[i_batch]
    alpha_bar_prev = jnp.where(i_batch > 0, alpha_bars[jnp.maximum(i_batch - 1, 0)], jnp.ones_like(beta_t))

    denom = 1.0 - (alpha_t**2) * (alpha_bar_prev**2)
    alpha_t = alpha_t[:, None]
    alpha_bar_prev = alpha_bar_prev[:, None]
    beta_t_sq = (beta_t**2)[:, None]
    denom = denom[:, None]

    mu_tilde = (alpha_t * (1.0 - alpha_bar_prev**2) * x_t + alpha_bar_prev * beta_t_sq * x0_batch) / denom
    sigma2_tilde = (beta_t_sq * (1.0 - alpha_bar_prev**2)) / denom

    embed_t = timestep_embedding(t_batch, time_dim)
    network_in = jnp.concatenate([x_t, embed_t], axis=-1)
    mu_theta = forward_mlp(params, network_in)
    diff = mu_theta - mu_tilde
    sigma2 = sigma2_tilde[:, 0]
    loss = jnp.sum(diff**2, axis=-1) / (2.0 * sigma2)
    return jnp.mean(loss)


def train_step(params, x0_batch, i_batch, eps_batch, beta_list, alpha_list, alpha_bars, lr, time_dim):
    loss, grads = jax.value_and_grad(compute_batch_loss)(params, x0_batch, i_batch, eps_batch, beta_list, alpha_list, alpha_bars, time_dim)
    params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
    return params, loss


def generate_samples(params, no_samples, beta_list, alpha_list, alpha_bars, L, key, time_dim):
    key, subkey = jax.random.split(key)
    x = jax.random.normal(subkey, shape=(no_samples, 2))
    for i in reversed(range(L)):
        t = jnp.full((no_samples,), i + 1, dtype=jnp.int32)
        embed_t = timestep_embedding(t, time_dim)
        network_in = jnp.concatenate([x, embed_t], axis=-1)
        mu_theta = forward_mlp(params, network_in)
        beta_t = beta_list[i]
        alpha_t = alpha_list[i]
        alpha_bar_prev = 1.0 if i == 0 else alpha_bars[i - 1]
        sigma2 = (beta_t**2 * (1.0 - alpha_bar_prev**2)) / (1.0 - (alpha_t**2) * (alpha_bar_prev**2))
        key, subkey = jax.random.split(key)
        eps = jax.random.normal(subkey, shape=x.shape)
        x = mu_theta + jnp.sqrt(sigma2) * eps
    return x


def plot_results(x_data_np, xL_fwd_diffused_np, x_generated_np, epochs_to_plot, loss_to_plot, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 4))
    plt.plot(epochs_to_plot, loss_to_plot, marker="o")
    plt.ylabel("Average training loss")
    plt.xlabel("Epochs")
    plt.title("Training loss every 50 epochs")
    plt.savefig(out_dir / "diffusion_loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].scatter(x_data_np[:, 0], x_data_np[:, 1], s=5, alpha=0.5)
    axes[0].set_title("Original data")
    axes[0].set_xlim([-2, 2])
    axes[0].set_ylim([-2, 2])

    axes[1].scatter(xL_fwd_diffused_np[:, 0], xL_fwd_diffused_np[:, 1], s=5, alpha=0.5)
    axes[1].set_title("Forward diffused state")
    axes[1].set_xlim([-4, 4])
    axes[1].set_ylim([-4, 4])

    axes[2].scatter(x_generated_np[:, 0], x_generated_np[:, 1], s=5, alpha=0.5)
    axes[2].set_title("Generated samples")
    axes[2].set_xlim([-2, 2])
    axes[2].set_ylim([-2, 2])

    plt.tight_layout()
    plt.savefig(out_dir / "diffusion_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a compact DDPM-style model on a structured 2D point cloud.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--time-dim", type=int, default=16)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=25)
    args = parser.parse_args()

    x_data_np, x_data = load_data()
    n, _ = x_data.shape
    L = args.steps
    beta_list_np = build_noise_schedule(L)
    alpha_list_np, alpha_bars_np = precompute_alphas(beta_list_np)
    beta_list = jnp.asarray(beta_list_np)
    alpha_list = jnp.asarray(alpha_list_np)
    alpha_bars = jnp.asarray(alpha_bars_np)

    key = jax.random.PRNGKey(args.seed)
    key, subkey = jax.random.split(key)
    params = init_mlp(subkey, 2 + args.time_dim, 2, args.hidden_layers, args.hidden_units)

    losses_hist = []
    for epoch in range(1, args.epochs + 1):
        key, perm_key, step_key = jax.random.split(key, 3)
        perm = jax.random.permutation(perm_key, n)
        x_perm = x_data[perm]
        step_keys = jax.random.split(step_key, max(1, n // args.batch_size + int(n % args.batch_size > 0)))
        batch_losses = []
        for idx, start in enumerate(range(0, n, args.batch_size)):
            x_batch = x_perm[start:start + args.batch_size]
            bsz = x_batch.shape[0]
            k1, k2 = jax.random.split(step_keys[idx])
            i_batch = jax.random.randint(k1, (bsz,), 0, L)
            eps_batch = jax.random.normal(k2, shape=x_batch.shape)
            params, loss = train_step(params, x_batch, i_batch, eps_batch, beta_list, alpha_list, alpha_bars, args.lr, args.time_dim)
            batch_losses.append(float(loss))
        losses_hist.append(float(np.mean(batch_losses)))
        if epoch % 50 == 0:
            print(f"epoch={epoch:04d} avg_loss={losses_hist[-1]:.4f}")

    key, sample_key = jax.random.split(key)
    x_generated = generate_samples(params, no_samples=x_data.shape[0], beta_list=beta_list, alpha_list=alpha_list, alpha_bars=alpha_bars, L=L, key=sample_key, time_dim=args.time_dim)
    x_generated_np = np.array(x_generated)
    xL_fwd_diffused_np = validate_q_compute_to_L(x_data_np, L, alpha_bars_np)

    epochs_to_plot = np.arange(50, args.epochs + 1, 50)
    loss_to_plot = [losses_hist[i - 1] for i in epochs_to_plot]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_results(x_data_np, xL_fwd_diffused_np, x_generated_np, epochs_to_plot, loss_to_plot, RESULTS_DIR)
    np.save(RESULTS_DIR / "loss_history.npy", np.array(losses_hist, dtype=np.float32))
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump({"final_avg_loss": losses_hist[-1], "epochs": args.epochs, "steps": L}, f, indent=2)


if __name__ == "__main__":
    main()
