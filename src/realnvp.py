from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "structured_2d_data.csv"
ASSETS_DIR = ROOT / "assets"
RESULTS_DIR = ROOT / "results" / "realnvp"


def load_data(path: Path = DATA_PATH) -> jnp.ndarray:
    data = pd.read_csv(path).to_numpy(dtype=np.float32)
    return jnp.asarray(data)


def mlp_init(key, input_dim: int, output_dim: int, n_hidden: int, n_units: int):
    dims = [input_dim] + n_hidden * [n_units] + [output_dim]
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    for i in range(len(dims) - 1):
        dim_in, dim_out = dims[i], dims[i + 1]
        w = jax.random.normal(keys[i], (dim_in, dim_out)) * jnp.sqrt(1.0 / dim_in)
        b = jnp.zeros((dim_out,))
        params.append((w, b))
    return params


def mlp_forward(params, x):
    x_in = x
    for w, b in params[:-1]:
        x_in = jnp.dot(x_in, w) + b
        x_in = jax.nn.relu(x_in)
    w_final, b_final = params[-1]
    return jnp.dot(x_in, w_final) + b_final


@jax.jit
def coupling_forward(params, x, flip: bool = False):
    d = x.shape[-1]
    d_split = d // 2
    if not flip:
        xa, xb = x[..., :d_split], x[..., d_split:]
    else:
        xb, xa = x[..., :d_split], x[..., d_split:]

    net_out = mlp_forward(params, xa)
    log_s, t = jnp.split(net_out, 2, axis=-1)
    s = jnp.exp(jnp.clip(log_s, -5.0, 5.0))
    zb = s * xb + t
    if not flip:
        z = jnp.concatenate([xa, zb], axis=-1)
    else:
        z = jnp.concatenate([zb, xa], axis=-1)
    return z, jnp.sum(log_s, axis=-1)


@jax.jit
def coupling_inverse(params, z, flip: bool = False):
    d = z.shape[-1]
    d_split = d // 2
    if not flip:
        za, zb = z[..., :d_split], z[..., d_split:]
    else:
        zb, za = z[..., :d_split], z[..., d_split:]

    net_out = mlp_forward(params, za)
    log_s, t = jnp.split(net_out, 2, axis=-1)
    s = jnp.exp(jnp.clip(log_s, -5.0, 5.0))
    xb = (zb - t) / s
    if not flip:
        x = jnp.concatenate([za, xb], axis=-1)
    else:
        x = jnp.concatenate([xb, za], axis=-1)
    return x, -jnp.sum(log_s, axis=-1)


def realnvp_init(key, d: int, L: int, n_hidden: int, n_units: int):
    keys = jax.random.split(key, L)
    return [mlp_init(keys[idx], d // 2, d, n_hidden, n_units) for idx in range(L)]


def realnvp_forward(params, x):
    z = x
    logdet_sum = jnp.zeros((x.shape[0],), dtype=x.dtype)
    for idx, layer_params in enumerate(params):
        z, logdet = coupling_forward(layer_params, z, flip=(idx % 2 == 1))
        logdet_sum = logdet_sum + logdet
    return z, logdet_sum


def realnvp_inverse(params, z):
    x = z
    for idx in reversed(range(len(params))):
        x, _ = coupling_inverse(params[idx], x, flip=(idx % 2 == 1))
    return x


def log_pz_normal(z):
    d = z.shape[-1]
    sq_term = jnp.sum(z**2, axis=-1)
    pi_term = d * jnp.log(2.0 * jnp.pi)
    return -0.5 * (sq_term + pi_term)


def loss_fn(params, x_batch):
    z_batch, logdet = realnvp_forward(params, x_batch)
    return -jnp.mean(log_pz_normal(z_batch) + logdet)


@jax.jit
def train_step(params, x_batch, opt_state, optimizer):
    loss, grads = jax.value_and_grad(loss_fn)(params, x_batch)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss


def plot_results(x_data, z_plot, x_generated, losses_hist, epochs_observed, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(np.array(x_data[:, 0]), np.array(x_data[:, 1]), s=1, alpha=0.1)
    axes[0].set_title("Original data")
    axes[0].set_xlim([-2, 2])
    axes[0].set_ylim([-2, 2])
    axes[0].set_aspect("equal", "box")

    axes[1].scatter(np.array(z_plot[:, 0]), np.array(z_plot[:, 1]), s=1, alpha=0.1)
    axes[1].set_title("Latent space z = f(x)")
    axes[1].set_xlim([-4, 4])
    axes[1].set_ylim([-4, 4])
    axes[1].set_aspect("equal", "box")

    axes[2].scatter(np.array(x_generated[:, 0]), np.array(x_generated[:, 1]), s=1, alpha=0.1)
    axes[2].set_title("Generated samples x = f^{-1}(z)")
    axes[2].set_xlim([-2, 2])
    axes[2].set_ylim([-2, 2])
    axes[2].set_aspect("equal", "box")
    plt.tight_layout()
    plt.savefig(out_dir / "realnvp_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(8, 6))
    plt.plot(epochs_observed, losses_hist, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Negative log-likelihood")
    plt.title("Training loss curve")
    plt.savefig(out_dir / "realnvp_loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a Real NVP on a structured 2D point cloud.")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--layers", type=int, default=7)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()

    x_data = load_data()
    n, d = x_data.shape
    step_size = int(jnp.ceil(n / args.batch_size))
    total_steps = step_size * args.epochs

    key = jax.random.PRNGKey(args.seed)
    params = realnvp_init(key, d=int(d), L=args.layers, n_hidden=args.hidden_layers, n_units=args.hidden_units)
    optimizer = optax.adam(optax.cosine_decay_schedule(init_value=args.lr, decay_steps=max(1, total_steps)))
    opt_state = optimizer.init(params)

    losses_hist = []
    epochs_observed = []
    for epoch in range(args.epochs + 1):
        key, subkey = jax.random.split(key)
        perm = jax.random.permutation(subkey, n)
        x_perm = x_data[perm]
        for i in range(step_size):
            x_batch = x_perm[i * args.batch_size:(i + 1) * args.batch_size]
            params, opt_state, loss = train_step(params, x_batch, opt_state, optimizer)
        if epoch % 50 == 0:
            losses_hist.append(float(loss))
            epochs_observed.append(epoch)
            print(f"epoch={epoch:04d} loss={float(loss):.4f}")

    z_plot, _ = realnvp_forward(params, x_data)
    key, subkey = jax.random.split(key)
    z_samples = jax.random.normal(subkey, shape=(x_data.shape[0], 2))
    x_generated = realnvp_inverse(params, z_samples)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_results(x_data, z_plot, x_generated, losses_hist, epochs_observed, RESULTS_DIR)
    np.save(RESULTS_DIR / "loss_history.npy", np.array(losses_hist, dtype=np.float32))
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump({"final_loss": losses_hist[-1], "epochs_observed": epochs_observed}, f, indent=2)


if __name__ == "__main__":
    main()
