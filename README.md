# Comparing Normalizing Flows and Diffusion Models in JAX

This repository implements and compares two modern generative modeling families in JAX on a structured 2D dataset:

- **Real NVP normalizing flows** for exact likelihood-based training, invertible latent mappings, and direct sampling
- **DDPM-style diffusion models** for iterative denoising-based generation from a gradual forward corruption process

The project is designed as a compact, visual benchmark for understanding how these two model families learn multimodal distributions, organize latent structure, and reconstruct realistic samples from noise.

## Project highlights

- implemented **Real NVP** with affine coupling layers and exact log-determinant computation
- implemented a **DDPM-style diffusion pipeline** with a fixed variance schedule, timestep embeddings, and an MLP denoiser
- trained both models on the same structured 2D dataset to compare generation behavior under a shared setup
- visualized the full modeling pipeline end to end: data distribution, latent mapping, forward diffusion, reverse generation, and training dynamics
- included an ablation showing how flow depth affects sample quality and latent organization

## Why this project is useful

Many generative model demos focus only on final samples. This project keeps the full geometry visible. Because the data is two-dimensional, it is easy to inspect how a flow transforms the distribution into a simple latent prior and how a diffusion model progressively destroys and reconstructs structure.

That makes the repository useful for:

- building intuition for **invertible generative models** and **diffusion-based generation**
- comparing model behavior, not just final output quality
- understanding latent representations on a dataset where every stage can be visualized directly
- creating a clean foundation for scaling the same ideas to images, sequences, or higher-dimensional data

## Implemented models

### Real NVP

The flow model stacks affine coupling layers with alternating feature partitions and MLP-based scale and translation networks. It learns an invertible mapping between the observed data distribution and a standard Gaussian latent space.

Included outputs:
- original data distribution
- learned latent representation
- generated samples from the inverse map
- training loss curve
- ablation comparing a deeper configuration with a single coupling layer

### Diffusion model

The diffusion model uses a fixed noise schedule, sinusoidal timestep embeddings, and an MLP denoiser to learn the reverse process from noisy states back to the data distribution.

Included outputs:
- original structured data
- terminal forward-diffused state
- generated samples from reverse denoising
- training loss curve

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── structured_2d_data.csv
├── assets/
│   ├── dataset_overview.png
│   ├── diffusion_loss_curve.png
│   ├── diffusion_results.png
│   ├── realnvp_ablation.png
│   └── realnvp_results.png
└── src/
    ├── diffusion.py
    └── realnvp.py
```

## Results snapshot

### Dataset overview

![Dataset overview](assets/dataset_overview.png)

### Real NVP: latent mapping and sample generation

![Real NVP results](assets/realnvp_results.png)

### Real NVP ablation: effect of flow depth

![Real NVP ablation](assets/realnvp_ablation.png)

### Diffusion: training dynamics

![Diffusion loss](assets/diffusion_loss_curve.png)

### Diffusion: forward corruption and reverse generation

![Diffusion results](assets/diffusion_results.png)

## Getting started

### Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Real NVP

```bash
python src/realnvp.py --epochs 500
```

### Run diffusion model

```bash
python src/diffusion.py --epochs 500 --steps 1000
```

Outputs are written under `results/`.

## Key technical ideas

- affine coupling layers with alternating masks
- exact log-determinant tracking for likelihood-based flow training
- inverse sampling through learned bijective transformations
- forward diffusion with a fixed variance schedule
- reverse denoising parameterized by a timestep-conditioned neural network
- sinusoidal timestep embeddings for temporal conditioning

## Future improvements

Natural next steps for this project include:

- extending both models to image-scale datasets
- adding quantitative evaluation such as held-out likelihood or kernel MMD
- comparing optimizer choices and learning-rate schedules
- replacing the MLP denoiser with richer backbones
- adding experiment tracking and configuration-driven runs
