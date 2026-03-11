import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import argparse
import os
import random
import numpy as np
from collections import Counter

from dataset import KneeDataset
from gan_models import Generator, Discriminator
from utils import save_generated_images


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=5)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--critic_steps", type=int, default=5)

    parser.add_argument("--exp_name", type=str, default="conditional_wgan")

    parser.add_argument(
        "--pretrained_gen",
        type=str,
        default=None,
        help="Path to pretrained unconditional generator"
    )

    return parser.parse_args()


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def gradient_penalty(D, real, fake, labels, device):

    batch = real.size(0)

    epsilon = torch.rand(batch, 1, 1, 1, device=device)

    interpolated = epsilon * real + (1 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = D(interpolated, labels)

    gradient = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True
    )[0]

    gradient = gradient.view(batch, -1)

    grad_norm = gradient.norm(2, dim=1)

    gp = torch.mean((grad_norm - 1) ** 2)

    return gp


def main():

    args = parse_args()

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    RESULT_DIR = f"experiments/{args.exp_name}"

    os.makedirs(f"{RESULT_DIR}/images", exist_ok=True)
    os.makedirs(f"{RESULT_DIR}/models", exist_ok=True)

    dataset = KneeDataset(args.data_dir)

    print("Dataset size:", len(dataset))

    # -----------------------------
    # Balanced Sampling
    # -----------------------------

    labels = [label for _, label in dataset.samples]

    class_counts = Counter(labels)

    print("Class distribution:", class_counts)

    weights = [1.0 / class_counts[label] for label in labels]

    sampler = WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True
    )

    # -----------------------------
    # Models
    # -----------------------------

    G = Generator(args.latent_dim, args.num_classes).to(device)
    D = Discriminator(args.num_classes).to(device)

    # -----------------------------
    # Load pretrained generator
    # -----------------------------

    if args.pretrained_gen is not None:

        print("Loading pretrained generator:", args.pretrained_gen)

        state_dict = torch.load(
            args.pretrained_gen,
            map_location=device
        )

        G.load_state_dict(state_dict, strict=False)

    # -----------------------------
    # Optimizers
    # -----------------------------

    opt_g = optim.Adam(
        G.parameters(),
        lr=args.lr,
        betas=(0.0, 0.9)
    )

    opt_d = optim.Adam(
        D.parameters(),
        lr=args.lr,
        betas=(0.0, 0.9)
    )

    # -----------------------------
    # Fixed monitoring samples
    # -----------------------------

    fixed_noise = torch.randn(
        64,
        args.latent_dim,
        1,
        1,
        device=device
    )

    fixed_labels = torch.randint(
        0,
        args.num_classes,
        (64,),
        device=device
    )

    lambda_gp = 10

    # -----------------------------
    # Training
    # -----------------------------

    for epoch in range(args.epochs):

        loop = tqdm(loader)

        for i, (real, labels) in enumerate(loop):

            real = real.to(device)
            labels = labels.to(device)

            batch = real.size(0)

            # -----------------
            # Train Critic
            # -----------------

            for _ in range(args.critic_steps):

                z = torch.randn(batch, args.latent_dim, 1, 1, device=device)

                fake = G(z, labels)

                critic_real = D(real, labels).reshape(-1)
                critic_fake = D(fake.detach(), labels).reshape(-1)

                gp = gradient_penalty(D, real, fake, labels, device)

                loss_d = (
                    -(torch.mean(critic_real) - torch.mean(critic_fake))
                    + lambda_gp * gp
                )

                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            # -----------------
            # Train Generator
            # -----------------

            z = torch.randn(batch, args.latent_dim, 1, 1, device=device)

            fake = G(z, labels)

            loss_g = -torch.mean(D(fake, labels))

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            loop.set_description(f"Epoch [{epoch}/{args.epochs}]")

            loop.set_postfix(
                loss_d=float(loss_d),
                loss_g=float(loss_g)
            )

        # -----------------------------
        # Save monitoring images
        # -----------------------------

        with torch.no_grad():

            fake = G(fixed_noise, fixed_labels)

            save_generated_images(
                fake,
                epoch,
                save_dir=f"{RESULT_DIR}/images"
            )

        torch.save(
            G.state_dict(),
            f"{RESULT_DIR}/models/generator_epoch_{epoch}.pth"
        )

    print("Training finished.")


if __name__ == "__main__":
    main()

"""
=========================================================
Conditional WGAN-GP Training Experiment
Knee Osteoarthritis X-ray Generation
=========================================================

Overview
--------
This training script implements a Conditional Wasserstein GAN with Gradient
Penalty (WGAN-GP) to generate synthetic knee X-ray images conditioned on
Kellgren–Lawrence (KL) grades of osteoarthritis.

The model builds upon a previously trained unconditional GAN and introduces
class conditioning to generate severity-specific synthetic samples.

This experiment is designed for:
    - Data augmentation for classification models
    - Generating balanced datasets across KL grades
    - Studying generative modelling of medical X-ray images


---------------------------------------------------------
Key Features of This Training Setup
---------------------------------------------------------

1. Conditional Image Generation
--------------------------------
The generator and discriminator receive class labels corresponding to
Kellgren–Lawrence grades (0–4). This enables the generator to learn
class-specific structural patterns such as:

    KL0 → healthy joint space
    KL1 → mild narrowing
    KL2 → moderate narrowing
    KL3 → osteophyte formation
    KL4 → severe degeneration

This allows generation of class-balanced synthetic datasets.


2. Transfer Learning from Unconditional GAN
-------------------------------------------
The conditional generator can be initialized from a pretrained unconditional
generator using:

    --pretrained_gen path/to/generator_checkpoint.pth

This dramatically accelerates training because the generator already knows:

    • knee anatomy
    • bone structure
    • X-ray intensity distribution

Conditional training then focuses only on learning class-specific variations.


3. WGAN-GP Objective
--------------------
This implementation uses the Wasserstein GAN objective with gradient penalty:

    loss_D = -(E[D(real)] - E[D(fake)]) + λ * GP

Advantages:
    • stable GAN training
    • better gradient flow
    • reduced mode collapse


4. Gradient Penalty Stabilization
---------------------------------
The gradient penalty enforces a Lipschitz constraint on the discriminator:

    GP = E[(||∇D(x̂)||₂ - 1)²]

This replaces weight clipping used in earlier WGAN versions and provides
much better stability.


5. Class-Balanced Sampling
--------------------------
Medical datasets often suffer from class imbalance.

This script uses WeightedRandomSampler so that each KL grade is sampled
approximately equally during training.

Without balancing, GANs tend to learn only dominant classes (usually KL0/KL1).


6. Fixed Monitoring Samples
---------------------------
A fixed noise vector and fixed label set are used to generate samples at the
end of every epoch.

This provides a consistent way to visualize training progress and check:

    • anatomical structure learning
    • class-specific generation
    • mode collapse


7. Deterministic Training
-------------------------
Random seeds are fixed to ensure reproducible experiments:

    random.seed()
    numpy.seed()
    torch.manual_seed()

CuDNN deterministic settings are also enabled.


8. Efficient GPU Utilization
----------------------------
Training uses:

    • CUDA acceleration when available
    • pinned memory
    • multiple dataloader workers


9. Experiment Logging
---------------------
All outputs are saved under:

    experiments/<exp_name>/

Structure:

    experiments/<exp_name>/
        images/
            generated samples per epoch
        models/
            generator checkpoints


10. Training Dynamics
---------------------
Typical training progression:

    Epoch 0–5     : texture learning
    Epoch 5–20    : knee structure emergence
    Epoch 20–50   : KL-specific structural variation
    Epoch 50–100  : texture refinement


---------------------------------------------------------
Outputs
---------------------------------------------------------

Generator checkpoints:
    experiments/<exp_name>/models/generator_epoch_X.pth

Monitoring samples:
    experiments/<exp_name>/images/


---------------------------------------------------------
Usage Example
---------------------------------------------------------

python src/train_conditional_wgan.py \
    --data_dir data/raw/train \
    --epochs 120 \
    --batch_size 64 \
    --latent_dim 128 \
    --num_classes 5 \
    --pretrained_gen experiments/wgan_gp/models/generator_epoch_49.pth


---------------------------------------------------------
Expected Outcome
---------------------------------------------------------

The model should learn to generate synthetic knee X-rays with realistic
anatomy while controlling osteoarthritis severity via KL labels.

The generated dataset can then be used for:

    • classifier augmentation
    • dataset balancing
    • robustness testing
    • generative modelling research


=========================================================
"""