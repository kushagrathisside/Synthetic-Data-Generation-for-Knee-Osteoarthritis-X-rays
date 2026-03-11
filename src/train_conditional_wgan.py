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


# ---------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------
# Gradient Penalty
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Main Training
# ---------------------------------------------------------

def main():

    args = parse_args()

    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    RESULT_DIR = f"experiments/{args.exp_name}"

    os.makedirs(f"{RESULT_DIR}/images", exist_ok=True)
    os.makedirs(f"{RESULT_DIR}/models", exist_ok=True)

    # -----------------------------------------------------
    # Dataset
    # -----------------------------------------------------

    dataset = KneeDataset(args.data_dir)

    print("Dataset size:", len(dataset))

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

    # -----------------------------------------------------
    # Models
    # -----------------------------------------------------

    G = Generator(args.latent_dim, args.num_classes).to(device)
    D = Discriminator(args.num_classes).to(device)

    # -----------------------------------------------------
    # Load Pretrained Generator
    # -----------------------------------------------------

    if args.pretrained_gen is not None:

        print("Loading pretrained generator:", args.pretrained_gen)

        state_dict = torch.load(
            args.pretrained_gen,
            map_location=device
        )

        model_dict = G.state_dict()

        # remove incompatible layer
        state_dict = {
            k: v for k, v in state_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }

        model_dict.update(state_dict)
        G.load_state_dict(model_dict)
    # -----------------------------------------------------
    # Optimizers
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # Monitoring Samples (Structured KL rows)
    # -----------------------------------------------------

    fixed_noise = torch.randn(
        64,
        args.latent_dim,
        1,
        1,
        device=device
    )

    fixed_labels = torch.tensor(
        [0]*13 + [1]*13 + [2]*13 + [3]*13 + [4]*12,
        device=device
    )

    lambda_gp = 10

    # -----------------------------------------------------
    # Training Loop
    # -----------------------------------------------------

    for epoch in range(args.epochs):

        loop = tqdm(loader)

        for real, labels in loop:

            real = real.to(device)
            labels = labels.to(device)

            batch = real.size(0)

            # -----------------------------------------
            # Train Critic
            # -----------------------------------------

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

            # -----------------------------------------
            # Train Generator
            # -----------------------------------------

            z = torch.randn(batch, args.latent_dim, 1, 1, device=device)

            fake = G(z, labels)

            loss_g = -torch.mean(D(fake, labels))

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            loop.set_description(f"Epoch [{epoch}/{args.epochs}]")

            wasserstein = torch.mean(critic_real) - torch.mean(critic_fake)

            loop.set_postfix(
                D_loss=f"{loss_d.item():.3f}",
                G_loss=f"{loss_g.item():.3f}",
                W=f"{wasserstein.item():.3f}",
                GP=f"{gp.item():.3f}"
            )

        # -------------------------------------------------
        # Save Monitoring Images
        # -------------------------------------------------

        with torch.no_grad():

            fake = G(fixed_noise, fixed_labels)

            save_generated_images(
                fake,
                epoch,
                save_dir=f"{RESULT_DIR}/images"
            )

        # -------------------------------------------------
        # Save Model
        # -------------------------------------------------

        torch.save(
            G.state_dict(),
            f"{RESULT_DIR}/models/generator_epoch_{epoch}.pth"
        )

    print("Training finished.")


# ---------------------------------------------------------
# Run
# ---------------------------------------------------------

if __name__ == "__main__":
    main()