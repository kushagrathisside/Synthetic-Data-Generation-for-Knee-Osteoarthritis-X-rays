import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KneeDataset
from gan_models import Generator, Discriminator
from utils import save_generated_images

from tqdm import tqdm
import argparse
import os
import random
import numpy as np


# -----------------------------
# CLI Arguments
# -----------------------------

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default="data/raw/train")

    parser.add_argument(
        "--enhancement",
        type=str,
        default="none",
        choices=[
            "none",
            "hist_eq",
            "clahe",
            "denoise",
            "sharpen",
            "unsharp"
        ]
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--exp_name", type=str, default="wgan_gp")

    return parser.parse_args()


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Weight Initialization
# -----------------------------

def weights_init(m):

    classname = m.__class__.__name__

    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# -----------------------------
# Gradient Penalty
# -----------------------------

def gradient_penalty(D, real, fake, device):

    batch_size = real.size(0)

    epsilon = torch.rand(batch_size, 1, 1, 1).to(device)

    interpolated = epsilon * real + (1 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = D(interpolated)

    gradient = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True
    )[0]

    gradient = gradient.view(gradient.size(0), -1)

    gradient_norm = gradient.norm(2, dim=1)

    gp = torch.mean((gradient_norm - 1) ** 2)

    return gp


# -----------------------------
# Training
# -----------------------------

def main():

    args = parse_args()

    set_seed()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Using device:", device)

    RESULT_DIR = f"experiments/{args.exp_name}"

    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(f"{RESULT_DIR}/images", exist_ok=True)
    os.makedirs(f"{RESULT_DIR}/models", exist_ok=True)

    dataset = KneeDataset(
        args.data_dir,
        enhancement=args.enhancement
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    G = Generator(args.latent_dim).to(device)
    D = Discriminator().to(device)

    G.apply(weights_init)
    D.apply(weights_init)

    opt_g = optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_d = optim.Adam(D.parameters(), lr=1e-4, betas=(0.0, 0.9))

    lambda_gp = 10
    critic_steps = 5

    fixed_noise = torch.randn(64, args.latent_dim, 1, 1).to(device)

    for epoch in range(args.epochs):

        loop = tqdm(loader)

        for i, (real, _) in enumerate(loop):

            real = real.to(device)
            batch_size = real.size(0)

            # ---------------------
            # Train Discriminator
            # ---------------------

            for _ in range(critic_steps):

                z = torch.randn(batch_size, args.latent_dim, 1, 1).to(device)

                fake = G(z)

                real_score = D(real).reshape(-1)
                fake_score = D(fake.detach()).reshape(-1)

                gp = gradient_penalty(D, real, fake, device)

                loss_d = (
                    -(torch.mean(real_score) - torch.mean(fake_score))
                    + lambda_gp * gp
                )

                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            # ---------------------
            # Train Generator
            # ---------------------

            z = torch.randn(batch_size, args.latent_dim, 1, 1).to(device)

            fake = G(z)

            loss_g = -torch.mean(D(fake))

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            loop.set_description(f"Epoch [{epoch}/{args.epochs}]")
            loop.set_postfix(
                loss_d=loss_d.item(),
                loss_g=loss_g.item()
            )

        with torch.no_grad():

            fake = G(fixed_noise)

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