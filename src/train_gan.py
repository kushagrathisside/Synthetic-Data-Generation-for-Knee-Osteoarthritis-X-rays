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

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--exp_name", type=str, default="baseline")
    parser.add_argument("--latent_dim", type=int, default=100)

    return parser.parse_args()


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weights_init(m):

    classname = m.__class__.__name__

    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif classname.find("BatchNorm") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0)


def main():

    args = parse_args()

    set_seed()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.backends.cudnn.benchmark = True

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

    criterion = nn.BCELoss()

    opt_g = optim.Adam(
        G.parameters(),
        lr=0.0002,
        betas=(0.5, 0.999)
    )

    opt_d = optim.Adam(
        D.parameters(),
        lr=0.0001,
        betas=(0.5, 0.999)
    )

    for epoch in range(args.epochs):

        loop = tqdm(loader)

        for real, _ in loop:

            #real = real.to(device)
            real = real.to(device)
            real = real + 0.03 * torch.randn_like(real)

            batch = real.size(0)

            z = torch.randn(batch, args.latent_dim, 1, 1).to(device)

            fake = G(z)

            real_pred = D(real)
            fake_pred = D(fake.detach())

            #real_labels = torch.ones_like(real_pred)
            real_labels = torch.ones_like(real_pred) * 0.9
            fake_labels = torch.zeros_like(fake_pred)

            loss_real = criterion(real_pred, real_labels)
            loss_fake = criterion(fake_pred, fake_labels)

            loss_d = loss_real + loss_fake

            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            fake_pred = D(fake)

            gen_labels = torch.ones_like(fake_pred)

            loss_g = criterion(fake_pred, gen_labels)

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            loop.set_description(f"Epoch [{epoch}/{args.epochs}]")
            loop.set_postfix(
                loss_d=loss_d.item(),
                loss_g=loss_g.item()
            )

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