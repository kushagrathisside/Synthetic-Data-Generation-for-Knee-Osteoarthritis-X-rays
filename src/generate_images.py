import torch
from gan_models import Generator
import cv2
import os
import argparse


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained generator checkpoint"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="../experiments/synthetic",
        help="Directory to save generated images"
    )

    parser.add_argument(
        "--num_images",
        type=int,
        default=5000,
        help="Total number of images to generate"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for generation"
    )

    parser.add_argument(
        "--latent_dim",
        type=int,
        default=256,
        help="Latent dimension used during training"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="cuda or cpu"
    )

    return parser.parse_args()


def main():

    args = parse_args()

    device = args.device

    G = Generator(args.latent_dim).to(device)

    G.load_state_dict(
        torch.load(args.model_path, map_location=device)
    )

    G.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    img_id = 0

    with torch.no_grad():

        for _ in range(args.num_images // args.batch_size):

            z = torch.randn(
                args.batch_size,
                args.latent_dim,
                1,
                1
            ).to(device)

            fake = G(z)

            fake = fake.detach().cpu().numpy()

            for i in range(args.batch_size):

                img = fake[i][0]

                img = (img + 1) / 2
                img = (img * 255).astype("uint8")

                cv2.imwrite(
                    f"{args.output_dir}/img_{img_id}.png",
                    img
                )

                img_id += 1

    print(f"Generated {img_id} images.")


if __name__ == "__main__":
    main()