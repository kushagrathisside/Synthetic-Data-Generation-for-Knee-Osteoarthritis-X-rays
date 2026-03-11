import torch
import matplotlib.pyplot as plt
import os


def show_images(tensor):

    img = tensor.detach().cpu().numpy()[0][0]

    img = (img + 1) / 2

    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.show()


def save_generated_images(fake, epoch, save_dir="experiments"):

    os.makedirs(save_dir, exist_ok=True)

    grid = fake[:16].detach().cpu()

    fig, ax = plt.subplots(4, 4, figsize=(6, 6))

    k = 0

    for i in range(4):
        for j in range(4):

            img = grid[k][0]

            img = (img + 1) / 2

            ax[i, j].imshow(img, cmap="gray")
            ax[i, j].axis("off")

            k += 1

    save_path = os.path.join(save_dir, f"epoch_{epoch}.png")

    plt.savefig(save_path)
    plt.close()