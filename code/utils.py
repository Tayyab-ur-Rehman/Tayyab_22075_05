import os
import random

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid, save_image


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def denormalize(images):
    return (images.clamp(-1, 1) + 1) / 2













def save_forward_process(diffusion, image, output_path):
    image = image.unsqueeze(0).to(diffusion.device)
    steps = [
        0,
        diffusion.noise_steps // 4,
        diffusion.noise_steps // 2,
        (3 * diffusion.noise_steps) // 4,
        diffusion.noise_steps - 1,
    ]
    noisy_images = []
    for step in steps:
        t = torch.tensor([step], device=diffusion.device, dtype=torch.long)
        noisy, _ = diffusion.noise_images(image, t)
        noisy_images.append(denormalize(noisy.squeeze(0).cpu()))
    grid = make_grid(noisy_images, nrow=len(noisy_images))
    save_image(grid, output_path)


def save_loss_plot(losses, output_path):
    plt.figure(figsize=(8, 5))
    plt.plot(losses, color="blue")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_checkpoint(model, optimizer, config, epoch, output_path, class_names):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "image_size": config["image_size"],
            "timesteps": config["timesteps"],
            "base_channels": config["base_channels"], "time_dim": config["time_dim"],
            "class_names": class_names,
        },
        output_path,
    )
