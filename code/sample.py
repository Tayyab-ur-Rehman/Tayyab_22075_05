import os



import torch
from diffusion import Diffusion
from model import UNetDenoiser
from torchvision.utils import save_image
from utils import denormalize








def generate_samples(checkpoint_path, output_path, num_samples=1, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = UNetDenoiser(
        base_channels=checkpoint.get("base_channels", 64),
        time_dim=checkpoint.get("time_dim", 256),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    diffusion = Diffusion(
        noise_steps=checkpoint.get("timesteps", 1000),
        img_size=checkpoint.get("image_size", 64),
        device=device,
    )
    images = diffusion.sample(model, n=num_samples)
    images = denormalize(images.cpu())
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_image(images, output_path, nrow=min(num_samples, 4))
    return output_path
