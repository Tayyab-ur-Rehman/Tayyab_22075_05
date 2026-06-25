import os

import torch
from dataset import CLASS_NAMES, AnimalDiffusionDataset
from diffusion import Diffusion
from loss import diffusion_loss
from model import UNetDenoiser
from torch.utils.data import DataLoader
from torchvision.utils import save_image





from utils import (
    denormalize,
    save_checkpoint,
    save_forward_process,
    save_loss_plot,
    set_seed,
)











def train(config):
    set_seed(config["seed"])
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset = AnimalDiffusionDataset(
        root_dir=config["data_root"],   samples_per_class=20,
                types_per_sample=3,
        image_size=64,
    )

    dataloader = DataLoader(dataset,batch_size=8,
        shuffle=True,    num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )
    model = UNetDenoiser(
        base_channels=32, time_dim=config["time_dim"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    diffusion = Diffusion(
        noise_steps=config["timesteps"],beta_start=config["beta_start"],beta_end=config["beta_end"],img_size=64,
                     device=device  )
    lossez = []

    os.makedirs(config["model_dir"], exist_ok=True)
    os.makedirs(config["generated_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(config["forward_sample_path"]), exist_ok=True)

    first_image, _ = dataset[0]
    save_forward_process(diffusion, first_image, config["forward_sample_path"])

    for epoch in range(1, 100 + 1):
        running_loss = 0.0
        for images, _ in dataloader:
            images = images.to(device)
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            x_t, noise = diffusion.noise_images(images, t)
            predicted_noise = model(x_t, t)
            loss = diffusion_loss(predicted_noise, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = loss.item()
            losses.append(loss_value)
            running_loss += loss_value

        avg_epoch_loss = running_loss / max(len(dataloader), 1)
        print(f"Epoch [{epoch}/{config['epochs']}] Loss: {avg_epoch_loss:.6f}")

        if epoch % config["save_every"] == 0 or epoch == config["epochs"]:
            checkpoint_path = os.path.join(
                config["model_dir"], f"unet_diffusion_epoch_{epoch}.pth"
            )
            save_checkpoint(
                model, optimizer, config, epoch, checkpoint_path, config["class_names"]
            )
            sampled_images = diffusion.sample(model, n=config["num_generated_samples"])
            sampled_images = denormalize(sampled_images.cpu())
            save_image(
                sampled_images,
                os.path.join(config["generated_dir"], f"generated_epoch_{epoch}.png"),
                nrow=min(config["num_generated_samples"], 4),
            )

    save_loss_plot(lossez, config["loss_plot_path"])
    final_path = os.path.join(config["model_dir"], "unet_diffusion_final.pth")
    save_checkpoint(
        model, optimizer, config, 100, final_path, config["class_names"]
    )
    sampled_images = diffusion.sample(model, n=config["num_generated_samples"])
    sampled_images = denormalize(sampled_images.cpu())
    save_image(
        sampled_images,
        os.path.join(config["generated_dir"], "generated_final.png"),
        nrow=min(config["num_generated_samples"], 4),
    )
    return {
        "dataset_size": len(dataset),
        "missing_files": dataset.missing_files,
        "final_model_path": final_path,
        "losses": lossez,
        "devce": device,
    }