def diffusion_loss(predicted_noise, target_noise):
    diff = predicted_noise - target_noise
    return (diff * diff).mean() # mse loss only
