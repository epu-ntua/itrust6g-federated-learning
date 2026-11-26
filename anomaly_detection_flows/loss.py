# use for model development (training.py, testing.py)

import torch

def vae_loss(recon_x, x, mu, logvar):
    criterion = torch.nn.MSELoss(reduction="mean")
    recon_loss = criterion(recon_x, x)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss
