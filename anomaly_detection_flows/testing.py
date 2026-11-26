import torch
from loss import vae_loss

# Fixed: was "cuda" (no index) while training.py used "cuda:0" — now consistent
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def evaluate(dataloader, model):
    model.to(device)
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in dataloader:
            data = batch[0].to(device)
            if getattr(model, "is_vae", False):
                recon, mu, logvar = model(data)
                loss = vae_loss(recon, data, mu, logvar)
            else:
                preds = model(data)
                loss = torch.nn.MSELoss(reduction="mean")(preds, data)
                # loss = torch.nn.functional.mse_loss(preds, data, reduction="mean")
            losses.append(loss.item())
    return losses