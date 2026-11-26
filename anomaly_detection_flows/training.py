import torch
import numpy as np
from testing import evaluate
from loss import vae_loss

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def epoch_train(dataloader, model, optimizer):
    model.to(device)
    model.train()
    losses = []
    for batch in dataloader:
        data = batch[0].to(device)
        optimizer.zero_grad()
        if getattr(model, "is_vae", False):
            recon, mu, logvar = model(data)
            loss = vae_loss(recon, data, mu, logvar)
        else:
            preds = model(data)
            loss = torch.nn.functional.mse_loss(preds, data)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)


def training(train_dataloader,
             model,
             lr,
             n_epochs,
             val_dataloader):
    """
    Train the model for n_epochs and evaluate on val_dataloader each epoch.
    Uses SGD as the local optimizer.
    """

    train_loss_history = []
    val_loss_history   = []

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        epoch_train_loss = epoch_train(train_dataloader, model, optimizer)
        train_loss_history.append(epoch_train_loss)

        epoch_val_losses = evaluate(val_dataloader, model)
        epoch_val_loss   = np.average(epoch_val_losses)
        val_loss_history.append(epoch_val_loss)

        print(
            f'epoch {epoch + 1}/{n_epochs} | '
            f'train loss {epoch_train_loss:.4f} | '
            f'val loss {epoch_val_loss:.4f}'
        )

    return train_loss_history, val_loss_history, model