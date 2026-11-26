import torch
import numpy as np
from sklearn.metrics import f1_score
from testing import evaluate


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def epoch_train(dataloader,
                model,
                weights,
                optimizer):

    """Train for 1 epoch"""

    model.to(device)
    model.train()

    losses = []
    targets = []
    predictions = []

    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))

    for step, batch in enumerate(dataloader):
        data, labels = batch
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(data)  # batch logits
        loss = criterion(logits, labels.long())

        loss.backward()  # back-propagate
        optimizer.step()  # update weights

        losses.append(loss.item())

        # Get the predicted class
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        predictions.extend(preds)

        targets.extend(labels.cpu().numpy())

    loss = np.average(losses)
    #recall = recall_score(targets, predictions, average='weighted', zero_division=True)
    #precision = precision_score(targets, predictions, average='weighted', zero_division=True)
    f1 = f1_score(targets, predictions, average='weighted', zero_division=True)

    return loss, f1


def training(train_dataloader,
             model,
             lr,
             n_epochs,
             weights,
             val_dataloader=None):

    # lists to store performance per epoch
    train_losses = []; train_f1s = []; val_losses=[]; val_f1s=[]

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=1,
                                                gamma=1)

    for epoch in range(n_epochs):

        train_loss, train_f1 = epoch_train(train_dataloader, model, weights, optimizer)
        train_losses.append(train_loss); train_f1s.append(train_f1)

        if val_dataloader:
            val_loss, val_acc, val_f1, _ = evaluate(val_dataloader, model)
            val_losses.append(val_loss); val_f1s.append(val_f1)
            print(f'epoch {epoch + 1} | training: loss {train_loss:.3f}, f1 {train_f1:.3f} | validation: loss {val_loss:.3f}, acc {val_acc:.3f}, f1 {val_f1:.3f}')
        else:
            print(f'epoch {epoch + 1} | training: loss {train_loss:.3f}, f1 {train_f1:.3f}')

        scheduler.step() # Update learning rate (for next epoch)

    if val_dataloader:
        return train_losses, train_f1s, val_losses, val_f1s, model
    else:
        return train_losses, train_f1s, model
