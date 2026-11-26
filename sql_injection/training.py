import torch
import numpy as np
from sklearn.metrics import f1_score
#from transformers import AdamW
from testing import evaluate_mobilebert


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def epoch_train_mobilebert(
    dataloader,
    model,
    weights,
    optimizer
):
    """Train MobileBERT for 1 epoch"""

    model.to(device)
    model.train()

    losses = []
    targets = []
    predictions = []

    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))

    for batch in dataloader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        loss = criterion(logits, labels.long())

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        predictions.extend(preds)
        targets.extend(labels.cpu().numpy())

    avg_loss = np.mean(losses)
    f1 = f1_score(targets, predictions, average="weighted", zero_division=True)

    return avg_loss, f1


def training_mobilebert(
    train_dataloader,
    model,
    lr,
    n_epochs,
    weights,
    val_dataloader=None
):
    train_losses = []
    train_f1s = []
    val_losses = []
    val_f1s = []

    #optimizer = torch.optim.AdamW(model.parameters(), lr=lr) #only for central training
    optimizer = torch.optim.SGD(model.parameters(), lr=lr) #for federated training

    for epoch in range(n_epochs):

        train_loss, train_f1 = epoch_train_mobilebert(
            train_dataloader,
            model,
            weights,
            optimizer
        )

        train_losses.append(train_loss)
        train_f1s.append(train_f1)

        if val_dataloader is not None:
            val_loss, val_f1, _ = evaluate_mobilebert(val_dataloader, model)
            val_losses.append(val_loss)
            val_f1s.append(val_f1)

            print(
                f"epoch {epoch+1} | "
                f"training: loss {train_loss:.3f}, f1 {train_f1:.2f} | "
                f"validation: loss {val_loss:.3f}, f1 {val_f1:.2f}"
            )
        else:
            print(
                f"epoch {epoch+1} | "
                f"training: loss {train_loss:.3f}, f1 {train_f1:.2f}"
            )

    if val_dataloader is not None:
        return train_losses, train_f1s, val_losses, val_f1s, model
    else:
        return train_losses, train_f1s, model
