import torch
import numpy as np
from sklearn.metrics import f1_score, classification_report
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_mobilebert(
    dataloader,
    model,
    clf_report_dir_and_name=None
):
    model.to(device)
    model.eval()

    losses = []
    targets = []
    predictions = []

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            loss = criterion(logits, labels.long())

            losses.append(loss.item())

            preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(preds)
            targets.extend(labels.cpu().numpy())

    avg_loss = np.mean(losses)
    f1 = f1_score(targets, predictions, average="weighted", zero_division=True)
    f1_class = f1_score(targets, predictions, average=None, zero_division=True)

    if clf_report_dir_and_name is not None:
        clf_report = classification_report(
            targets, predictions, zero_division=True
        )
        clf_report_png(clf_report, clf_report_dir_and_name)

    return avg_loss, f1, f1_class

def clf_report_png(clf_report,
                               clf_report_dir_and_name):

    plt.figure(figsize=(5, 3))  # Adjust the figure size as needed
    plt.title('Classification Report')
    plt.axis('off')
    plt.text(0.5, 0.5, clf_report, {'fontsize': 9}, fontproperties='monospace',
             horizontalalignment='center', verticalalignment='center')
    plt.ylabel('Metrics')
    plt.xlabel('Classes')
    plt.tight_layout()
    plt.savefig(clf_report_dir_and_name)
    plt.close()

