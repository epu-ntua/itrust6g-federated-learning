import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(dataloader,
             model,
             clf_report_dir_and_name=None):

    """
    - Currently, used during training/development to evaluate model over batch of labeled test data
    - The input test data should be pre-processed as per transformations learned during training
    - If clf_report_dir_and_name is given, then a classification report is saved as png image
    """

    model.to(device)
    model.eval()

    losses = []
    targets = []
    predictions = []

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in dataloader:
            data, labels = batch
            data, labels = data.to(device), labels.to(device)

            logits = model(data)  # batch logits
            loss = criterion(logits, labels.long())

            losses.append(loss.item())

            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            predictions.extend(preds)

            targets.extend(labels.cpu().numpy())

    loss = np.average(losses)
    acc = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, zero_division=True, average='weighted')
    # https://stats.stackexchange.com/questions/434002/why-does-the-weighted-f1-score-result-in-a-score-not-between-precision-and-rec
    f1_class = f1_score(targets, predictions, zero_division=True, average=None)

    if clf_report_dir_and_name is not None:

        clf_report = classification_report(targets,
                                           predictions,
                                           zero_division=True)
        clf_report_png(clf_report, clf_report_dir_and_name)

    return loss, acc, f1, f1_class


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

