# iTrust6G – Federated Learning Component

Federated learning (FL) models for network security, developed for the iTrust6G project. The component detects
attacks in network traffic flow records (e.g. from Argus) and SQL injection attempts in application logs. Models are
trained across several clients with [Flower](https://flower.ai/) and PyTorch, so raw data never leaves a client:
only model updates are shared and aggregated.

Every sub-component follows the same two stages:

1. **Development / training**: preprocess the data, split it across N clients and train a global model with
   federated learning (server and clients run as separate processes).
2. **Inference (ML client)**: apply the trained model to new, raw and unlabelled data.

## Components

| Folder | Task | Model |
|---|---|---|
| [`classification_flows`](classification_flows/README%20%28long%20version%29.md) | Multi-class classification of network flows (benign and attack types such as brute-force, DoS, netscan, SQLi) | DNN or LSTM |
| [`self_training_flows`](self_training_flows/README.md) | Semi-supervised fine-tuning of the flow classifier with pseudo-labels from unlabelled client data (FedTriNet) | DNN |
| [`anomaly_detection_flows`](anomaly_detection_flows/README.md) | Unsupervised anomaly detection on network flows, trained on benign traffic only | Variational autoencoder (VAE) |
| [`sql_injection`](sql_injection/README.md) | Binary detection of SQL injection in queries extracted from application logs | MobileBERT (fine-tuned) |

Each folder's README describes its inputs, outputs, options and how to run it. `self_training_flows` builds on the
data and model produced by `classification_flows` and uses its code directly, so keep the two folders side by side.

## Repository structure

```
.
├── classification_flows/       flow classification: preprocessing/, FL training, ML client
├── self_training_flows/        FedTriNet self-training of the flow classifier
├── anomaly_detection_flows/    VAE anomaly detection: preprocessing, FL training, threshold, ML client
├── sql_injection/              SQL injection detection: log parsing, FL training, ML client
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

Requirements: Python 3.12. The pinned PyTorch build in `requirements.txt` is the Linux CUDA 12 version.

```bash
pip install -r requirements.txt
```

Datasets and trained models are not included in the repository. File paths in the scripts are left as `...`
placeholders: set them before running, and uncomment the `if __name__ == '__main__':` block at the end of a script
where it is commented out (see the README of each folder).

## License

Copyright (C) 2024–2026 National Technical University of Athens (NTUA)

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program (see [LICENSE](LICENSE)).
If not, see <https://www.gnu.org/licenses/>.

SPDX-License-Identifier: GPL-3.0-or-later
