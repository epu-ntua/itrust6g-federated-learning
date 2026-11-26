"""
model_utils.py
──────────────
Model architecture loading and weight restoration helpers (DNN only).
Used by run_self_training_FedTriNet.py. model_dnn.py is imported from
classification_flows (on sys.path via CLASSIFICATION_FLOWS_DIR).
"""

import torch

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def load_model(input_size, num_classes):
    """
    Instantiate the DNN architecture (model_dnn.py), randomly initialised.

    Parameters
    ----------
    input_size  : int    number of input features
    num_classes : int    number of output classes
    """
    from model_dnn import load_model as _load
    return _load(input_size, num_classes)


def load_weights(model, path):
    """
    Load saved state-dict weights into an already-instantiated model.

    Parameters
    ----------
    model : torch.nn.Module
    path  : str   path to a .pth file saved with torch.save(model.state_dict())

    Returns
    -------
    model : torch.nn.Module  with weights loaded, on device
    """
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model