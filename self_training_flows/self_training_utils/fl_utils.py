"""
fl_utils.py
───────────
Flower fine-tuning infrastructure for the self-training pipeline.

Builds and launches the server and client subprocesses for the (single)
fine-tuning FL session of the DNN, streams their output to the parent terminal,
and returns the path to the saved fine-tuned model weights.

All config values (MODEL_WEIGHTS_PATH, TEST_DATA_PATH, etc.) are
passed explicitly as parameters — this module holds no global state
and does not import run_self_training.py.
"""

import os
import sys
import time
import subprocess
import threading


# ── Output streaming ──────────────────────────────────────────────────────────

def stream_output(proc, label):
    """Forward a subprocess's stdout+stderr to the parent terminal, prefixed."""
    for line in iter(proc.stdout.readline, b''):
        sys.stdout.write(f'[{label}] {line.decode(errors="replace")}')
        sys.stdout.flush()


# ── Subprocess script builders ────────────────────────────────────────────────

def build_finetune_server_script(ft_run_dir,
                                  num_clients,
                                  lr,
                                  batch_size,
                                  model_weights_path,
                                  test_data_path,
                                  labels_col_name,
                                  input_size,
                                  num_classes,
                                  finetune_rounds,
                                  project_dir):
    """
    Return a self-contained Python script string that:
      1. Loads the FL model and injects the current weights as initial_parameters.
      2. Starts a Flower server on port 8181 with FedAvg.
      3. Saves the aggregated weights after training completes.

    Parameters
    ----------
    ft_run_dir         : str   directory where finetuned_model_weights.pth is saved
    num_clients        : int   expected number of FL clients
    lr                 : float fine-tuning learning rate (used only for logging here)
    batch_size         : int   (used only for logging here)
    model_weights_path : str   path to the pre-trained FL model weights
    test_data_path     : str
    labels_col_name    : str
    input_size         : int
    num_classes        : int
    finetune_rounds    : int
    project_dir        : str   inserted into sys.path inside the subprocess
    """
    return f"""\
import sys, torch, os
from collections import OrderedDict
sys.path.insert(0, {repr(project_dir)})
import flwr as fl
from flower_server import get_evaluate_fn, set_parameters
from model_dnn import load_model

model = load_model({input_size}, {num_classes})
state = torch.load({repr(model_weights_path)}, map_location='cpu')
model.load_state_dict(state)

weights            = [val.cpu().numpy() for _, val in model.state_dict().items()]
initial_parameters = fl.common.ndarrays_to_parameters(weights)

evaluate_fn = get_evaluate_fn(
    {repr(test_data_path)}, {repr(labels_col_name)},
    {repr(ft_run_dir)}, model, 'dnn'
)

def weighted_average(metrics):
    total = sum(n for n, _ in metrics)
    return {{"test_f1": sum(m["test_f1"] * n for n, m in metrics) / total}}

strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    min_fit_clients={num_clients},
    min_available_clients={num_clients},
    initial_parameters=initial_parameters,
    evaluate_fn=evaluate_fn,
    evaluate_metrics_aggregation_fn=weighted_average,
)

fl.server.start_server(
    server_address="localhost:8181",
    config=fl.server.ServerConfig(num_rounds={finetune_rounds}),
    strategy=strategy,
)

torch.save(model.state_dict(),
           os.path.join({repr(ft_run_dir)}, 'finetuned_model_weights.pth'))
print("Saved fine-tuned model weights.")
"""


def build_finetune_client_script(client_csv_path,
                                  lr,
                                  batch_size,
                                  labels_col_name,
                                  input_size,
                                  num_classes,
                                  finetune_epochs,
                                  project_dir):
    """
    Return a self-contained Python script string that:
      1. Loads the client's fine-tuning CSV.
      2. Connects to the Flower server on port 8181.
      3. Trains for finetune_epochs per FL round.

    Parameters
    ----------
    client_csv_path : str   path to this client's fine-tuning CSV
    lr              : float
    batch_size      : int
    labels_col_name : str
    input_size      : int
    num_classes     : int
    finetune_epochs : int
    project_dir     : str
    """
    return f"""\
import sys, torch
import pandas as pd
from collections import OrderedDict
from sklearn.model_selection import train_test_split
sys.path.insert(0, {repr(project_dir)})
import flwr as fl
from dataloaders import dataloader
from training import training
from loss_weights import loss_fct_weights
from testing import evaluate as evaluate_
from model_dnn import load_model

def set_parameters(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict  = OrderedDict({{k: torch.Tensor(v) for k, v in params_dict}})
    net.load_state_dict(state_dict, strict=True)

def get_parameters(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

df = pd.read_csv({repr(client_csv_path)})
if 'StartTime' in df.columns:
    df = df.drop(columns=['StartTime'])
X = df.drop(columns=[{repr(labels_col_name)}]).apply(pd.to_numeric, errors='coerce')
y = df[{repr(labels_col_name)}]

if len(y.unique()) >= 2:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
else:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42)

weights     = loss_fct_weights(y_train.values, {num_classes})
trainloader = dataloader(X_train, y_train, {batch_size}, shuffle=True)
valloader   = dataloader(X_val,   y_val,   {batch_size}, shuffle=False)
model       = load_model({input_size}, {num_classes})

class FTClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_parameters(model)
    def fit(self, parameters, config):
        set_parameters(model, parameters)
        training(trainloader, model, {lr}, {finetune_epochs},
                 weights, valloader)
        return get_parameters(model), len(trainloader.dataset), {{}}
    def evaluate(self, parameters, config):
        set_parameters(model, parameters)
        loss, acc, f1, _ = evaluate_(valloader, model)
        return float(loss), len(valloader.dataset), {{"test_f1": float(f1)}}

fl.client.start_client(
    server_address="localhost:8181",
    client=FTClient().to_client(),
)
"""


# ── FL session launcher ───────────────────────────────────────────────────────

def run_finetune_fl(all_client_csvs,
                    ft_run_dir,
                    lr,
                    batch_size,
                    model_weights_path,
                    test_data_path,
                    labels_col_name,
                    input_size,
                    num_classes,
                    finetune_epochs,
                    finetune_rounds,
                    server_startup_delay,
                    python_executable,
                    project_dir):
    """
    Spawn a Flower server + one client per CSV in all_client_csvs on port 8181.
    Streams all output to stdout, waits for completion, and returns the path
    to the saved fine-tuned weights.

    Parameters
    ----------
    all_client_csvs      : list[str]   ordered list of client fine-tuning CSVs
    ft_run_dir           : str         where finetuned_model_weights.pth is saved
    lr                   : float
    batch_size           : int
    model_weights_path   : str
    test_data_path       : str
    labels_col_name      : str
    input_size           : int
    num_classes          : int
    finetune_epochs      : int
    finetune_rounds      : int
    server_startup_delay : int   seconds to wait before launching clients
    python_executable    : str   sys.executable of the parent process
    project_dir          : str   classification_flows directory (flower_server,
                                 dataloaders, training, testing, model_dnn, ...)

    Returns
    -------
    ft_weights_path : str   path to finetuned_model_weights.pth
    """
    os.makedirs(ft_run_dir, exist_ok=True)
    num_clients = len(all_client_csvs)

    server_script = build_finetune_server_script(
        ft_run_dir, num_clients, lr, batch_size,
        model_weights_path, test_data_path, labels_col_name,
        input_size, num_classes, finetune_rounds, project_dir
    )

    procs   = []
    threads = []

    print(f'\n[fine-tune] Starting FL server  (lr={lr}, bs={batch_size}, agg=FedAvg) …')
    server_proc = subprocess.Popen(
        [python_executable, '-c', server_script],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    procs.append(server_proc)
    t = threading.Thread(
        target=stream_output, args=(server_proc, 'FT-SERVER'), daemon=True)
    t.start(); threads.append(t)

    print(f'[fine-tune] Waiting {server_startup_delay}s for server …')
    time.sleep(server_startup_delay)

    if server_proc.poll() is not None:
        raise RuntimeError(
            f'Fine-tuning server exited early '
            f'(lr={lr} bs={batch_size}). Check output above.'
        )

    for idx, csv_path in enumerate(all_client_csvs, start=1):
        client_script = build_finetune_client_script(
            csv_path, lr, batch_size, labels_col_name,
            input_size, num_classes, finetune_epochs, project_dir
        )
        p = subprocess.Popen(
            [python_executable, '-c', client_script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        procs.append(p)
        t = threading.Thread(
            target=stream_output, args=(p, f'FT-CLIENT{idx}'), daemon=True)
        t.start(); threads.append(t)

    server_proc.wait()
    for p in procs[1:]:
        p.wait()

    ft_weights = os.path.join(ft_run_dir, 'finetuned_model_weights.pth')
    if not os.path.exists(ft_weights):
        raise RuntimeError(
            f'finetuned_model_weights.pth not found '
            f'(lr={lr} bs={batch_size}).'
        )
    return ft_weights