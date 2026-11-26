"""
run_federated_exp.py  —  VAE anomaly-detection FL experiment orchestrator
─────────────────────────────────────────────────────────────────────────
Single-terminal launcher for the Flower federated learning experiment.
Starts the server, waits for it to bind its port, then launches all clients
in parallel.  Every subprocess's stdout/stderr is prefixed and written to the
same terminal so the full run is visible in one window.

Usage
─────
    python run_federated_exp.py

Edit the CONFIG block below to match your experiment.  INPUT_SIZE is read
automatically from feature_schema.json — do not set it manually.
"""

import json
import os
import subprocess
import sys
import threading
import time


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG  ←  edit this block for each run
# ─────────────────────────────────────────────────────────────────────────────

# Directory produced by preprocess.py
# (contains client_N_{train,val}.csv, test_benign.csv, feature_schema.json,
#  and the saved transformer .pkl files)
PREPROCESSED_DATA_DIR = ...

# Directory where this run's outputs will be saved
# (fl_model_weights.pth, fl_model_performance.pkl, per-client .pkl, config.txt)
RUN_DIRECTORY = ...

NUM_CLIENTS = 3

# Aggregation strategy: fedavg | fedavgm | fedprox | fedadagrad | fedyogi | fedadam
AGGREGATION = 'fedavgm'

ROUNDS     = 15
BATCH_SIZE = 256
LR         = 0.01
EPOCHS     = 5
LATENT_DIM = 3

# Differential privacy — set both to None to disable
DP_NOISE_MULTIPLIER    = None
DP_NUM_SAMPLED_CLIENTS = None

# Seconds to wait for the server to bind its port before launching clients.
# Increase on slow machines.
SERVER_STARTUP_DELAY = 4

# Python interpreter — defaults to the one running this script
PYTHON = sys.executable


# ─────────────────────────────────────────────────────────────────────────────
#  Auto-read INPUT_SIZE from feature_schema.json
#  (written by preprocess.py — keeps input_dim always in sync with the data)
# ─────────────────────────────────────────────────────────────────────────────

_schema_path = os.path.join(PREPROCESSED_DATA_DIR, 'feature_schema.json')
try:
    with open(_schema_path) as _f:
        _schema = json.load(_f)
    INPUT_SIZE = _schema['input_dim']
    print(f'[orchestrator] Read input_dim={INPUT_SIZE} from feature_schema.json')
except FileNotFoundError:
    raise FileNotFoundError(
        f"feature_schema.json not found at '{_schema_path}'.\n"
        "Run preprocess.py first to generate the preprocessed data directory."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def stream_output(proc, label):
    """Forward a subprocess's stdout+stderr to the parent terminal, prefixed."""
    for line in iter(proc.stdout.readline, b''):
        sys.stdout.write(f'[{label}] {line.decode(errors="replace")}')
        sys.stdout.flush()


def build_server_script():
    """Return a self-contained Python snippet that starts the Flower server."""
    return f"""\
import sys
sys.path.insert(0, {repr(os.path.dirname(os.path.abspath(__file__)))})
from flower_server import main
main(
    run_directory          = {repr(RUN_DIRECTORY)},
    test_data_path         = {repr(os.path.join(PREPROCESSED_DATA_DIR, 'test_benign.csv'))},
    input_size             = {INPUT_SIZE},
    latent_dim             = {LATENT_DIM},
    rounds                 = {ROUNDS},
    num_clients            = {NUM_CLIENTS},
    aggregation_scheme     = {repr(AGGREGATION)},
    dp_noise_multiplier    = {repr(DP_NOISE_MULTIPLIER)},
    dp_num_sampled_clients = {repr(DP_NUM_SAMPLED_CLIENTS)},
)
"""


def build_client_script(client_id: int):
    """Return a self-contained Python snippet that starts one Flower client."""
    train_csv = os.path.join(PREPROCESSED_DATA_DIR, f'client_{client_id}_train.csv')
    val_csv   = os.path.join(PREPROCESSED_DATA_DIR, f'client_{client_id}_val.csv')
    return f"""\
import sys
sys.path.insert(0, {repr(os.path.dirname(os.path.abspath(__file__)))})
from flower_client import get_model
get_model(
    run_directory    = {repr(RUN_DIRECTORY)},
    client_train_csv = {repr(train_csv)},
    client_val_csv   = {repr(val_csv)},
    client_id        = {client_id},
    input_size       = {INPUT_SIZE},
    latent_dim       = {LATENT_DIM},
    batch_size       = {BATCH_SIZE},
    lr               = {LR},
    epochs           = {EPOCHS},
)
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RUN_DIRECTORY, exist_ok=True)

    # ── Save experiment config ────────────────────────────────────────────────
    config_path = os.path.join(RUN_DIRECTORY, 'config.txt')
    with open(config_path, 'w') as f:
        f.write(f"aggregation            = {AGGREGATION}\n")
        f.write(f"rounds                 = {ROUNDS}\n")
        f.write(f"epochs                 = {EPOCHS}\n")
        f.write(f"batch_size             = {BATCH_SIZE}\n")
        f.write(f"lr                     = {LR}\n")
        f.write(f"input_size             = {INPUT_SIZE}\n")
        f.write(f"latent_dim             = {LATENT_DIM}\n")
        f.write(f"num_clients            = {NUM_CLIENTS}\n")
        f.write(f"dp_noise_multiplier    = {DP_NOISE_MULTIPLIER}\n")
        f.write(f"dp_num_sampled_clients = {DP_NUM_SAMPLED_CLIENTS}\n")
        f.write(f"preprocessed_data_dir  = {PREPROCESSED_DATA_DIR}\n")
    print(f'[orchestrator] Config saved → {config_path}')

    procs   = []   # all subprocesses, for clean shutdown on error/interrupt
    threads = []   # log-forwarding threads

    # ── 1. Start server ───────────────────────────────────────────────────────
    print('[orchestrator] Starting FL server …')
    server_proc = subprocess.Popen(
        [PYTHON, '-c', build_server_script()],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    procs.append(server_proc)

    t_server = threading.Thread(
        target=stream_output, args=(server_proc, 'SERVER'), daemon=True
    )
    t_server.start()
    threads.append(t_server)

    # Give the server time to bind the port before clients try to connect
    print(f'[orchestrator] Waiting {SERVER_STARTUP_DELAY}s for server to be ready …')
    time.sleep(SERVER_STARTUP_DELAY)

    if server_proc.poll() is not None:
        print('[orchestrator] ERROR: server process exited early — check output above.')
        sys.exit(1)

    # ── 2. Start clients in parallel ──────────────────────────────────────────
    for client_id in range(1, NUM_CLIENTS + 1):
        print(f'[orchestrator] Starting client {client_id} …')
        client_proc = subprocess.Popen(
            [PYTHON, '-c', build_client_script(client_id)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append(client_proc)

        t = threading.Thread(
            target=stream_output,
            args=(client_proc, f'CLIENT{client_id}'),
            daemon=True
        )
        t.start()
        threads.append(t)

    # ── 3. Wait for server to finish (exits after all rounds complete) ────────
    try:
        server_proc.wait()
    except KeyboardInterrupt:
        print('\n[orchestrator] Interrupted — terminating all processes …')
        for p in procs:
            try:
                p.terminate()
            except OSError:
                pass
        sys.exit(130)

    # ── 4. Wait for clients to finish ─────────────────────────────────────────
    for p in procs[1:]:   # procs[0] is the server, already done
        p.wait()

    # ── 5. Final status ───────────────────────────────────────────────────────
    server_rc  = server_proc.returncode
    client_rcs = [p.returncode for p in procs[1:]]

    print('\n' + '═' * 60)
    print(f'[orchestrator] Server exit code  : {server_rc}')
    for i, rc in enumerate(client_rcs, start=1):
        print(f'[orchestrator] Client {i} exit code : {rc}')

    if server_rc == 0 and all(rc == 0 for rc in client_rcs):
        print('[orchestrator] ✓ Federated learning run completed successfully.')
    else:
        print('[orchestrator] ✗ One or more processes exited with errors.')
        sys.exit(1)


# if __name__ == '__main__':
#     main()
