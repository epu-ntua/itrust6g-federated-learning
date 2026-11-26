"""
run_federated.py
────────────────
Single-terminal orchestrator for the Flower federated learning experiment.
Starts the server, waits for it to be ready, then launches all clients in
parallel.  All stdout/stderr streams are prefixed and printed together so
you can follow every component in one terminal window.

Usage
-----
    python run_federated.py

Edit the CONFIG block below to match your experiment settings.
No existing files are modified.
"""

import subprocess
import threading
import time
import sys
import os

# ─────────────────────────────────────────────
#  CONFIG  ←  edit this block for each run
# ─────────────────────────────────────────────

RUN_DIRECTORY          = ...
CLIENT_DATA_DIRECTORY  = ...
TEST_DATA_PATH         = ...

# One entry per client — must match the CSV filenames in CLIENT_DATA_DIRECTORY
CLIENT_CSVS = [
    'training_client1.csv',
    'training_client2.csv',
    'training_client3.csv',
]

LABELS_COL_NAME  = 'Class Label'
# INPUT_SIZE and NUM_CLASSES are read from CLIENT_DATA_DIRECTORY (see below):
# number of feature columns of the first client CSV, and number of classes in class_mapping.txt
MODEL_TYPE       = 'dnn'       # 'dnn' or 'lstm'
AGGREGATION      = 'fedprox'   # fedavg | fedavgm | fedprox | fedadagrad | fedyogi | fedadam
ROUNDS           = 50
BATCH_SIZE       = 512
LR               = 0.005
EPOCHS           = 5

# Differential privacy (set both to None to disable)
DP_NOISE_MULTIPLIER   = None
DP_NUM_SAMPLED_CLIENTS = None

# How many seconds to wait for the server to bind its port before
# launching clients.  Increase if your machine is slow to start.
SERVER_STARTUP_DELAY = 4        # seconds

# Python interpreter to use (defaults to the one running this script)
PYTHON = sys.executable

# ─────────────────────────────────────────────
#  Derived from the preprocessing output (no need to edit)
# ─────────────────────────────────────────────

def read_input_size(data_dir, client_csv, labels_col_name):
    """Number of model features = columns of a client CSV minus label / StartTime."""
    with open(os.path.join(data_dir, client_csv)) as f:
        header = f.readline().strip().split(',')
    return len([c for c in header if c not in (labels_col_name, 'StartTime')])


def read_num_classes(data_dir):
    """Number of classes listed in class_mapping.txt (written by preprocessing)."""
    path = os.path.join(data_dir, 'class_mapping.txt')
    if not os.path.exists(path):
        raise FileNotFoundError(f'class_mapping.txt not found in {data_dir}')
    with open(path) as f:
        return sum(1 for line in f if ':' in line)


INPUT_SIZE  = read_input_size(CLIENT_DATA_DIRECTORY, CLIENT_CSVS[0], LABELS_COL_NAME)
NUM_CLASSES = read_num_classes(CLIENT_DATA_DIRECTORY)

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def stream_output(proc, label):
    """Forward a subprocess's stdout+stderr to the parent terminal, prefixed."""
    for line in iter(proc.stdout.readline, b''):
        sys.stdout.write(f'[{label}] {line.decode(errors="replace")}')
        sys.stdout.flush()


def build_server_script():
    """Return a self-contained Python snippet that calls flower_server.main()."""
    dp_noise    = repr(DP_NOISE_MULTIPLIER)
    dp_clients  = repr(DP_NUM_SAMPLED_CLIENTS)
    return f"""\
import sys
sys.path.insert(0, {repr(os.path.dirname(os.path.abspath(__file__)))})
from flower_server import main
main(
    run_directory          = {repr(RUN_DIRECTORY)},
    test_data_path         = {repr(TEST_DATA_PATH)},
    labels_col_name        = {repr(LABELS_COL_NAME)},
    input_size             = {INPUT_SIZE},
    num_classes            = {NUM_CLASSES},
    model_type             = {repr(MODEL_TYPE)},
    aggregation_scheme     = {repr(AGGREGATION)},
    rounds                 = {ROUNDS},
    dp_noise_multiplier    = {dp_noise},
    dp_num_sampled_clients = {dp_clients},
)
"""


def build_client_script(client_csv):
    """Return a self-contained Python snippet that calls flower_client.get_model()."""
    return f"""\
import sys
sys.path.insert(0, {repr(os.path.dirname(os.path.abspath(__file__)))})
from flower_client import get_model
get_model(
    run_directory          = {repr(RUN_DIRECTORY)},
    client_data_directory  = {repr(CLIENT_DATA_DIRECTORY)},
    client_csv             = {repr(client_csv)},
    labels_col_name        = {repr(LABELS_COL_NAME)},
    input_size             = {INPUT_SIZE},
    num_classes            = {NUM_CLASSES},
    model_type             = {repr(MODEL_TYPE)},
    batch_size             = {BATCH_SIZE},
    lr                     = {LR},
    epochs                 = {EPOCHS},
)
"""


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    os.makedirs(RUN_DIRECTORY, exist_ok=True)
    print(f'[config] INPUT_SIZE={INPUT_SIZE}, NUM_CLASSES={NUM_CLASSES} '
          f'(read from {CLIENT_DATA_DIRECTORY})')

    # Save experiment config
    config_path = os.path.join(RUN_DIRECTORY, 'config.txt')
    with open(config_path, 'w') as f:
        f.write(f"model_type             = {MODEL_TYPE}\n")
        f.write(f"aggregation            = {AGGREGATION}\n")
        f.write(f"rounds                 = {ROUNDS}\n")
        f.write(f"epochs                 = {EPOCHS}\n")
        f.write(f"batch_size             = {BATCH_SIZE}\n")
        f.write(f"lr                     = {LR}\n")
        f.write(f"input_size             = {INPUT_SIZE}\n")
        f.write(f"num_classes            = {NUM_CLASSES}\n")
        f.write(f"num_clients            = {len(CLIENT_CSVS)}\n")
        #f.write(f"seq_len                = {SEQ_LEN}\n") #at the moment manually set to 10
        f.write(f"dp_noise_multiplier    = {DP_NOISE_MULTIPLIER}\n")
        f.write(f"dp_num_sampled_clients = {DP_NUM_SAMPLED_CLIENTS}\n")
    print(f'[orchestrator] Config saved to {config_path}')

    procs   = []   # all subprocesses, for clean shutdown on error
    threads = []   # log-forwarding threads

    # ── 1. Start server ──────────────────────────────────────────────────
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

    # ── 2. Start clients in parallel ─────────────────────────────────────
    for idx, csv_name in enumerate(CLIENT_CSVS, start=1):
        print(f'[orchestrator] Starting client {idx} ({csv_name}) …')
        client_proc = subprocess.Popen(
            [PYTHON, '-c', build_client_script(csv_name)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append(client_proc)

        label = f'CLIENT{idx}'
        t = threading.Thread(
            target=stream_output, args=(client_proc, label), daemon=True
        )
        t.start()
        threads.append(t)

    # ── 3. Wait for server to finish (it exits after all rounds) ─────────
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

    # ── 4. Wait for clients to finish ────────────────────────────────────
    for p in procs[1:]:   # skip server (index 0)
        p.wait()

    # ── 5. Final status ──────────────────────────────────────────────────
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


if __name__ == '__main__':
    main()