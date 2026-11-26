"""
Single-terminal orchestrator for the MobileBERT SQL-injection federated
learning experiment.  Starts the Flower server, waits for it to bind its
port, then launches all clients in parallel.  Every subprocess stream is
prefixed and printed together so you can follow all components in one window.

Usage
-----
Edit the CONFIG block below to match your experiment settings.
No existing files are modified.
"""

import os
import sys
import time
import subprocess
import threading

# ─────────────────────────────────────────────
#  CONFIG  ←  edit this block for each run
# ─────────────────────────────────────────────

RUN_DIRECTORY         = ...
CLIENT_DATA_DIRECTORY = ...
TEST_DATA_PATH        = ...

# One entry per client — must match the CSV filenames in CLIENT_DATA_DIRECTORY
CLIENT_CSVS = [
    'training_client1.csv',
    'training_client2.csv',
]

LABELS_COL_NAME = 'label'
BATCH_SIZE      = 64
LR              = 1e-4
EPOCHS          = 3
ROUNDS          = 3

# Differential privacy (set both to None to disable)
DP_NOISE_MULTIPLIER    = None
DP_NUM_SAMPLED_CLIENTS = None

# How many seconds to wait for the server to bind its port before
# launching clients.  MobileBERT takes longer to load than a plain DNN,
# so this is set higher than the DNN orchestrator default.
SERVER_STARTUP_DELAY = 30   # seconds — increase if clients fail to connect

# Python interpreter (defaults to the one running this script)
PYTHON = sys.executable

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def stream_output(proc, label):
    """Forward a subprocess's stdout+stderr to the parent terminal, prefixed."""
    for line in iter(proc.stdout.readline, b''):
        sys.stdout.write(f'[{label}] {line.decode(errors="replace")}')
        sys.stdout.flush()


def build_server_script():
    """
    Inline Python that:
      1. loads MobileBERT
      2. calls flower_server.main()
    Each subprocess loads the model independently — no cross-process object sharing.
    """
    dp_noise   = repr(DP_NOISE_MULTIPLIER)
    dp_clients = repr(DP_NUM_SAMPLED_CLIENTS)
    project_dir = repr(os.path.dirname(os.path.abspath(__file__)))
    return f"""\
import sys
sys.path.insert(0, {project_dir})

from mobile_bert import load_model
from flower_server import main

model = load_model()

main(
    run_directory          = {repr(RUN_DIRECTORY)},
    test_data_path         = {repr(TEST_DATA_PATH)},
    model                  = model,
    rounds                 = {ROUNDS},
    dp_noise_multiplier    = {dp_noise},
    dp_num_sampled_clients = {dp_clients},
)
"""


def build_client_script(client_csv):
    """
    Inline Python that:
      1. loads MobileBERT
      2. calls flower_client.get_model()
    """
    project_dir = repr(os.path.dirname(os.path.abspath(__file__)))
    return f"""\
import sys
sys.path.insert(0, {project_dir})

from mobile_bert import load_model
from flower_client import get_model

model = load_model()

get_model(
    run_directory          = {repr(RUN_DIRECTORY)},
    client_data_directory  = {repr(CLIENT_DATA_DIRECTORY)},
    client_csv             = {repr(client_csv)},
    labels_col_name        = {repr(LABELS_COL_NAME)},
    model                  = model,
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
    procs   = []
    threads = []

    # ── 1. Start server ──────────────────────────────────────────────────
    print('[orchestrator] Starting FL server (loading MobileBERT — this may take a moment) …')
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

    print(f'[orchestrator] Waiting {SERVER_STARTUP_DELAY}s for server to load model and bind port …')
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

    # ── 3. Wait for server to finish ─────────────────────────────────────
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
    for p in procs[1:]:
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