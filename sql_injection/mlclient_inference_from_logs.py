"""
mlclient_inference_from_logs_v2.py
-----------------------------------
Converts a JSONL file (Splunk/SIEM-wrapped Frigate logs) into two CSVs:

  1. inference-ready CSV : timestamp | internal_ip | external_ip | sql
  2. results CSV         : same + Pred label | Pred conf | Pred label name

Input format (one JSON object per line):
    { "captured_at": "...", "raw": "<inner JSON string>", "rows": [] }
    inner JSON: { "_raw": "<actual Frigate log line>", "_time": "...", ... }

Only login queries are extracted (WHERE t1.username = ?).

Column conventions:
  - 'sql' in BOTH output CSVs contains the full peewee tuple string:
      'SELECT ... WHERE (username = ?) LIMIT ? OFFSET ?', ['admin', 1, 0]
  - The model receives only the raw username value internally (not the
    full tuple), consistent with the existing inference pipeline.

IP matching strategy:
  The HTTP response line is always timestamped AFTER the peewee query
  line in real time (the gap = request processing time, typically ~0.45s).
  Matching uses nanosecond timestamps: for each peewee line, find the
  HTTP line with the smallest positive time difference, within a
  MAX_WINDOW second window.

Self-contained: inference logic is inlined using the project's own
mobile_bert.py and dataloaders.py modules — no external dependency
on inference_from_csv.
"""

import re
import ast
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import MobileBertTokenizer, MobileBertForSequenceClassification
from torch.utils.data import Dataset, DataLoader


# ── Device ────────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_NAMES = {0: 'benign', 1: 'injected'}


# ── Regex patterns ────────────────────────────────────────────────────────────

# Nanosecond outer timestamp: group(1)=second-precision, group(2)=sub-second digits
OUTER_NS   = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.(\d+)')
TS_BRACKET = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]')

# Matches only peewee login queries
LOGIN_LINE = re.compile(r'peewee.*"t1"\."username" = \?')

# Captures the bound-parameter list after the SQL template
PARAMS_STR = re.compile(r"\?'\s*,\s*(\[.*\])\s*\)\s*$")

# Captures the full peewee tuple content: template + bound params list
# e.g. 'SELECT ... WHERE (username = ?) LIMIT ? OFFSET ?', ['admin', 1, 0]
PEEWEE_TUPLE = re.compile(r"\(('SELECT.*?'\s*,\s*\[.*?\])\s*\)", re.DOTALL)

HTTP_LINE = re.compile(
    r'(\d+\.\d+\.\d+\.\d+)\s+-\s+-\s+\[.*?\]\s+"[A-Z]+ .+?"\s+\d+\s+\d+.*?"(\d+\.\d+\.\d+\.\d+)"'
)

# Maximum time window (seconds) within which to search for a matching HTTP line
MAX_WINDOW = 2.0


# ── Model & inference ─────────────────────────────────────────────────────────

def load_model_with_weights(weights_path: str):
    """
    Load the pretrained MobileBERT SQLi model and apply FL-trained weights.

    Uses the same model architecture as mobile_bert.py:
      - Base: cssupport/mobilebert-sql-injection-detect
      - Weights: FL-aggregated state_dict saved by flower_server.py
    """
    model = MobileBertForSequenceClassification.from_pretrained(
        'cssupport/mobilebert-sql-injection-detect'
    )

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    return model


def run_inference(model, usernames: list, batch_size: int = 32):
    """
    Run MobileBERT inference on a list of username strings.

    Uses the same tokenizer as dataloaders.py: google/mobilebert-uncased

    Returns a DataFrame with columns:
      - Pred label      : 0 or 1
      - Pred conf       : softmax confidence (float)
      - Pred label name : 'benign' or 'injected'
    """
    tokenizer = MobileBertTokenizer.from_pretrained('google/mobilebert-uncased')

    class InferenceDataset(Dataset):
        def __init__(self, texts, tokenizer, max_length=96):
            self.encodings = tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors='pt',
            )

        def __len__(self):
            return self.encodings['input_ids'].shape[0]

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.encodings.items()}

    dataset = InferenceDataset(usernames, tokenizer)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs        = model(input_ids=input_ids, attention_mask=attention_mask)
            probs          = F.softmax(outputs.logits, dim=1).cpu().numpy()
            all_probs.append(probs)

    all_probs    = np.vstack(all_probs)
    pred_labels  = all_probs.argmax(axis=1)
    pred_confs   = all_probs.max(axis=1)
    pred_names   = [LABEL_NAMES[l] for l in pred_labels]

    return pd.DataFrame({
        'Pred label':      pred_labels,
        'Pred conf':       pred_confs,
        'Pred label name': pred_names,
    })


# ── Helpers ───────────────────────────────────────────────────────────────────

def unwrap_raw(line: str):
    """
    Unwrap one JSONL line to its plain Frigate log string.
    Returns the raw log string, or None on parse failure.
    """
    try:
        outer = json.loads(line)
        inner = json.loads(outer['raw'])
        return inner['_raw'].strip()
    except Exception:
        return None


def parse_ns_ts(raw_line: str):
    """
    Parse the nanosecond-precision outer timestamp from a raw Frigate log line
    and return it as a float (seconds since epoch).
    Returns None if the timestamp cannot be parsed.
    """
    m = OUTER_NS.match(raw_line)
    if not m:
        return None
    dt = datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
    return dt.timestamp() + int(m.group(2)) / 1e9


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_jsonl(file_path: str):
    """
    Parse a JSONL file and return:
      - sql_rows     : list of dicts with keys:
                         line_idx, ns_ts, timestamp, username, full_sql
      - http_entries : list of tuples (line_idx, ns_ts, internal_ip, external_ip)

    Only login peewee lines are collected.
    Background queries (reviewsegment, event, etc.) are ignored.
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    sql_rows     = []
    http_entries = []

    for idx, line in enumerate(lines):
        raw = unwrap_raw(line.strip())
        if not raw:
            continue

        # ── HTTP lines: collect for IP lookup ─────────────────────────────────
        http_match = HTTP_LINE.search(raw)
        if http_match:
            ts = parse_ns_ts(raw)
            if ts is not None:
                http_entries.append((idx, ts, http_match.group(1), http_match.group(2)))

        # ── Login peewee lines only ───────────────────────────────────────────
        if not LOGIN_LINE.search(raw):
            continue

        ts_match     = TS_BRACKET.search(raw)
        params_match = PARAMS_STR.search(raw)
        tuple_match  = PEEWEE_TUPLE.search(raw)

        if not (ts_match and params_match):
            continue

        try:
            params   = ast.literal_eval(params_match.group(1))
            username = str(params[0])
        except Exception:
            continue

        # Full peewee tuple string for display
        if tuple_match:
            full_sql = re.sub(r'\s+', ' ', tuple_match.group(1)).strip()
        else:
            full_sql = username  # fallback: should never happen

        ns_ts = parse_ns_ts(raw)

        sql_rows.append({
            'line_idx':  idx,
            'ns_ts':     ns_ts,
            'timestamp': ts_match.group(1),
            'username':  username,   # model input (never shown in output CSV)
            'full_sql':  full_sql,   # displayed in both output CSVs
        })

    return sql_rows, http_entries


# ── IP assignment ─────────────────────────────────────────────────────────────

def assign_ips(sql_rows, http_entries):
    """
    IP assignment strategy:

    The HTTP response line is timestamped AFTER the peewee query line
    in real time (the gap = request processing time, typically ~0.45s).

    For each peewee row, find the HTTP entry whose timestamp is:
      - after the peewee timestamp (positive difference)
      - within MAX_WINDOW seconds
      - the smallest such difference (closest response in time)

    Falls back to None if no HTTP line is found within the window.
    """
    internal_ips = []
    external_ips = []

    for row in sql_rows:
        peewee_ts = row['ns_ts']

        assigned_internal = None
        assigned_external = None

        if peewee_ts is not None:
            # HTTP lines that come after this query in real time
            after = [
                (i, h_ts, h_int, h_ext)
                for i, h_ts, h_int, h_ext in http_entries
                if 0 < (h_ts - peewee_ts) <= MAX_WINDOW
            ]
            if after:
                best = min(after, key=lambda x: x[1] - peewee_ts)
                assigned_internal = best[2]
                assigned_external = best[3]

        internal_ips.append(assigned_internal)
        external_ips.append(assigned_external)

    return internal_ips, external_ips


# ── Main entry point ──────────────────────────────────────────────────────────

def jsonl_to_inference_csv(jsonl_path: str, weights_path: str, output_dir: str = None):
    """
    Parse a JSONL-wrapped Frigate log file and produce two CSVs.

    Args:
        jsonl_path  : path to the input .txt / .jsonl file
        weights_path: path to FL-trained model weights (.pth)
        output_dir  : directory for output CSVs; defaults to same dir as input

    Output files (named after the input file):
        <stem>_inference_ready.csv   — timestamp | internal_ip | external_ip | sql
        <stem>_inference_results.csv — + Pred label | Pred conf | Pred label name

    Returns:
        (df_ready, df_results)
    """
    stem       = os.path.splitext(os.path.basename(jsonl_path))[0]
    output_dir = output_dir or os.path.dirname(os.path.abspath(jsonl_path))
    os.makedirs(output_dir, exist_ok=True)

    ready_path   = os.path.join(output_dir, f'{stem}_inference_ready.csv')
    results_path = os.path.join(output_dir, f'{stem}_inference_results.csv')

    # ── Step 1: parse JSONL → inference-ready CSV ─────────────────────────────
    sql_rows, http_entries = parse_jsonl(jsonl_path)

    if not sql_rows:
        print(f"[WARNING] No login queries found in {jsonl_path}. Output CSVs will be empty.")

    internal_ips, external_ips = assign_ips(sql_rows, http_entries)

    df_ready = pd.DataFrame({
        'timestamp':   [r['timestamp'] for r in sql_rows],
        'internal_ip': internal_ips,
        'external_ip': external_ips,
        'sql':         [r['full_sql']  for r in sql_rows],
    }).dropna(subset=['sql']).reset_index(drop=True)

    df_ready.to_csv(ready_path, index=False)
    print(f"[1/2] Inference-ready CSV saved → {ready_path}")
    print(f"      {len(df_ready)} login queries extracted | "
          f"IP coverage: {df_ready['external_ip'].notna().sum()}/{len(df_ready)} "
          f"({100 * df_ready['external_ip'].notna().mean():.1f}%)")

    # ── Step 2: load model & run inference ────────────────────────────────────
    # The model receives only the raw username values, not the full query.
    model = load_model_with_weights(weights_path)

    usernames = [r['username'] for r in sql_rows]
    df_pred   = run_inference(model, usernames)

    # Attach prediction columns to the full-query ready df
    df_results = df_ready.copy()
    df_results['Pred label']      = df_pred['Pred label'].values
    df_results['Pred conf']       = df_pred['Pred conf'].values
    df_results['Pred label name'] = df_pred['Pred label name'].values

    df_results.to_csv(results_path, index=False)
    print(f"[2/2] Inference results CSV saved → {results_path}")
    print(f"      Predicted injections: "
          f"{(df_results['Pred label'] == 1).sum()}/{len(df_results)}")

    return df_ready, df_results


# if __name__ == '__main__':
#
#     base_path    = ...
#     jsonl_path   = os.path.join(base_path, ...)
#     weights_path = os.path.join(base_path, ...)
#     output_dir   = os.path.join(base_path, ...)
#
#     df_ready, df_results = jsonl_to_inference_csv(jsonl_path, weights_path, output_dir)
#
#     print()
#     print('── Inference-ready sample ──')
#     print(df_ready.head(10).to_string())
#     print()
#     print('── Results sample ──')
#     print(df_results.to_string())
#     print(f"Predicted benign    : {(df_results['Pred label'] == 0).sum()}")
#     print(f"Predicted injections: {(df_results['Pred label'] == 1).sum()}")