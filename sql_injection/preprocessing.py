import os
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Regex patterns
SQL_PATTERN = re.compile(r'\b(SELECT|INSERT|UPDATE|DELETE)\b')
SQL_EXTRACT = re.compile(r"'((?:SELECT|INSERT|UPDATE|DELETE).*?)'")
TIMESTAMP_EXTRACT = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]')
# Matches HTTP access log lines (with or without leading nanosecond timestamp prefix)
# Format: [outer_ts]  internal_ip - - [date] "METHOD /path" status size "referer" "UA" "external_ip"
HTTP_LINE = re.compile(
    r'(\d+\.\d+\.\d+\.\d+)\s+-\s+-\s+\[\d{2}/\w+/\d{4}.*?\]\s+"[A-Z]+ .+?"\s+\d+\s+\d+.*?"(\d+\.\d+\.\d+\.\d+)"\s*$'
)
# Nanosecond-precision outer timestamp (first field on each line)
OUTER_TS = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.\d+')


def parse_lines(file_path):
    """
    Parse all lines and return two structures:
      - sql_rows: list of dicts with keys: outer_ts, timestamp, sql, line_idx
      - http_map: dict mapping (second, line_idx) -> (internal_ip, external_ip)
        keyed by (second_str, line_idx) for direct lookup,
        and also http_by_second: dict second_str -> list of (line_idx, internal_ip, external_ip)
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    sql_rows = []
    http_by_second = {}  # second_str -> list of (line_idx, internal_ip, external_ip)

    for idx, line in enumerate(lines):
        line = line.rstrip('\n')

        # Extract outer timestamp (nanosecond precision, first field)
        outer_match = OUTER_TS.match(line)
        outer_second = outer_match.group(1) if outer_match else None

        # Check if this is an HTTP access log line
        http_match = HTTP_LINE.search(line)
        if http_match and outer_second:
            internal_ip = http_match.group(1)
            external_ip = http_match.group(2)
            http_by_second.setdefault(outer_second, []).append(
                (idx, internal_ip, external_ip)
            )

        # Check if this is a SQL line
        if SQL_PATTERN.search(line):
            ts_match = TIMESTAMP_EXTRACT.search(line)
            sql_match = SQL_EXTRACT.search(line)
            if sql_match and ts_match:
                sql = re.sub(r'\s+', ' ', sql_match.group(1)).strip()
                sql_rows.append({
                    'line_idx': idx,
                    'outer_second': outer_second,
                    'timestamp': ts_match.group(1),
                    'sql': sql,
                })

    return sql_rows, http_by_second, lines


def assign_ips(sql_rows, http_by_second, lines):
    """
    IP assignment strategy:
    1. If an HTTP line exists at the SAME second AND is the immediate
       neighbor (line_idx within ±1), use it directly.
    2. If an HTTP line exists at the same second (within the same
       request burst), use it via carry-forward within that second.
    3. Otherwise, leave as None (background/orphan queries).
    """
    internal_ips = []
    external_ips = []

    for row in sql_rows:
        idx = row['line_idx']
        second = row['outer_second']

        assigned_internal = None
        assigned_external = None

        if second and second in http_by_second:
            candidates = http_by_second[second]  # list of (line_idx, int_ip, ext_ip)

            # Priority 1: immediate neighbor (within 1 line)
            immediate = [(i, ii, ei) for (i, ii, ei) in candidates if abs(i - idx) <= 1]
            if immediate:
                # Pick closest
                closest = min(immediate, key=lambda x: abs(x[0] - idx))
                assigned_internal, assigned_external = closest[1], closest[2]
            else:
                # Priority 2: same second, carry-forward (pick the HTTP line
                # just before or just after within the same second burst)
                before = [(i, ii, ei) for (i, ii, ei) in candidates if i < idx]
                after = [(i, ii, ei) for (i, ii, ei) in candidates if i > idx]

                if before:
                    # Most recent HTTP line before this query
                    closest_before = max(before, key=lambda x: x[0])
                    assigned_internal, assigned_external = closest_before[1], closest_before[2]
                elif after:
                    # Next HTTP line after this query (same second)
                    closest_after = min(after, key=lambda x: x[0])
                    assigned_internal, assigned_external = closest_after[1], closest_after[2]
                # else: no HTTP line at all this second → remains None

        internal_ips.append(assigned_internal)
        external_ips.append(assigned_external)

    return internal_ips, external_ips


def preprocess_log_file(file_path, query_label, save_dir):
    sql_rows, http_by_second, lines = parse_lines(file_path)

    internal_ips, external_ips = assign_ips(sql_rows, http_by_second, lines)

    df = pd.DataFrame(sql_rows)[['timestamp', 'sql']]
    df['label'] = int(query_label)
    df['internal_ip'] = internal_ips
    df['external_ip'] = external_ips

    df = df.dropna(subset=['sql']).reset_index(drop=True)

    os.makedirs(save_dir, exist_ok=True)
    log_file_name = os.path.splitext(os.path.basename(file_path))[0] + ".csv"
    out_path = os.path.join(save_dir, log_file_name)
    df.to_csv(out_path, index=False)

    print(f"[{os.path.basename(file_path)}] {len(df)} SQL rows extracted. "
          f"IP coverage: {df['external_ip'].notna().sum()}/{len(df)} "
          f"({100 * df['external_ip'].notna().mean():.1f}%)")

    return df


def create_train_test_sets(benign_df_path,
                           injected_df_path,
                           save_dir,
                           num_clients,
                           test_size):
    os.makedirs(save_dir, exist_ok=True)

    benign_df = preprocess_log_file(benign_df_path, 0, save_dir)
    injected_df = preprocess_log_file(injected_df_path, 1, save_dir)

    # Train / test split (per class)
    benign_train, benign_test = train_test_split(benign_df, test_size=test_size, random_state=42, shuffle=True)
    injected_train, injected_test = train_test_split(injected_df, test_size=test_size, random_state=42, shuffle=True)

    # ── test.csv  (sql, label) ──────────────────────────────────────────────
    test_df = pd.concat([benign_test, injected_test], ignore_index=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

    test_no_ts = test_df[['sql', 'label']]
    test_no_ts.to_csv(os.path.join(save_dir, "test.csv"), index=False)

    # # ── test_with_timestamp.csv  (timestamp, sql, label) ───────────────────
    # test_df[['timestamp', 'sql', 'label']].to_csv(
    #     os.path.join(save_dir, "test_with_timestamp.csv"), index=False
    # )

    # ── test_enhanced.csv  (timestamp, sql, label, internal_ip, external_ip)
    test_df[['timestamp', 'sql', 'label', 'internal_ip', 'external_ip']].to_csv(
        os.path.join(save_dir, "test_enhanced.csv"), index=False
    )

    # ── training client splits  (sql, label) ───────────────────────────────
    train_df = pd.concat([benign_train, injected_train], ignore_index=True)
    train_df = train_df[['sql', 'label']].sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\ntrain shape: {train_df.shape}  |  test shape: {test_df.shape}")

    client_splits = np.array_split(train_df.index, num_clients)
    for i, idx_split in enumerate(client_splits):
        client_df = train_df.loc[idx_split]
        client_df.to_csv(os.path.join(save_dir, f"training_client{i + 1}.csv"), index=False)

    # Summary
    print(f"\ntest_enhanced.csv IP coverage:")
    enhanced = test_df[['timestamp', 'sql', 'label', 'internal_ip', 'external_ip']]
    print(f"  internal_ip filled: {enhanced['internal_ip'].notna().sum()}/{len(enhanced)}")
    print(f"  external_ip filled: {enhanced['external_ip'].notna().sum()}/{len(enhanced)}")
    print(f"  external_ip unique values: {sorted(enhanced['external_ip'].dropna().unique())}")

    return


# if __name__ == '__main__':
#     benign_df_path = ...
#     injected_df_path = ...
#     save_dir = ...
#     num_clients = 2
#     test_size = 0.2
#
#     create_train_test_sets(
#         benign_df_path,
#         injected_df_path,
#         save_dir,
#         num_clients,
#         test_size,
#     )