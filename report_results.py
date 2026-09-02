"""Aggregate Point-Robot progress.csv files and compare with the paper (Table 1, Tables 6/7).

Usage: uv run python report_results.py --glob './logs/point-robot/classifier_mix_z0_hvar_weighted/seed*/progress.csv'
"""
import argparse
import glob

import numpy as np
import pandas as pd

# Point-Robot, uncertainty penalty alpha = 10 (hvar_punish_w in configs/point-robot.json).
# zero-shot = first episode (z = 0), one-shot = second episode (inferred z).
PAPER = {
    'CLASSIFIER': {'one_shot': (-9.27, 0.69), 'zero_shot': (-17.68, 0.49)},
    'FOCAL': {'one_shot': (-11.20, 0.77), 'zero_shot': (-11.57, 0.76)},
    # one-shot from Table 5 (release config alpha=2); zero-shot from Table 7 at
    # alpha=1, the closest tabulated setting (alpha=2 is not in Table 7)
    'UNICORN': {'one_shot': (-10.06, 1.27), 'zero_shot': (-17.95, 1.32)},
    'CLASSIFIER-Naive-z0': {'one_shot': (-13.30, 1.00)},
    'CLASSIFIER-Random': {'one_shot': (-10.04, 0.78)},
    'CLASSIFIER-Mean': {'one_shot': (-9.89, 0.35)},
}

METRICS = {
    'zero_shot': 'first_OnlineReturn_all_test_tasks',
    'one_shot': 'second_OnlineReturn_all_test_tasks',
    'one_shot_random': 'second_OnlineReturn_all_test_tasks_random',
    'offline_ctx': 'Average_OfflineReturn_all_test_tasks',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='./logs/point-robot/classifier_mix_z0_hvar_weighted/seed*/progress.csv')
    ap.add_argument('--paper_key', default='CLASSIFIER')
    ap.add_argument('--last_n', type=int, default=5, help='average over the last N eval epochs')
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        raise FileNotFoundError(args.glob)
    rows = []
    for f in files:
        df = pd.read_csv(f)
        # a reused pool worker can append a later seed's rows; keep the first run only
        resets = np.flatnonzero(np.diff(df['Epoch'].values) < 0)
        if len(resets):
            df = df.iloc[:resets[0] + 1]
        row = {'file': f, 'epochs': len(df)}
        for name, col in METRICS.items():
            if col in df:
                row[name + '_last'] = df[col].iloc[-1]
                row[name + f'_last{args.last_n}'] = df[col].tail(args.last_n).mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(table.to_string(index=False))

    print(f'\nacross {len(files)} seed(s), paper key {args.paper_key}:')
    paper = PAPER.get(args.paper_key, {})
    for name in ('zero_shot', 'one_shot'):
        for suffix in ('_last', f'_last{args.last_n}'):
            col = name + suffix
            if col not in table:
                continue
            m, s = table[col].mean(), table[col].std(ddof=0)
            ref = paper.get(name)
            ref_s = f'   paper {ref[0]:.2f} +- {ref[1]:.2f}' if ref else ''
            print(f'  {col:20s} {m:8.2f} +- {s:5.2f}{ref_s}')


if __name__ == '__main__':
    main()
