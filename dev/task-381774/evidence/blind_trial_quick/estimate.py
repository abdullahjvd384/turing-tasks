import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import load, clean_returns, block_logrv, variogram
from model import fit_fou

BS = 30          # block length in minutes (13 blocks per trading day)
NDAYS_FIT = 5    # variogram lags used: up to 5 trading days

def estimate(path):
    p = load(path)
    r2c, s2 = clean_returns(p)
    per = 390 // BS
    y = block_logrv(r2c, s2, BS).reshape(-1, per)
    y = (y - y.mean(0)).ravel()          # remove residual time-of-day mean
    K = per * NDAYS_FIT
    V = variogram(y, K)
    th = fit_fou(V, np.arange(1, K + 1))
    return float(np.clip(th[2], 0.01, 0.99))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    H = estimate(os.path.join(a.data_dir, 'prices.csv.gz'))
    with open(a.output, 'w') as f:
        json.dump({'hurst': H}, f)
    print(H)
