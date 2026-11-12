cd "$(dirname "$0")/.."
for h in 2 5; do PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 ../../.venv/Scripts/python.exe runfit.py v2/hiddenview/hidden_$h v2/fits/alt_b/hidden_$h.json alt_b > v2/altb_try_$h.log 2>&1 & done; wait
