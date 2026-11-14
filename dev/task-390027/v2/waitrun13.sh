cd "$(dirname "$0")"
until [ $(ls out/alt_*combo*.json 2>/dev/null | wc -l) -ge 12 ]; do sleep 20; done
../../../.venv/Scripts/python.exe runq.py 7 jobs13.txt
