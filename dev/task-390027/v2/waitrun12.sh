cd "$(dirname "$0")"
until [ $(ls out/*combo3*.json out/*combo4*.json 2>/dev/null | grep -v alt_ | wc -l) -ge 30 ]; do sleep 20; done
../../../.venv/Scripts/python.exe runq.py 7 jobs12.txt
