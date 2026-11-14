cd "$(dirname "$0")"
for f in claude__h5_lagdir claude__h1_fastlev claude__h4_fastlev claude__h5_fastlev claude__h1_fastlev2; do until [ -f out/$f.json ]; do sleep 10; done; done
../../../.venv/Scripts/python.exe runq.py 5 jobs3.txt
