cd "$(dirname "$0")"
while powershell -c "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -match 'jobs(9|10)' }" | grep -q jobs; do sleep 30; done
../../../.venv/Scripts/python.exe runq.py 7 jobs11.txt
