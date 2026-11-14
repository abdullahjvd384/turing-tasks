cd "$(dirname "$0")"
while powershell -c "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -match 'jobs8' }" | grep -q jobs8; do sleep 30; done
../../../.venv/Scripts/python.exe runq.py 7 jobs9.txt
