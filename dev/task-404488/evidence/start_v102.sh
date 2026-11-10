#!/bin/bash
# Run from Git Bash on the Windows host: starts the v1.0.2 Docker re-validation in the background.
# stream A = image build + offline oracle + verifier runs 1-3; stream R = runs 4-5 (after the oracle);
# chained stream B = controls, alternatives live, fault probes, read-only probe, regeneration (after A and R).
# Two verifier streams at most; nothing else CPU-heavy may run on the machine (the reference has a 540-s guard).
EV=$(cd "$(dirname "$0")" && pwd)
WEV="/mnt$EV"
cd "$EV" || exit 1
mkdir -p logs/final
: > streamA.out; : > streamR.out; : > streamB.out
MSYS_NO_PATHCONV=1 nohup wsl.exe -d Ubuntu-24.04 -- bash "$WEV/dockerA.sh" > streamA.out 2>&1 &
sleep 5
MSYS_NO_PATHCONV=1 nohup wsl.exe -d Ubuntu-24.04 -- bash "$WEV/dockerR.sh" > streamR.out 2>&1 &
MSYS_NO_PATHCONV=1 nohup wsl.exe -d Ubuntu-24.04 -- bash "$WEV/chainB.sh" > streamB.out 2>&1 &
echo "started; follow streamA.out / streamR.out / streamB.out (B ends with 'STREAM B DONE')"
