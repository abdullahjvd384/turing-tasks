#!/bin/bash
pkill -f "python3 run_controls" ; sleep 1
docker ps -q | xargs -r docker kill > /dev/null
echo "containers=$(docker ps -q | wc -l) runners=$(pgrep -fc 'python3 run_controls')"
