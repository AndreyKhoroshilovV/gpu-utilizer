#!/bin/bash
# Hold a RUNNING allocation before srun exists, for the early drain test.
for attempt in {1..120}; do
    if [[ ! -e /home/tester/hold-prolog ]]; then exit 0; fi
    sleep 0.25
done
exit 1
