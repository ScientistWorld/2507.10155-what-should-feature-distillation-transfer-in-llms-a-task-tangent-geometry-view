#!/bin/bash
# TEMPORARY (red-team iteration): run the bundled red-team job. Restored from git
# at the end of the iteration.
set -uo pipefail
cd /home/user
bash redteam/jobs/gpu_job.sh
