#!/usr/bin/env python3
"""Start the grouped result audit after the evaluation watcher exits."""
import argparse
import subprocess
import sys
import time
from pathlib import Path
import psutil

p=argparse.ArgumentParser()
p.add_argument('--watcher-pid',type=int,required=True)
p.add_argument('--uored-data',type=Path,required=True)
p.add_argument('--run',type=Path,required=True)
args=p.parse_args()
proc=psutil.Process(args.watcher_pid)
created=proc.create_time()
print(f'Watching evaluation coordinator {args.watcher_pid}',flush=True)
while True:
    try:
        current=psutil.Process(args.watcher_pid)
        if current.create_time()!=created or not current.is_running(): break
    except psutil.NoSuchProcess:
        break
    time.sleep(30)
if not (args.run/'outer_development_predictions.json').exists():
    print('No completed evaluation; audit not started.',flush=True)
    sys.exit(1)
if (args.run/'outer_development_audit.json').exists():
    print('Audit already exists; retained.',flush=True)
    sys.exit(0)
script=Path(__file__).with_name('audit_uored_v2_grouped_results.py')
command=[sys.executable,'-u',str(script),'--uored-data',str(args.uored_data),'--run',str(args.run)]
print('Evaluation completed; starting grouped audit.',flush=True)
sys.exit(subprocess.call(command))
