#!/usr/bin/env python3
"""Run the frozen outer-development evaluation only after training succeeds."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil

p=argparse.ArgumentParser()
p.add_argument('--training-pid',type=int,required=True)
p.add_argument('--uored-data',type=Path,required=True)
p.add_argument('--noise-data',type=Path,required=True)
p.add_argument('--run',type=Path,required=True)
args=p.parse_args()
proc=psutil.Process(args.training_pid)
created=proc.create_time()
print(f'Watching training process {args.training_pid}',flush=True)
while True:
    try:
        current=psutil.Process(args.training_pid)
        if current.create_time()!=created or not current.is_running(): break
    except psutil.NoSuchProcess:
        break
    time.sleep(30)
marker=args.run/'TRAINING_COMPLETE.json'
if not marker.exists():
    print('Training ended without completion marker; no outer scoring.',flush=True)
    sys.exit(1)
if (args.run/'outer_development_predictions.json').exists():
    print('Outer development result already exists; retained.',flush=True)
    sys.exit(0)
script=Path(__file__).with_name('evaluate_uored_v2_grouped_baselines.py')
command=[sys.executable,'-u',str(script),'--uored-data',str(args.uored_data),
         '--noise-data',str(args.noise_data),'--run',str(args.run)]
print('Training completed; starting frozen outer development evaluation.',flush=True)
sys.exit(subprocess.call(command))
