"""Restricted stage launcher; source snapshots retain original module layout."""
from pathlib import Path
import argparse,importlib,runpy,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'source'),str(ROOT/'source/formal_run_001'),str(ROOT/'source/src')]
TASKS={'causal': 'followup_causal', 'large_dose': 'large_dose', 'natural_scale': 'natural_D_scale', 'summarize_large_dose': 'summarize_large_dose', 'causal_pairs': 'summarize_followup:causal_pairs'}
p=argparse.ArgumentParser(description='null_perturbation')
p.add_argument('task',choices=TASKS)
args,rest=p.parse_known_args()
target=TASKS[args.task];name,_,function=target.partition(':')
module='formal_run_001.analysis.dynamic_analysis.checks.'+name
sys.argv=[module,*rest]
if function:getattr(importlib.import_module(module),function)()
else:runpy.run_module(module,run_name='__main__')
