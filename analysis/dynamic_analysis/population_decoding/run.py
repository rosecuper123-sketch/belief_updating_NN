"""Restricted stage launcher; source snapshots retain original module layout."""
from pathlib import Path
import argparse,importlib,runpy,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'source'),str(ROOT/'source/formal_run_001'),str(ROOT/'source/src')]
TASKS={'decode': 'population_evidence', 'response': 'population_response', 'summarize': 'summarize_population'}
p=argparse.ArgumentParser(description='population_decoding')
p.add_argument('task',choices=TASKS)
args,rest=p.parse_known_args()
target=TASKS[args.task];name,_,function=target.partition(':')
module='formal_run_001.analysis.dynamic_analysis.checks.'+name
sys.argv=[module,*rest]
if function:getattr(importlib.import_module(module),function)()
else:runpy.run_module(module,run_name='__main__')
