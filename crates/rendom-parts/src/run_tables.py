"""Calls `table(size, **with)` of one script for a list of jobs. Written by `rendom table make`."""
import json
import os
import runpy
import sys

sys.dont_write_bytecode = True
sys.path[0:1] = [os.path.dirname(os.path.abspath(sys.argv[1])), os.path.dirname(os.path.abspath(__file__))]
from rendom_table import write_rtab

jobs = json.load(sys.stdin)
sys.stdout = sys.stderr  # what the script prints is for people
make = runpy.run_path(sys.argv[1], run_name="rendom_table_script").get("table")
if make is None:
    sys.exit("the script has no function table(size, **with)")
for job in jobs:
    write_rtab(job["out"], make(job["size"], **job["with"]), script=os.path.basename(sys.argv[1]))
