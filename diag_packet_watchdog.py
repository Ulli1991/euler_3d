"""Run packet_experiment.py under a repeating faulthandler watchdog.

Every TIMEOUT seconds with no completion, every thread's Python traceback is
dumped to stderr (per rank), so a hang shows which line it is stuck on.
Usage: srun python -u diag_packet_watchdog.py TIMEOUT <packet_experiment args...>
"""
import faulthandler
import os
import runpy
import sys

timeout = float(sys.argv[1])
sys.argv = ["packet_experiment.py"] + sys.argv[2:]
rank = os.environ.get("SLURM_PROCID", "?")
sys.stderr.write(f"[r{rank}] watchdog every {timeout}s, args {sys.argv[1:]}\n"); sys.stderr.flush()
faulthandler.dump_traceback_later(timeout, repeat=True, exit=False)
runpy.run_path("packet_experiment.py", run_name="__main__")
faulthandler.cancel_dump_traceback_later()
sys.stderr.write(f"[r{rank}] finished\n")
