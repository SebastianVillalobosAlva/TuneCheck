"""Choose k from the six calibration controls with Audit's choose_k (PR #213), and save it.

    uv run python choose_k_calib.py <runs dir> <controls.json> <out kchoice.json>

controls.json maps control id to [kind, run id, label]; label is null for unchanged reruns.
"""

import json
import logging
import sys
from pathlib import Path

from tunecheck.audit import ControlRun, choose_k

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
runs_dir, controls_file, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
controls = json.loads(controls_file.read_text())
runs = [
    ControlRun(control_id=cid, kind=kind, run_dir=runs_dir / run_id / "audit", label=label)
    for cid, (kind, run_id, label) in controls.items()
]
choice = choose_k(runs, final_suite_ref="customer_support_v2@9e284500ceec")
out.write_text(choice.model_dump_json(indent=2) + "\n")
print(f"k={choice.k} noise_floor={choice.noise_floor} most_lost={choice.most_lost_by_benign}")
