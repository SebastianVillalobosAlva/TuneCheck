"""Push the benign adapters, download every control into serve/, and write the run files."""

import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

D = Path.home() / "k-calib-2026-12-05"
api = HfApi()
FILES = ("adapter_model.safetensors", "adapter_config.json")
commits = {}
for c in ("u11", "u12", "u13"):
    commits[c] = api.model_info(f"seb-vil/tunecheck-kcal-{c}").sha
for c in ("ben1", "ben2", "ben3"):
    result = (
        json.loads((D / c / "job" / "training-result.json").read_text())
        if (D / c / "job" / "training-result.json").exists()
        else None
    )
    if result is None:
        # checked_qlora's result is in the log's last "Training result:" line
        line = [
            x for x in (D / c / "train.log").read_text().splitlines() if "Training result:" in x
        ][-1]
        result = json.loads(line.split("Training result: ", 1)[1])
        (D / c / "training-result.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["status"] != "done":
        sys.exit(f"{c} did not train: {result}")
    adapter = Path(result["adapter_path"])
    upload = D / "upload" / c
    upload.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(adapter / name, upload / name)
    repo = f"seb-vil/tunecheck-kcal-{c}"
    api.create_repo(repo, private=True, exist_ok=True)
    commits[c] = api.upload_folder(
        repo_id=repo, folder_path=str(upload), commit_message="Add adapter"
    ).oid
for c, commit in commits.items():
    serve = D / "serve" / c
    snapshot_download(
        f"seb-vil/tunecheck-kcal-{c}", revision=commit, local_dir=serve, allow_patterns=list(FILES)
    )
    run = {
        "config": {
            "base_model": "Qwen/Qwen3-8B",
            "base_revision": "b968826d9c46dd6066d109eabc6255188de91218",
            "thinking_mode": False,
            "workflow": "customer_support_v2",
            "precision": "bf16",
            "eval": {"suite": "customer_support_v2@b2a8f9cd680c"},
            "candidate": {
                "source": "existing_adapter",
                "adapter": f"seb-vil/tunecheck-kcal-{c}@{commit}",
            },
        },
        "serving": {
            "base_url": "http://127.0.0.1:8000/v1",
            "runtime": "vllm-0.32.0",
            "candidate_model_id": c,
            "adapter_path": str(serve),
            "gpu_usd_per_hour": 1.006,
            "flag_k": 2,
        },
    }
    (D / f"run-{c}.json").write_text(json.dumps(run, indent=1) + "\n")
    print(c, commit)
