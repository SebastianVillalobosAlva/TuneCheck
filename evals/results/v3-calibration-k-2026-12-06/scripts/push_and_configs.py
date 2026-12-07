"""Push the two v3 benign adapters, download every control into serve/, write the run files.

Controls: u11 u12 u13 (the v2 zero adapters, same weights, pulled from their Hub repos),
ben2v3 and ben3v3 (trained here). ben1v3 is Verness's adapter, already local.
"""

import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

D = Path.home() / "v3-cal-2026-12-06"
api = HfApi()
FILES = ("adapter_model.safetensors", "adapter_config.json")
commits = {
    "u11": ("seb-vil/tunecheck-kcal-u11", "50f46e5cf1815c83d544e9760088a05852e0b5c2"),
    "u12": ("seb-vil/tunecheck-kcal-u12", "ba73c51f94ac585f0263b705720f8fdf5da7b01f"),
    "u13": ("seb-vil/tunecheck-kcal-u13", "ebf42f4222e5dfb021cf46913f790dd34017eb59"),
}
for c in ("ben2v3", "ben3v3"):
    result = json.loads((D / c / "job" / "training-result.json").read_text())
    if result["status"] != "done":
        sys.exit(f"{c} did not train: {result}")
    (D / c / "training-result.json").write_text(json.dumps(result, indent=2) + "\n")
    upload = D / "upload" / c
    upload.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(Path(result["adapter_path"]) / name, upload / name)
    repo = f"seb-vil/tunecheck-v3-{c[:-2]}"
    api.create_repo(repo, private=True, exist_ok=True)
    oid = api.upload_folder(repo_id=repo, folder_path=str(upload), commit_message="Add adapter").oid
    commits[c] = (repo, oid)
for c, (repo, commit) in commits.items():
    serve = D / "serve" / c
    snapshot_download(repo, revision=commit, local_dir=serve, allow_patterns=list(FILES))
    run = {
        "config": {
            "base_model": "Qwen/Qwen3-8B",
            "base_revision": "b968826d9c46dd6066d109eabc6255188de91218",
            "thinking_mode": False,
            "workflow": "customer_support_v2",
            "precision": "bf16",
            "eval": {"suite": "customer_support_v2@b2a8f9cd680c"},
            "candidate": {"source": "existing_adapter", "adapter": f"{repo}@{commit}"},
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
    print(c, repo, commit)
