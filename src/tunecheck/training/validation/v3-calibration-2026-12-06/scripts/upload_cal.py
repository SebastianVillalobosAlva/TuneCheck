"""Upload the five v3 calibration adapters to private Hub repos, download each commit back,
check the bytes, and write run-<id>.json like run-ben1v3.json. Run after the token is back."""

import filecmp
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

D = Path.home() / "v3-2026-12-06"
TOKEN = (Path.home() / ".hf-verness/token").read_text().strip()
FILES = ("adapter_model.safetensors", "adapter_config.json")
SRC = {
    "ben2v3": ("Verness/tunecheck-v3cal-ben2", D / "ben2v3/job/checkpoints/step-001200/adapter"),
    "ben3v3": ("Verness/tunecheck-v3cal-ben3", D / "ben3v3/job/checkpoints/step-001200/adapter"),
    "u21v3": ("Verness/tunecheck-v3cal-u21", D / "adapters-repo/u21v3"),
    "u22v3": ("Verness/tunecheck-v3cal-u22", D / "adapters-repo/u22v3"),
    "u23v3": ("Verness/tunecheck-v3cal-u23", D / "adapters-repo/u23v3"),
}
template = json.loads((D / "run-ben1v3.json").read_text())
api = HfApi(token=TOKEN)
out = {}
for cid, (repo, src) in SRC.items():
    if (D / f"run-{cid}.json").exists():
        sys.exit(f"run-{cid}.json exists; refusing to overwrite")
    api.create_repo(repo, private=True, exist_ok=False)
    for f in FILES:
        assert (src / f).is_file(), src / f
    info = api.upload_folder(
        folder_path=str(src),
        repo_id=repo,
        allow_patterns=list(FILES),
        commit_message="v3 calibration control (#241)",
    )
    commit = info.oid
    dest = D / "serve" / cid
    snapshot_download(
        repo, revision=commit, local_dir=str(dest), token=TOKEN, allow_patterns=list(FILES)
    )
    same = all(filecmp.cmp(src / f, dest / f, shallow=False) for f in FILES)
    assert same, f"{cid}: downloaded files differ from source"
    run = json.loads(json.dumps(template))
    run["config"]["candidate"]["adapter"] = f"{repo}@{commit}"
    run["serving"]["candidate_model_id"] = cid
    run["serving"]["adapter_path"] = str(dest)
    (D / f"run-{cid}.json").write_text(json.dumps(run, indent=1))
    out[cid] = {"repo": repo, "commit": commit, "bytes_match": same}
    print(cid, out[cid], flush=True)
(D / "upload-cal.json").write_text(json.dumps(out, indent=1) + "\n")
