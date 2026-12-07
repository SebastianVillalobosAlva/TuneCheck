The laptop relayed Gemma to the GPU VM (the GPU VM has no key for the agents VM), both left open for the run:

    ssh -N -L 18001:127.0.0.1:8000 exouser@<agents-vm>
    ssh -N -R 127.0.0.1:18003:127.0.0.1:18001 exouser@<gpu-vm>

with `TUNECHECK_AUDITOR_BASE_URL=http://127.0.0.1:18003/v1` in the VM's `.env`. Turn 1 prompt: "Audit the support adapter with TuneCheck."; turn 2 (same session, `--resume`): "Yes, start it."
