#!/bin/bash
while true; do
  ssh -N -i ~/.ssh/e2e_tunnel_ed25519 -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 18003:127.0.0.1:8000 exouser@<agents-vm>
  sleep 20
done
