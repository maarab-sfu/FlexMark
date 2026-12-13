#!/usr/bin/env bash
# Assemble and upload the Hugging Face Docker Space.
#   HF_SPACE=<user>/flexmark ./scripts/deploy_space.sh
# Needs `pip install huggingface_hub` and `huggingface-cli login` (write token).
# Weights: upload the checkpoint to a model repo and set the Space variable
# FLEXMARK_HF_REPO=<user>/flexmark-weights, or copy it to models/flexmark.pth
# before running this script to bake it into the image.
set -euo pipefail
: "${HF_SPACE:?set HF_SPACE=<user>/<space-name>}"
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(mktemp -d)"
cp -r "$root/flexmark" "$root/api" "$root/space" "$root/models" "$out/"
cp "$root/Dockerfile" "$root/requirements-api.txt" "$root/.dockerignore" "$out/"
cp "$root/space/README.md" "$out/README.md"
find "$out" -name __pycache__ -prune -exec rm -rf {} +
python -c "from huggingface_hub import create_repo; create_repo('$HF_SPACE', repo_type='space', space_sdk='docker', exist_ok=True)"
huggingface-cli upload "$HF_SPACE" "$out" . --repo-type space \
  --commit-message "Deploy FlexMark demo"
echo "Deployed: https://huggingface.co/spaces/$HF_SPACE"
