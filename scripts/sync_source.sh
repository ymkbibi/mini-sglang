#!/usr/bin/env bash
# Sync the current committed Git HEAD of mini-sglang to a running Colab session.
# Run from the WSL2 mini-sglang repository root:
#   bash scripts/sync_source.sh [session_name]

set -euo pipefail

SESSION="${1:-infra}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
TRANSFER_DIR="${REPO_ROOT}/../transfer"

cd "${REPO_ROOT}"

if [[ -n "$(git status --short)" ]]; then
    echo "[WARN] Working tree has uncommitted changes:"
    git status --short
    echo "[WARN] 'git archive HEAD' only packages committed files. Commit first if you want them synced."
fi

COMMIT_FULL="$(git rev-parse HEAD)"
COMMIT_SHORT="$(git rev-parse --short HEAD)"
ARCHIVE_NAME="mini-sglang-${COMMIT_SHORT}.tar.gz"

mkdir -p "${TRANSFER_DIR}"
git archive --format=tar.gz --output="${TRANSFER_DIR}/${ARCHIVE_NAME}" HEAD
printf '%s\n' "${COMMIT_FULL}" > "${TRANSFER_DIR}/SOURCE_COMMIT"
sha256sum "${TRANSFER_DIR}/${ARCHIVE_NAME}" > "${TRANSFER_DIR}/source.sha256"

echo "[INFO] Packaged commit ${COMMIT_FULL}"
cat "${TRANSFER_DIR}/source.sha256"

echo "[INFO] Uploading to Colab session '${SESSION}'..."
colab upload -s "${SESSION}" "${TRANSFER_DIR}/${ARCHIVE_NAME}" "/content/${ARCHIVE_NAME}"
colab upload -s "${SESSION}" "${TRANSFER_DIR}/SOURCE_COMMIT" "/content/SOURCE_COMMIT"
colab upload -s "${SESSION}" "${TRANSFER_DIR}/source.sha256" "/content/source.sha256"

cat <<EOF

[DONE] Upload complete. Next, connect to Colab and unpack:

  colab ssh -s ${SESSION}

Inside the Colab shell, run:

  cd /content
  sha256sum "${ARCHIVE_NAME}" && cat source.sha256
  rm -rf "/content/mini-sglang-${COMMIT_SHORT}"
  mkdir -p "/content/mini-sglang-${COMMIT_SHORT}"
  tar -xzf "/content/${ARCHIVE_NAME}" -C "/content/mini-sglang-${COMMIT_SHORT}"
  ln -sfn "/content/mini-sglang-${COMMIT_SHORT}" /content/mini-sglang
  bash /content/mini-sglang/scripts/prepare_remote.sh
EOF
