#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: $0 [backup-folder-name]" >&2
  exit 2
fi

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
shared_root=/mnt/SFS-uvwDb2nD
backup_name=${1:-"streaming-broiler-local-backup-$(date -u +%Y%m%dT%H%M%SZ)"}

case "$backup_name" in
  ""|.|..|*/*)
    echo "Backup folder name must be one non-empty path component." >&2
    exit 2
    ;;
esac

destination="$shared_root/$backup_name"

if [[ -e "$destination" || -L "$destination" ]]; then
  echo "Refusing to overwrite existing destination: $destination" >&2
  exit 1
fi

mkdir -- "$destination"

echo "Copying local project state to: $destination"
rsync \
  --archive \
  --human-readable \
  --info=progress2 \
  --no-owner \
  --no-group \
  --no-devices \
  --no-specials \
  --exclude='/.git/' \
  "$project_root/" \
  "$destination/"

echo "Backup complete: $destination"
