#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source_file="$script_dir/evaluator_manifest.json"
target_arg="${1:?Usage: ROLLBACK.sh <copy-inside-fixture-dir>}"
if [[ "$target_arg" = /* ]]; then target="$target_arg"; else target="$script_dir/$target_arg"; fi
target_dir="$(cd -- "$(dirname -- "$target")" && pwd -P)"
case "$target_dir/" in "$script_dir/"*) ;; *) printf '%s\n' 'ERROR: target must stay inside fixture directory' >&2; exit 2 ;; esac
if [[ "$target" = "$source_file" ]]; then printf '%s\n' 'ERROR: refusing to overwrite baseline' >&2; exit 2; fi
cp -- "$source_file" "$target"
source_hash="$(sha256sum "$source_file" | awk '{print $1}')"
target_hash="$(sha256sum "$target" | awk '{print $1}')"
[[ "$source_hash" = "$target_hash" ]]
printf 'RESTORE=passed BASELINE_SHA256=%s TARGET_SHA256=%s TARGET=%s\n' "$source_hash" "$target_hash" "$target"