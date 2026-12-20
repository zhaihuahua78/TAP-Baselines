#!/usr/bin/env bash
# Verify all seven parts before extracting. Keep incomplete data outside DATA.
set -euo pipefail
repo="$(cd "$(dirname "$0")" && pwd)"
parts="$(cd "${1:-/root/autodl-tmp/upload}" && pwd)"
cd "$parts"
sha256sum -c "$repo/dataset.sha256"
if [[ -e "$repo/DATA" || -L "$repo/DATA" ]]; then
  echo '已有 DATA，保留原目录。请在项目根目录执行 python run.py check。'
  exit 1
fi
tmp="$(mktemp -d "$repo/.unpack.XXXXXXXX")"
echo "正在解压到 $tmp"
cat dataset.part.0{0..6} | tar -xf - -C "$tmp"
test -d "$tmp/DATA"
mv -T "$tmp/DATA" "$repo/DATA"
rmdir "$tmp"
echo "已还原 $repo/DATA"

