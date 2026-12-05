#!/bin/bash
# Build the anonymous ICML supplement from tracked files only: paper/supplement.zip
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=paper/supplement.zip; TMP=$(mktemp -d)
D=$TMP/supplement; mkdir -p $D
git ls-files clean llm | grep -vE '^clean/(NOTES|PAPER_OUTLINE|LITERATURE|LLM_JUDGE_DESIGN)\.md$|^llm/design\.md$|^llm/results/spend\.csv$' \
  | while read -r f; do mkdir -p "$D/$(dirname "$f")"; cp "$f" "$D/$f"; done
cp paper/supplement_README.md $D/README.md
# identity check: patterns live in a local, untracked file (one extended regex per line)
PAT=llm/local/anon_patterns.txt
[ -f $PAT ] || { echo "missing $PAT" >&2; exit 1; }
if grep -rIl -iE -f $PAT $D; then echo "identifying string found" >&2; exit 1; fi
rm -f $OUT; (cd $TMP && zip -qr -X - supplement) > $OUT
rm -rf $TMP; ls -lh $OUT
