#!/usr/bin/env bash
# Regenerate PAPER.docx from PAPER.md. Source of truth is the markdown; edit that
# and re-run this. Strips ```mermaid blocks (Word can't render them), embeds the
# figures, and adds a table of contents.
set -euo pipefail
cd "$(dirname "$0")"

# drop mermaid code fences (keep everything else)
awk '
  /^```mermaid/ {skip=1; next}
  skip && /^```/ {skip=0; next}
  !skip {print}
' PAPER.md > .paper_nomermaid.md

# black-only reference doc (headings/links forced to black) if present
REF=""
[ -f reference.docx ] && REF="--reference-doc=reference.docx"

# --columns=30 forces pandoc to emit explicit table column widths; without it
# pipe tables get 0-width "autofit" columns that LibreOffice collapses into col 1.
pandoc .paper_nomermaid.md \
  -o PAPER.docx \
  --toc --toc-depth=2 \
  --columns=30 \
  --resource-path=. \
  $REF \
  -V geometry:margin=1in

rm -f .paper_nomermaid.md
echo "wrote PAPER.docx"
