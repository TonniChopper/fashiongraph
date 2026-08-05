#!/usr/bin/env bash
# Regenerate PAPER.docx from PAPER.md. Source of truth is the markdown; edit that
# and re-run this. Prepends the cover page, strips ```mermaid blocks (Word can't
# render them), and embeds the figures.
set -euo pipefail
cd "$(dirname "$0")"

# drop mermaid code fences (keep everything else)
awk '
  /^```mermaid/ {skip=1; next}
  skip && /^```/ {skip=0; next}
  !skip {print}
' PAPER.md > .paper_body.md

# cover page (full-page image) + a hard page break, then the paper body
{
  printf '![](cover_full.png){width=100%%}\n\n'
  printf '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'
  cat .paper_body.md
} > .paper_final.md

# black-only reference doc (headings/links forced to black) if present
REF=""
[ -f reference.docx ] && REF="--reference-doc=reference.docx"

# --columns=30 forces pandoc to emit explicit table column widths; without it
# pipe tables get 0-width "autofit" columns that LibreOffice collapses into col 1.
pandoc .paper_final.md \
  -o PAPER.docx \
  --columns=30 \
  --resource-path=. \
  $REF \
  -V geometry:margin=1in

rm -f .paper_body.md .paper_final.md
echo "wrote PAPER.docx (cover page + paper)"
