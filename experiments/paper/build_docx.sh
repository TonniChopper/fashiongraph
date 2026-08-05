#!/usr/bin/env bash
# Regenerate PAPER.docx from PAPER.md. Source of truth is the markdown; edit that
# and re-run this. Produces: cover page 1 -> table of contents -> paper body.
# (pandoc --toc always puts the TOC at the very top, so we build the cover and the
#  body separately and merge them with docxcompose.)
set -euo pipefail
cd "$(dirname "$0")"

# drop mermaid code fences (Word can't render them)
awk '
  /^```mermaid/ {skip=1; next}
  skip && /^```/ {skip=0; next}
  !skip {print}
' PAPER.md > .paper_body.md

# black-only reference doc (headings/links forced to black) if present
REF=""
[ -f reference.docx ] && REF="--reference-doc=reference.docx"

# 1) cover page: full-page image + a hard page break
printf '![](cover_full.png){width=100%%}\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n' > .cover.md
pandoc .cover.md -o .cover.docx --resource-path=. $REF

# 2) body: TOC + paper. --columns=30 forces explicit table column widths (else
#    LibreOffice collapses pipe-table columns into column 1).
pandoc .paper_body.md -o .body.docx \
  --toc --toc-depth=2 \
  --columns=30 \
  --resource-path=. \
  $REF

# 3) merge cover + body, preserving styles and the TOC field
python3 - <<'PY'
from docx import Document
from docxcompose.composer import Composer
composer = Composer(Document(".cover.docx"))
composer.append(Document(".body.docx"))
composer.save("PAPER.docx")
PY

rm -f .paper_body.md .cover.md .cover.docx .body.docx
echo "wrote PAPER.docx (cover + TOC + paper)"
