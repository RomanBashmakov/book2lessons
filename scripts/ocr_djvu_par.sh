#!/bin/bash
# Параллельный OCR DJVU -> text с маркерами страниц. Требует tesseract, djvulibre.
# Usage: ocr_djvu_par.sh book.djvu out_dir [jobs]
# Важно: OMP_THREAD_LIMIT=1 - tesseract иначе плодит OpenMP-потоки и
# xargs-параллелизм душится (32 потока на 4 ядра вместо ускорения).
set -euo pipefail
SRC="$1"
OUTDIR="$2"
JOBS="${3:-$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)}"
[ "$JOBS" -ge 1 ] || JOBS=4
PAGES=$(djvused "$SRC" -e 'n')
mkdir -p "$OUTDIR"
export SRC OUTDIR OMP_THREAD_LIMIT=1

ocr_page() {
  local p="$1"
  local t
  t=$(mktemp /tmp/ocr_pXXXXXX)
  ddjvu -format=tiff -page="$p" "$SRC" "$t.tif" >/dev/null 2>&1
  {
    echo "=== PAGE $p ==="
    tesseract "$t.tif" stdout -l eng --psm 3 2>/dev/null || echo "[OCR FAILED]"
  } > "$OUTDIR/$(printf '%04d' "$p").txt"
  rm -f "$t.tif"
  echo "page $p/$PAGES" >&2
}
export -f ocr_page

seq 1 "$PAGES" | xargs -P "$JOBS" -I{} bash -c 'ocr_page {}'

cat "$OUTDIR"/*.txt > "${OUTDIR}.txt"
echo "DONE $PAGES pages, jobs=$JOBS -> ${OUTDIR}.txt" >&2

