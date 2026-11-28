#!/bin/bash
# Dựng bản Word và PDF của tài liệu Chặng 2 theo phong cách báo cáo Chặng 1 (2 lượt: lượt 2 điền số trang mục lục).
# Chạy: ./make.sh <nguồn.md> <cover.json> <đường dẫn đích không đuôi>
# Ví dụ: ./make.sh ../bao_cao_cai_tien.md cover_bao_cao.json ../bao_cao_cai_tien
# Cần: bun, python3, poppler-utils (pdfinfo, pdftotext), OnlyOffice Desktop Editors (x2t) như tools/make.sh của Chặng 1.
set -e
cd "$(dirname "$0")"
SRC="$1"; COVER="$2"; OUT="$3"
[ -d node_modules ] || bun install
rm -rf build out; mkdir -p build out
python3 md_to_dialect.py "$SRC" "$COVER" build/doc.md
cp "$COVER" build/cover.json
cp -r "$(dirname "$SRC")/figures" build/figures
bun build.js build/doc.md - out/pass1.docx >/dev/null
./render.sh "$PWD/out/pass1.docx" "$PWD/out/pass1.pdf"
python3 find_pages.py out/pass1.pdf out/pass1.docx.headings.json out/pages.json
bun build.js build/doc.md - out/pass2.docx out/pages.json >/dev/null
./render.sh "$PWD/out/pass2.docx" "$PWD/out/pass2.pdf"
python3 find_pages.py out/pass2.pdf out/pass2.docx.headings.json out/pages2.json
cmp -s out/pages.json out/pages2.json && echo "số trang ổn định" || echo "CẢNH BÁO: số trang lệch giữa 2 lượt"
cp out/pass2.docx "$OUT.docx"; cp out/pass2.pdf "$OUT.pdf"
echo "xong: $OUT.docx và $OUT.pdf"
