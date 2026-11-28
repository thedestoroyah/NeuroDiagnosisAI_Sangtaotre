"""Chuyển markdown của Chặng 2 sang cú pháp riêng mà build.js (Chặng 1) hiểu.

Chạy: python3 md_to_dialect.py <nguồn.md> <cover.json> <đích.md>
Không đổi lời văn. Chỉ thêm phần trình bày: đề mục tóm tắt không số, đánh số phụ đề (### -> N.k.),
chú thích "Bảng N.k." (lấy tên mục chứa bảng), độ rộng cột, chiều rộng hình; liên kết markdown bỏ URL, giữ chữ.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

MAX_WEIGHT = 140     # độ dài trung bình tối đa tính vào trọng số cột
BASE_WEIGHT = 12     # trọng số nền để cột số liệu ngắn vẫn đọc được
MIN_PCT = 8          # độ rộng cột tối thiểu (%)
SMALL_AT_COLUMNS = 6  # bảng từ ngần này cột trở lên dùng chữ nhỏ
FIGURE_CM = 16
SPLIT_CHARS = 1100    # tổng ký tự trong bảng vượt ngưỡng này thì cho phép bảng ngắt qua trang


def plain_links(text: str) -> str:
    """[chữ](đích) -> chữ; không đụng vào ![ảnh](...)."""
    return re.sub(r"(?<!!)\[([^\]]+)\]\([^)]*\)", r"\1", text)


def split_row(line: str) -> list[str]:
    return [plain_links(cell.strip()) for cell in line.strip().strip("|").split("|")]


def plain_len(cell: str) -> int:
    return len(re.sub(r"[*`]", "", cell))


def widths(header: list[str], rows: list[list[str]]) -> list[int]:
    """Độ rộng cột (%, tổng 100) theo độ dài nội dung, có chặn trên và dưới."""
    cols = len(header)
    # trọng số theo độ dài TRUNG BÌNH của cột (cột lời giải thích dài được rộng hơn cột nhãn ngắn)
    weight = [BASE_WEIGHT + min(MAX_WEIGHT, sum(plain_len(r[c]) for r in [header] + rows) / (len(rows) + 1)) for c in range(cols)]
    pct = [max(MIN_PCT, round(100 * w / sum(weight))) for w in weight]
    pct[pct.index(max(pct))] += 100 - sum(pct)
    return pct


def convert(md: str, cover: dict) -> str:
    lines = md.split("\n")
    if lines and lines[0].strip() == "---":  # bỏ front matter
        lines = lines[lines.index("---", 1) + 1:]
    out: list[str] = []
    chapter, sub, table_in_chapter = 0, 0, 0
    section_title = ""
    preface_open = bool(cover.get("preface_heading"))
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("```"):  # khối mã: chép nguyên văn, không đụng vào bên trong
            out.append(line)
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                out.append(lines[i].rstrip("\n"))
                i += 1
            out += ["```", ""]
            i += 1
            continue
        if re.match(r"^# ", line):  # tiêu đề tài liệu: đã nằm ở bìa
            i += 1
            continue
        m = re.match(r"^## (\d+)\. (.*)", line)
        if m:
            if preface_open:
                preface_open = False
            chapter, sub, table_in_chapter = int(m.group(1)), 0, 0
            section_title = m.group(2)
            out += [f"# {chapter}. {section_title}", ""]
            i += 1
            continue
        m = re.match(r"^### (.*)", line)
        if m:
            sub += 1
            section_title = m.group(1)
            out += [f"## {chapter}.{sub}. {section_title}", ""]
            i += 1
            continue
        if preface_open and line.strip() and not any(o.startswith("#! ") for o in out):
            out += [f"#! {cover['preface_heading']}", ""]
        if line.startswith("> "):  # trích dẫn: in nghiêng như phần ghi chú của Chặng 1
            quote = []
            while i < len(lines) and lines[i].startswith(">"):
                quote.append(lines[i][1:].strip())
                i += 1
            text = plain_links(" ".join(quote))
            out += [f"*{text}*" if "*" not in text else text, ""]
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            header = split_row(block[0])
            rows = [split_row(b) for b in block[1:] if not re.match(r"^\|[\s:|-]+\|$", b)]
            for r in rows:
                if len(r) != len(header) or any(not c for c in r):
                    raise ValueError(f"Bảng lệch cột hoặc có ô trống: {r}")
            table_in_chapter += 1
            spec = f"widths={','.join(map(str, widths(header, rows)))}" + (" | small" if len(header) >= SMALL_AT_COLUMNS else "")
            if sum(plain_len(c) for r in [header] + rows for c in r) > SPLIT_CHARS:  # bảng cao: cho ngắt qua trang
                spec += " | split"
            out.append(f"Table: Bảng {chapter}.{table_in_chapter}. {section_title} | {spec}")
            out += ["| " + " | ".join(r) + " |" for r in [header] + rows]
            out.append("")
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)\s*$", line)
        if m:
            out += [f"![{m.group(1)}]({m.group(2)}){{w={FIGURE_CM}}}", ""]
            i += 1
            continue
        out.append(plain_links(line))
        i += 1
    return "\n".join(out).rstrip("\n") + "\n"


if __name__ == "__main__":
    src, cover_path, dst = sys.argv[1:]
    result = convert(Path(src).read_text(encoding="utf-8"), json.loads(Path(cover_path).read_text(encoding="utf-8")))
    Path(dst).write_text(result, encoding="utf-8")
    print(f"ok: {dst}, {result.count(chr(10))} dòng, {result.count('Table: ')} bảng")
