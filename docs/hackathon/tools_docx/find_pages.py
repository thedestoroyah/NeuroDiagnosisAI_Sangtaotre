"""Tìm số trang (đánh số phần thân) của từng đề mục trong PDF đã render.
Dùng: python3 find_pages.py <pdf> <headings.json> <pages.json>"""
import json, re, subprocess, sys
pdf, hpath, out = sys.argv[1:]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
norm = lambda t: re.sub(r"\s+", " ", t).strip()
texts = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout) for i in range(1, n + 1)]
# phần thân bắt đầu ở trang đầu tiên sau trang "MỤC LỤC"
toc_pages = [i for i, t in enumerate(texts) if "MỤC LỤC" in t]
start = max(toc_pages) + 1
heads = json.load(open(hpath))
res, cur = {}, start
for h in heads:
    key = norm(h["text"])[:45]
    for i in range(cur, n):
        if key in texts[i]:
            res[h["id"]] = i - start + 1; cur = i; break
    else:
        sys.exit(f"không thấy đề mục: {h['text']}")
json.dump(res, open(out, "w"), indent=1)
print(f"thân bắt đầu ở trang PDF {start+1}; {len(res)} đề mục; tổng {n} trang")
