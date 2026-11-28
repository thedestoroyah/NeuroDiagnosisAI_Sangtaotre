// Dựng báo cáo cải tiến (.docx) từ markdown theo cú pháp riêng của báo cáo Chặng 1.
// BẢN SAO của docs/cai_tien/bao_cao/tools/build.js dùng cho Chặng 2; phông, lề, bảng, mục lục, đánh số trang giữ nguyên.
// Khác bản gốc đúng 5 chỗ (đánh dấu "CHẶNG 2"): bìa đọc từ cover.json, danh sách đánh số, commits.tsv tùy chọn, tiêu đề tài liệu lấy từ cover.json,
// và tùy chọn bảng "| split" cho bảng quá cao (cho phép ngắt qua trang để không để trống cả trang).
// Chạy: bun build.js <bao_cao.md> <commits.tsv|-> <out.docx> [pages.json]   (cover.json nằm cạnh file md)
// pages.json (tùy chọn): {"h_0": 1, ...} số trang của từng đề mục để điền vào mục lục.
const fs = require("fs");
const path = require("path");
const JSZip = require("jszip");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, BorderStyle, ShadingType, ImageRun, Header, PageNumber, TabStopType, Tab,
  InternalHyperlink, ExternalHyperlink, Bookmark, LevelFormat, PageBreak, VerticalAlign, TableLayoutType,
} = require("docx");

const [mdPath, commitsPath, outPath, pagesPath] = process.argv.slice(2);
const baseDir = path.dirname(mdPath);
const pages = pagesPath && fs.existsSync(pagesPath) ? JSON.parse(fs.readFileSync(pagesPath, "utf8")) : {};
// CHẶNG 2: nội dung bìa nằm trong cover.json cạnh file md (bản gốc viết cứng trong hàm cover()).
const COVER = JSON.parse(fs.readFileSync(path.join(baseDir, "cover.json"), "utf8"));

const FONT = "Times New Roman";
const MONO = "Courier New";
const SZ = 26; // 13pt
const TEXT_W = 11906 - 1701 - 1134; // A4, lề trái 3 cm, phải 2 cm
const LINE = 312; // giãn dòng 1,3

// ---------- inline: **đậm**, *nghiêng*, `code`, URL ----------
function runs(text, base = {}) {
  const out = [];
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/);
  for (const p of parts) {
    if (!p) continue;
    if (p.startsWith("**")) out.push(...plain(p.slice(2, -2), { ...base, bold: true }));
    else if (p.startsWith("`")) out.push(new TextRun({ text: base.wrap ? p.slice(1, -1).replace(/([_/.:])/g, "$1\u200B") : p.slice(1, -1), font: MONO, size: Math.round((base.size || SZ) * 0.85), ...pick(base) }));
    else if (p.startsWith("*")) out.push(...plain(p.slice(1, -1), { ...base, italics: true }));
    else out.push(...plain(p, base));
  }
  return out;
}
function pick(b) { const { bold, italics } = b; return { bold, italics }; }
function plain(text, base) {
  const out = [];
  for (const seg of text.split(/(https?:\/\/[^\s<]+)/)) {
    if (!seg) continue;
    if (/^https?:\/\//.test(seg)) {
      out.push(new ExternalHyperlink({ link: seg, children: [new TextRun({ text: seg, style: "Hyperlink", font: FONT, size: base.size || SZ })] }));
    } else out.push(new TextRun({ text: seg, font: FONT, size: base.size || SZ, bold: base.bold, italics: base.italics }));
  }
  return out;
}

// ---------- khối ----------
const headings = []; // {id, level, text}
function heading(text, level, unnumbered) {
  const id = `h_${headings.length}`;
  headings.push({ id, level, text });
  const hl = level === 1 ? HeadingLevel.HEADING_1 : level === 2 ? HeadingLevel.HEADING_2 : HeadingLevel.HEADING_3;
  return new Paragraph({
    heading: hl,
    alignment: unnumbered ? AlignmentType.CENTER : AlignmentType.LEFT,
    pageBreakBefore: !!unnumbered && headings.length > 1,
    children: [new Bookmark({ id, children: [new TextRun({ text })] })],
  });
}
function para(text) {
  return new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 567 }, spacing: { after: 100, line: LINE }, children: runs(text) });
}
function bullet(text) {
  return new Paragraph({ numbering: { reference: "dash", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: LINE }, children: runs(text) });
}
// CHẶNG 2: mục đánh số "1. ..." dùng cùng thụt lề và giãn dòng với gạch đầu dòng của Chặng 1.
function numbered(n, text) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { left: 851, hanging: 284 }, spacing: { after: 60, line: LINE },
    tabStops: [{ type: TabStopType.LEFT, position: 851 }],
    children: [new TextRun({ text: `${n}.`, font: FONT, size: SZ }), new TextRun({ children: [new Tab()], font: FONT, size: SZ }), ...runs(text)],
  });
}
function caption(text) {
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 80 }, children: runs(text, { italics: true, size: 24 }) });
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(spec, rows) {
  const pct = spec.widths;
  const small = spec.small;
  const split = spec.split; // CHẶNG 2: bảng cao không bị buộc nằm gọn một trang
  const size = small ? 20 : 23;
  let widths = pct.map((w) => Math.floor((TEXT_W * w) / 100));
  widths[widths.length - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  // Bảng ngắn: giữ cả bảng cùng trang với chú thích (keepNext trên mọi hàng trừ hàng cuối)
  const keepAll = rows.length <= 12 && !split;
  const trs = rows.map((cells, ri) => new TableRow({
    tableHeader: ri === 0,
    cantSplit: true,
    children: cells.map((c, ci) => new TableCell({
      width: { size: widths[ci], type: WidthType.DXA },
      borders,
      verticalAlign: VerticalAlign.CENTER,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      shading: ri === 0 ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
      children: c.split("<br>").map((line) => new Paragraph({
        alignment: ri === 0 ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { after: 0, line: 264 },
        keepNext: ri === 0 || (keepAll && ri < rows.length - 1),
        children: runs(line.trim(), { size, wrap: true, bold: ri === 0 ? true : undefined }),
      })),
    })),
  }));
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, layout: TableLayoutType.FIXED, columnWidths: widths, rows: trs });
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}
function figure(cap, rel, cm) {
  const img = pngSize(path.join(baseDir, rel));
  const wpx = Math.round((cm / 2.54) * 96);
  const hpx = Math.round((wpx * img.h) / img.w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 }, children: [new ImageRun({ type: "png", data: img.data, transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 160 }, children: runs(cap, { italics: true, size: 24 }) }),
  ];
}
function codeLine(text) {
  return new Paragraph({
    shading: { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" },
    indent: { left: 284 }, spacing: { after: 0, line: 264 },
    children: [new TextRun({ text, font: MONO, size: 20 })],
  });
}

// ---------- parse markdown ----------
function parse(md) {
  // CHẶNG 2: commits.tsv là tùy chọn ("-" nghĩa là không có).
  if (commitsPath && commitsPath !== "-" && fs.existsSync(commitsPath)) {
    const commits = fs.readFileSync(commitsPath, "utf8").trim().split("\n").map((l) => {
      const [h, d, s] = l.split("|"); return `| \`${h}\` | ${d} | ${s.replace(/\|/g, "/")} |`;
    });
    md = md.replace("@@COMMITS@@", commits.join("\n"));
  }
  const lines = md.split("\n");
  const blocks = [];
  let buf = [];
  const flush = () => { if (buf.length) { blocks.push(para(buf.join(" "))); buf = []; } };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (/^\s*$/.test(l)) { flush(); continue; }
    let m;
    if ((m = l.match(/^#! (.*)/))) { flush(); blocks.push(heading(m[1], 1, true)); }
    else if ((m = l.match(/^(#{1,3}) (.*)/))) { flush(); blocks.push(heading(m[2], m[1].length, false)); }
    else if ((m = l.match(/^Table: (.*)/))) {
      flush();
      const parts = m[1].split(" | ");
      const spec = { widths: parts.find((p) => p.startsWith("widths=")).slice(7).split(",").map(Number), small: parts.includes("small"), split: parts.includes("split") };
      blocks.push(caption(parts[0]));
      const rows = [];
      while (i + 1 < lines.length && lines[i + 1].startsWith("|")) {
        i++;
        if (/^\|[-\s|]+\|$/.test(lines[i])) continue;
        rows.push(lines[i].replace(/^\|/, "").replace(/\|\s*$/, "").split(" | ").map((c) => c.trim()));
      }
      rows.forEach((r) => { if (r.length !== spec.widths.length) throw new Error(`Bảng "${parts[0]}": hàng có ${r.length} ô: ${r.join(" ¦ ")}`); });
      blocks.push(table(spec, rows));
      blocks.push(new Paragraph({ spacing: { after: 80 }, children: [] }));
    } else if ((m = l.match(/^!\[(.*)\]\((.*)\)\{w=([\d.]+)\}/))) { flush(); blocks.push(...figure(m[1], m[2], Number(m[3]))); }
    else if (l.startsWith("```")) {
      flush();
      while (!lines[++i].startsWith("```")) blocks.push(codeLine(lines[i]));
      blocks.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
    } else if (l.startsWith("- ")) { flush(); blocks.push(bullet(l.slice(2))); }
    else if ((m = l.match(/^(\d+)\. (.*)/))) { flush(); blocks.push(numbered(m[1], m[2])); }
    else buf.push(l.trim());
  }
  flush();
  return blocks;
}

// ---------- bìa ----------
function center(text, opts = {}, spacing = {}) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80, ...spacing }, children: [new TextRun({ text, font: FONT, size: SZ, ...opts })] });
}
function cover() {
  // CHẶNG 2: các dòng bìa lấy từ cover.json; bố cục, cỡ chữ và khoảng cách giữ đúng bìa file nộp Chặng 1.
  const info = COVER.info;
  const noB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const nb = { top: noB, bottom: noB, left: noB, right: noB };
  const w = [2400, 5000];
  const infoTable = new Table({
    width: { size: 7400, type: WidthType.DXA }, columnWidths: w, alignment: AlignmentType.CENTER,
    rows: info.map(([k, v]) => new TableRow({ children: [
      new TableCell({ width: { size: w[0], type: WidthType.DXA }, borders: nb, children: [new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: k + ":", font: FONT, size: SZ, bold: true })] })] }),
      new TableCell({ width: { size: w[1], type: WidthType.DXA }, borders: nb, children: v.split("<br>").map((t) => new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: t, font: FONT, size: SZ })] })) }),
    ] })),
  });
  const desc = COVER.product_desc;
  return [
    center("CUỘC THI SÁNG TẠO TRẺ QUỐC GIA", { bold: true }, { before: 600 }),
    center("TRONG LĨNH VỰC TRÍ TUỆ NHÂN TẠO NĂM 2026", { bold: true }),
    center("Bảng C · Vòng Chung kết", { italics: true }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1400 }, children: [new TextRun({ text: "──────────────", font: FONT, size: SZ })] }),
    center(COVER.title, { bold: true, size: 40 }, { after: 160 }),
    center(COVER.stage, { size: 28 }, { after: 900 }),
    center("NeuroDiagnosis AI", { bold: true, size: 32 }, { after: 120 }),
    ...desc.map((t, i) => center(t, { italics: true }, i === desc.length - 1 ? { after: 1200 } : {})),
    infoTable,
    center(COVER.date, { italics: true }, { before: 2200 }),
  ];
}

// ---------- mục lục (trường TOC thật, có sẵn nội dung đã điền) ----------
function toc() {
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "MỤC LỤC", font: FONT, size: 28, bold: true })] })];
  const entries = headings.filter((h) => h.level <= 2);
  entries.forEach((h, i) => {
    const pg = String(pages[h.id] ?? "00");
    const kids = [];
    if (i === 0) kids.push(new TextRun({ text: "⟦TOCB⟧" }));
    kids.push(new InternalHyperlink({ anchor: h.id, children: [
      new TextRun({ text: h.text, font: FONT, size: SZ, bold: h.level === 1 }),
      new TextRun({ children: [new Tab(), pg], font: FONT, size: SZ, bold: h.level === 1 }),
    ] }));
    if (i === entries.length - 1) kids.push(new TextRun({ text: "⟦TOCE⟧" }));
    out.push(new Paragraph({
      style: h.level === 1 ? "TOC1" : "TOC2",
      tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: "dot" }],
      indent: { left: h.level === 1 ? 0 : 400, hanging: 0 },
      spacing: { before: h.level === 1 ? 100 : 0, after: 40, line: 276 },
      children: kids,
    }));
  });
  return out;
}

// ---------- dựng ----------
const body = parse(fs.readFileSync(mdPath, "utf8"));
const margin = { top: 1134, bottom: 1134, left: 1701, right: 1134 };
const page = { size: { width: 11906, height: 16838 }, margin };
const headingStyle = (size, extra = {}) => ({
  run: { font: FONT, size, bold: true, color: "000000", ...extra.run },
  paragraph: { spacing: { before: 240, after: 120, line: LINE }, keepNext: true, keepLines: true, ...extra.paragraph },
});
const doc = new Document({
  creator: "ENIAC_TDTU5",
  title: COVER.doc_title, // CHẶNG 2: lấy từ cover.json
  styles: {
    default: {
      document: { run: { font: FONT, size: SZ } },
      heading1: headingStyle(28, { paragraph: { spacing: { before: 300, after: 160, line: LINE } } }),
      heading2: headingStyle(SZ),
      heading3: headingStyle(SZ, { run: { italics: true } }),
    },
    paragraphStyles: [
      { id: "TOC1", name: "toc 1", basedOn: "Normal", next: "Normal", run: { font: FONT, size: SZ } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", next: "Normal", run: { font: FONT, size: SZ } },
    ],
  },
  numbering: { config: [{ reference: "dash", levels: [{ level: 0, format: LevelFormat.BULLET, text: "-", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 851, hanging: 284 } } } }] }] },
  sections: [
    { properties: { page }, children: cover() },
    { properties: { page }, children: toc() },
    {
      properties: { page: { ...page, pageNumbers: { start: 1 } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] }) },
      children: body,
    },
  ],
});

(async () => {
  const buf = await Packer.toBuffer(doc);
  const zip = await JSZip.loadAsync(buf);
  let xml = await zip.file("word/document.xml").async("string");
  const run = (inner) => `<w:r>${inner}</w:r>`;
  const begin = run('<w:fldChar w:fldCharType="begin"/>') + run('<w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText>') + run('<w:fldChar w:fldCharType="separate"/>');
  const end = run('<w:fldChar w:fldCharType="end"/>');
  const markerRun = (m) => new RegExp(`<w:r>(?:(?!<w:r>)[\\s\\S])*?${m}</w:t></w:r>`);
  if (!markerRun("⟦TOCB⟧").test(xml) || !markerRun("⟦TOCE⟧").test(xml)) throw new Error("không tìm thấy marker mục lục");
  xml = xml.replace(markerRun("⟦TOCB⟧"), begin).replace(markerRun("⟦TOCE⟧"), end);
  zip.file("word/document.xml", xml);
  const clean = new JSZip();
  for (const [name, f] of Object.entries(zip.files)) if (!f.dir) clean.file(name, await f.async("uint8array"), { createFolders: false });
  const out = await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" });
  fs.writeFileSync(outPath, out);
  fs.writeFileSync(outPath + ".headings.json", JSON.stringify(headings.filter((h) => h.level <= 2), null, 1));
  console.log(`ok: ${outPath}, ${headings.length} đề mục`);
})();
