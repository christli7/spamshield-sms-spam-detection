// Shared helpers for building the project documents with docx-js.
// Inline markup in text: **bold**, *italic*, `code`.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, Header, PageNumber,
  TableOfContents, PageBreak, VerticalAlign,
} = require("docx");

const ROOT = path.resolve(__dirname, "../..");
const BODY_FONT = "Times New Roman";
const HEAD_FONT = "Arial";
const MONO = "Courier New";
const ACCENT = "000000"; // headings and kickers are black
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1300; // A4, ~0.9 inch margins
const TEXT_W = PAGE_W - 2 * MARGIN;

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, ...base }));
    else if (tok.startsWith("`")) out.push(new TextRun({ text: tok.slice(1, -1), font: MONO, size: (base.size || 22) - 2, ...base, ...{ font: MONO } }));
    else out.push(new TextRun({ text: tok.slice(1, -1), italics: true, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text, opts.run || {}),
  alignment: opts.align || AlignmentType.JUSTIFIED,
  spacing: { after: opts.after ?? 100, before: opts.before ?? 0, line: opts.line ?? 276 },
  indent: opts.indent, keepNext: opts.keepNext,
});
const HEADINGS = [];
const H1 = (t) => { HEADINGS.push({ level: 1, text: t }); return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] }); };
const H2 = (t) => { HEADINGS.push({ level: 2, text: t }); return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] }); };

// Static table of contents (LibreOffice does not refresh TOC fields when converting to PDF).
// pages: {heading text: page number}; missing -> "" (first pass keeps identical layout).
function staticToc(pages = {}) {
  const { TabStopType, LeaderType, Tab } = require("docx");
  return HEADINGS.map((h) => new Paragraph({
    spacing: { after: h.level === 1 ? 30 : 0, before: h.level === 1 ? 70 : 0, line: 252 },
    indent: { left: h.level === 1 ? 0 : 360 },
    tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: LeaderType.DOT }],
    children: [
      new TextRun({ text: h.text, bold: h.level === 1, size: h.level === 1 ? 21 : 20 }),
      new TextRun({ children: [new Tab(), String(pages[h.text] ?? "00")], size: h.level === 1 ? 21 : 20, bold: h.level === 1 }),
    ],
  }));
}
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const bullet = (text, level = 0) => new Paragraph({
  numbering: { reference: "bullets", level }, children: runs(text),
  spacing: { after: 40, line: 264 }, alignment: AlignmentType.LEFT,
});
const numbered = (text, ref = "numbers") => new Paragraph({
  numbering: { reference: ref, level: 0 }, children: runs(text),
  spacing: { after: 40, line: 264 }, alignment: AlignmentType.LEFT,
});
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });
const spacer = (after = 120) => new Paragraph({ children: [], spacing: { after } });

let figNo = 0, tabNo = 0;
function resetCounters() { figNo = 0; tabNo = 0; }

function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}

// Figure with caption below. widthIn = display width in inches.
function figure(relPath, caption, widthIn = 6.2) {
  const file = path.join(ROOT, relPath);
  const { w, h } = pngSize(file);
  const width = Math.round(widthIn * 96);
  const height = Math.round(width * h / w);
  figNo += 1;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80, after: 40 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
        transformation: { width, height }, altText: { title: caption, description: caption, name: path.basename(file) } })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: runs(`**Figure ${figNo}.** ${caption}`, { size: 19 }),
    }),
  ];
}
const nextFig = () => figNo + 1;
const nextTab = () => tabNo + 1;

const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
const borders = { top: border, bottom: border, left: border, right: border };

// rows: array of arrays of strings; first row = header. widths in DXA (sum = table width).
function table(rows, widths, caption, opts = {}) {
  const size = opts.size || 18;
  const total = widths.reduce((a, b) => a + b, 0);
  if (caption) tabNo += 1;
  const capPara = caption ? new Paragraph({
    keepNext: true, spacing: { before: 120, after: 60 }, alignment: AlignmentType.LEFT,
    children: runs(`**Table ${tabNo}.** ${caption}`, { size: 19 }),
  }) : null;
  const trs = rows.map((row, ri) => new TableRow({
    tableHeader: ri === 0, cantSplit: true,
    children: row.map((cell, ci) => {
      const isHead = ri === 0;
      const hl = opts.highlightRows && opts.highlightRows.includes(ri);
      const align = (opts.align && opts.align[ci]) || AlignmentType.LEFT;
      const lines = String(cell).split("\n");
      return new TableCell({
        borders, width: { size: widths[ci], type: WidthType.DXA },
        verticalAlign: VerticalAlign.CENTER,
        shading: isHead ? { fill: "DCE8F5", type: ShadingType.CLEAR, color: "auto" }
          : hl ? { fill: "FFF4CC", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 50, bottom: 50, left: 90, right: 90 },
        children: lines.map((ln) => new Paragraph({
          alignment: isHead ? AlignmentType.LEFT : align, spacing: { after: 0, line: 240 },
          children: runs(ln, { size, bold: isHead || undefined }),
        })),
      });
    }),
  }));
  const t = new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: trs });
  return capPara ? [capPara, t, spacer(140)] : [t, spacer(140)];
}

function styles() {
  return {
    default: { document: { run: { font: BODY_FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: HEAD_FONT, color: "000000" },
        paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: HEAD_FONT, color: "000000" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, italics: true, font: HEAD_FONT, color: "000000" },
        paragraph: { spacing: { before: 140, after: 60 }, keepNext: true, outlineLevel: 2 } },
    ],
  };
}

function numbering() {
  return {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1000, hanging: 270 } } } }] },
      ...["numbers", "numbers2", "numbers3", "numbers4"].map((ref) => ({ reference: ref, levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] })),
    ],
  };
}

function footer(label) {
  return new Footer({ children: [new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: `${label}  |  Page `, size: 17, color: "666666" }),
      new TextRun({ children: [PageNumber.CURRENT], size: 17, color: "666666" })],
  })] });
}

// Title block used at the top of the proposal / progress report (no separate cover page).
function titleBlock(kicker, title, subtitle, metaRows) {
  const out = [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
      children: [new TextRun({ text: kicker, font: HEAD_FONT, size: 20, color: ACCENT, bold: true, characterSpacing: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
      children: [new TextRun({ text: title, font: HEAD_FONT, size: 34, bold: true })] }),
  ];
  if (subtitle) out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: subtitle, font: HEAD_FONT, size: 22, color: "444444" })] }));
  out.push(...table(metaRows, [2600, TEXT_W - 2600], null, { size: 20 }));
  return out;
}

function coverPage(title, subtitle, lines) {
  const kids = [
    spacer(1400),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
      children: [new TextRun({ text: "COMP6826001 DEEP LEARNING · FINAL PROJECT", font: HEAD_FONT, size: 22, color: ACCENT, bold: true, characterSpacing: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: "Technical Report", font: HEAD_FONT, size: 24, color: "444444" })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: title, font: HEAD_FONT, size: 44, bold: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 },
      children: [new TextRun({ text: subtitle, font: HEAD_FONT, size: 24, color: "444444", italics: true })] }),
  ];
  for (const ln of lines) kids.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 },
    children: runs(ln, { size: 24 }) }));
  kids.push(pageBreak());
  return kids;
}

function makeDoc(children, label, extra = {}) {
  return new Document({
    creator: "Christopher Li", title: label, styles: styles(), numbering: numbering(),
    features: { updateFields: !!extra.toc },
    sections: [{
      properties: { page: { size: { width: PAGE_W, height: PAGE_H },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN } } },
      footers: { default: footer(label) },
      children,
    }],
  });
}

async function save(doc, outPath) {
  const buf = await Packer.toBuffer(doc);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, buf);
  console.log("wrote", outPath);
}

// ---- result helpers ----
const readJSON = (rel) => JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8"));
function readCSV(rel) {
  const lines = fs.readFileSync(path.join(ROOT, rel), "utf8").trim().split(/\r?\n/);
  const parseLine = (ln) => {
    const out = []; let cur = "", q = false;
    for (let i = 0; i < ln.length; i++) {
      const c = ln[i];
      if (q) { if (c === '"' && ln[i + 1] === '"') { cur += '"'; i++; } else if (c === '"') q = false; else cur += c; }
      else if (c === '"') q = true; else if (c === ",") { out.push(cur); cur = ""; } else cur += c;
    }
    out.push(cur); return out;
  };
  const head = parseLine(lines[0]);
  return lines.slice(1).map((ln) => { const v = parseLine(ln); const o = {}; head.forEach((h, i) => { const n = Number(v[i]); o[h] = v[i] !== "" && !isNaN(n) ? n : v[i]; }); return o; });
}
const f3 = (x) => (x === undefined || x === "" || x === null || isNaN(x)) ? "–" : Number(x).toFixed(3);
const pct = (x, d = 1) => (x === undefined || x === "" || isNaN(x)) ? "–" : (100 * Number(x)).toFixed(d) + "%";
const pm = (m, s) => `${f3(m)} ± ${f3(s)}`;
const fmtInt = (n) => Number(n).toLocaleString("en-US");

module.exports = {
  ROOT, TEXT_W, P, H1, H2, H3, bullet, numbered, pageBreak, spacer, figure, table, titleBlock,
  coverPage, makeDoc, save, HEADINGS, staticToc, readJSON, readCSV, f3, pct, pm, fmtInt, runs, resetCounters, nextFig,
  nextTab, TableOfContents, AlignmentType, Paragraph, TextRun,
};
