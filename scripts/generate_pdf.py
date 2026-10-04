"""Render a Markdown file to PDF with a headless Chrome/Edge/Chromium.

Usage:  python scripts/generate_pdf.py                      # docs/PROJECT_REPORT.md -> docs/FedXAI_Project_Report.pdf
        python scripts/generate_pdf.py <input.md> <output.pdf>  # e.g. the security register
Set CHROMIUM_PATH if the browser is not found automatically.

Only the Markdown the report uses is supported: headings, paragraphs, bullet and numbered
lists, tables, fenced code, **bold**, *italic* and `code`.
"""

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile

CSS = """
@page { size: A4; margin: 1.6cm 1.5cm; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.45; color: #1f2933; }
h1 { font-size: 18pt; margin: 0 0 6px; } h2 { font-size: 13pt; margin: 18px 0 6px; border-bottom: 1px solid #cfd6dd; }
h3 { font-size: 11pt; margin: 12px 0 4px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 9pt; }
th, td { border: 1px solid #cfd6dd; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #eef1f4; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f4f6; padding: 0 2px; }
pre { background: #f2f4f6; padding: 6px; font-size: 8.5pt; white-space: pre-wrap; }
"""


def inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)


def markdown_to_html(markdown: str) -> str:
    out, lines, i = [], markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(html.escape(lines[i]))
                i += 1
            out.append("<pre>" + "\n".join(block) + "</pre>")
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            head = "".join(f"<th>{inline(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
            out.append(f"<table><tr>{head}</tr>{body}</table>")
        elif re.match(r"^(\*|-|\d+\.) ", line):
            ordered = line[0].isdigit()
            items = []
            while i < len(lines) and (re.match(r"^(\*|-|\d+\.) ", lines[i]) or lines[i].startswith("  ")):
                if re.match(r"^(\*|-|\d+\.) ", lines[i]):
                    items.append(re.sub(r"^(\*|-|\d+\.) ", "", lines[i]))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            i -= 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
        elif line.strip():
            para = [line.strip()]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||```|\* |- |\d+\. )", lines[i + 1]):
                i += 1
                para.append(lines[i].strip())
            out.append(f"<p>{inline(' '.join(para))}</p>")
        i += 1
    return "\n".join(out)


def find_browser() -> str:
    candidates = [
        os.getenv("CHROMIUM_PATH"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise SystemExit("No Chrome, Edge or Chromium found. Set CHROMIUM_PATH.")


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(root, "docs", "PROJECT_REPORT.md")
    pdf_path = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(root, "docs", "FedXAI_Project_Report.pdf")
    with open(src, encoding="utf-8") as f:
        body = markdown_to_html(f.read())
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(page)
    try:
        subprocess.run(
            [find_browser(), "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf_path}", tmp.name],
            check=True, capture_output=True, timeout=60,
        )
    finally:
        os.unlink(tmp.name)
    print(f"Wrote {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    main()
