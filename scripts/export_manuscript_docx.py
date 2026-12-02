"""Phase 4: Convert Markdown Empirical Study to Publication-Ready Word (.docx) using python-docx."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor


def _add_formatted_runs(p, text: str) -> None:
    """Render simple inline markdown (**bold**, `code`, *italic*) cleanly in Word paragraphs/cells."""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        else:
            p.add_run(tok)


def markdown_to_docx(md_path: Path, docx_path: Path) -> dict[str, int]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    heading_count = 0
    table_count = 0
    para_count = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Code or display math blocks (``` or $$)
        if stripped.startswith("```") or stripped == "$$":
            fence = "```" if stripped.startswith("```") else "$$"
            block_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                block_lines.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run("\n".join(block_lines))
            r.font.name = "Consolas" if fence == "```" else "Cambria Math"
            r.font.size = Pt(9.5 if fence == "```" else 10.5)
            para_count += 1
            continue

        # Headings
        if stripped.startswith("#"):
            lvl = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[lvl:].strip()
            lvl = min(max(lvl, 1), 4)
            if lvl == 1 and heading_count == 0:
                p = doc.add_heading(text, level=0)
            else:
                p = doc.add_heading(text, level=lvl)
            heading_count += 1
            i += 1
            continue

        # Markdown Tables
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows: list[list[str]] = []
            for r_idx, row_s in enumerate(tbl_lines):
                cells = [c.strip() for c in row_s.strip("|").split("|")]
                # Skip separator row (---|---)
                if r_idx == 1 and all(set(c.replace("-", "").replace(":", "").strip()) == set() for c in cells):
                    continue
                rows.append(cells)

            if rows:
                n_cols = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=n_cols)
                table.style = "Table Grid"
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r_i, row_vals in enumerate(rows):
                    for c_i in range(n_cols):
                        val = row_vals[c_i] if c_i < len(row_vals) else ""
                        cell = table.cell(r_i, c_i)
                        cell.text = ""
                        cp = cell.paragraphs[0]
                        cp.paragraph_format.space_before = Pt(2)
                        cp.paragraph_format.space_after = Pt(2)
                        _add_formatted_runs(cp, val)
                        if r_i == 0:
                            for run in cp.runs:
                                run.bold = True
                        for run in cp.runs:
                            run.font.size = Pt(9.0)
                doc.add_paragraph()
                table_count += 1
            continue

        # Blockquote / callouts
        if stripped.startswith(">"):
            quote_text = stripped.lstrip(">").strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            r = p.add_run(quote_text)
            r.italic = True
            r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
            para_count += 1
            i += 1
            continue

        # Bullet lists
        if stripped.startswith("- ") or stripped.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, stripped[2:].strip())
            para_count += 1
            i += 1
            continue

        # Numbered lists
        if re.match(r"^\d+\.\s+", stripped):
            item_txt = re.sub(r"^\d+\.\s+", "", stripped)
            p = doc.add_paragraph(style="List Number")
            _add_formatted_runs(p, item_txt)
            para_count += 1
            i += 1
            continue

        # Normal paragraph (coalesce consecutive plain lines)
        buf = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("```")
                or nxt == "$$"
                or nxt.startswith(">")
                or nxt.startswith("- ")
                or nxt.startswith("* ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            buf.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        _add_formatted_runs(p, " ".join(buf))
        para_count += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return {"headings": heading_count, "tables": table_count, "paragraphs": para_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OpenModel Markdown manuscript to Word .docx.")
    parser.add_argument("--input", type=str, default="manuscript/OpenModel_v1_Empirical_Study.md")
    parser.add_argument("--output", type=str, default="manuscript/OpenModel_v1_Empirical_Study.docx")
    args = parser.parse_args()

    stats = markdown_to_docx(Path(args.input), Path(args.output))
    # Verify round-trip read
    verify_doc = Document(args.output)
    print(f"Exported {args.output}: {stats} (verified paragraphs={len(verify_doc.paragraphs)}, tables={len(verify_doc.tables)})")


if __name__ == "__main__":
    main()
