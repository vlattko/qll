"""Build MDPI AI submission DOCX files from the official MDPI template (ai-template.dot).

Produces:
  - main.docx          (using official ai-template.dot styles, header/footer, Academic Editor box, Disclaimer, OMML math)
  - supplementary.docx (using official ai-template.dot styles, header/footer, OMML math)
  - cover_letter.docx  (clean business letter in Palatino Linotype from cover_letter.md)
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import io
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIGS = ROOT / "results" / "figures"
DEFAULT_TEMPLATE = Path(r"C:\Users\Korisnik\Downloads\ai-template.dot")
PANDOC_EXE = Path(r"C:\Program Files\Pandoc\pandoc.exe")

FONT_NAME = "Palatino Linotype"
MONO_FONT = "Consolas"

# MDPI A4 layout geometry observed inside ai-template.dot:
# Printable width = 8.268 - 0.5 - 0.5 = 7.268 in; body left indent = 2608 dxa (~1.811 in);
# content column width = 7857 dxa (~5.456 in).
MDPI_IND_DXA = 2608
MDPI_COL_DXA = 7857


class MathRegistry:
    """Batch-compile LaTeX inline $...$ spans into native Word OMML (<m:oMath>) nodes via Pandoc."""

    def __init__(self) -> None:
        self._expr_to_id: dict[str, int] = {}
        self._id_to_expr: list[str] = []
        self._id_to_omath: dict[int, etree._Element] = {}

    def tokenize(self, text: str) -> str:
        """Replace inline $...$ spans with @@MATH:<id>@@ (converting plain signed numbers directly)."""
        def repl(m: re.Match[str]) -> str:
            expr = m.group(1).strip()
            if expr == "-":
                return "-"
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", expr):
                return expr
            if expr not in self._expr_to_id:
                idx = len(self._id_to_expr)
                self._expr_to_id[expr] = idx
                self._id_to_expr.append(expr)
            else:
                idx = self._expr_to_id[expr]
            return f"@@MATH:{idx}@@"

        return re.sub(r"\$([^$]+)\$", repl, text)

    def compile_all(self) -> None:
        if not self._id_to_expr:
            return
        assert PANDOC_EXE.exists(), f"Pandoc not found at {PANDOC_EXE}"
        lines = [f"MSTART{i:04d} ${expr}$ MEND{i:04d}\n\n" for i, expr in enumerate(self._id_to_expr)]
        with tempfile.TemporaryDirectory() as td:
            p_tex = Path(td) / "math_batch.tex"
            p_docx = Path(td) / "math_batch.docx"
            p_tex.write_text("\n".join(lines), encoding="utf-8")
            subprocess.run(
                [str(PANDOC_EXE), str(p_tex), "-f", "latex", "-t", "docx", "-o", str(p_docx)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            with zipfile.ZipFile(p_docx, "r") as zf:
                root = etree.fromstring(zf.read("word/document.xml"))
        ns = {
            "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
            "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
        }
        for p in root.findall(".//w:p", ns):
            txt = "".join(p.xpath(".//w:t/text()", namespaces=ns))
            m = re.match(r"MSTART(\d{4}).*MEND(\d{4})", txt)
            om = p.findall(".//m:oMath", ns)
            if m and om:
                self._id_to_omath[int(m.group(1))] = om[0]
        missing = [self._id_to_expr[i] for i in range(len(self._id_to_expr)) if i not in self._id_to_omath]
        assert not missing, f"Failed to compile OMML for expressions: {missing}"

    def get_omath(self, idx: int) -> etree._Element:
        return deepcopy(self._id_to_omath[idx])


def load_mdpi_template(template_path: Path) -> Document:
    """Load an MDPI .dot/.dotx Word template into python-docx by swapping its content type in memory."""
    assert template_path.exists(), f"MDPI template not found: {template_path}"
    buf = io.BytesIO()
    with zipfile.ZipFile(template_path, "r") as zin, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                    b"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
                )
            zout.writestr(item, data)
    buf.seek(0)
    return Document(buf)


def clear_paragraph_runs(p) -> None:
    for r in list(p.runs):
        r._element.getparent().remove(r._element)


def insert_elem_before(anchor_el, elem) -> None:
    anchor_el.addprevious(elem)


def set_para_default_font_size(p, pt_val: float) -> None:
    pPr = p._p.get_or_add_pPr()
    rPr = pPr.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        pPr.append(rPr)
    for tag in ("w:sz", "w:szCs"):
        for old in rPr.findall(qn(tag)):
            rPr.remove(old)
        el = OxmlElement(tag)
        el.set(qn("w:val"), str(int(round(pt_val * 2))))
        rPr.append(el)


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_mdpi_indent_and_width(table, total_dxa: int = MDPI_COL_DXA, ind_dxa: int = MDPI_IND_DXA) -> None:
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblInd", "w:tblLayout", "w:tblBorders"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)

    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(total_dxa))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)

    tblInd = OxmlElement("w:tblInd")
    tblInd.set(qn("w:w"), str(ind_dxa))
    tblInd.set(qn("w:type"), "dxa")
    tblPr.append(tblInd)

    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)

    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH", "left", "right", "insideV"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tblPr.append(borders)


def apply_col_widths(table, col_widths_dxa: list[int]) -> None:
    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for gc in list(tblGrid.findall(qn("w:gridCol"))):
            tblGrid.remove(gc)
        for w in col_widths_dxa:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(w))
            tblGrid.append(gc)
    for row in table.rows:
        for c_idx, w in enumerate(col_widths_dxa):
            tcPr = row.cells[c_idx]._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(w))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)


def set_booktabs_borders(table, has_header: bool = True) -> None:
    n_rows = len(table.rows)
    for r_idx, row in enumerate(table.rows):
        for cell in row.cells:
            set_cell_margins(cell)
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcBorders")):
                tcPr.remove(old)
            tcB = OxmlElement("w:tcBorders")
            for edge in ("top", "bottom", "left", "right"):
                b = OxmlElement(f"w:{edge}")
                if edge == "top" and r_idx == 0:
                    b.set(qn("w:val"), "single")
                    b.set(qn("w:sz"), "10")
                    b.set(qn("w:color"), "000000")
                elif edge == "bottom" and has_header and r_idx == 0:
                    b.set(qn("w:val"), "single")
                    b.set(qn("w:sz"), "6")
                    b.set(qn("w:color"), "000000")
                elif edge == "bottom" and r_idx == n_rows - 1:
                    b.set(qn("w:val"), "single")
                    b.set(qn("w:sz"), "10")
                    b.set(qn("w:color"), "000000")
                else:
                    b.set(qn("w:val"), "none")
                tcB.append(b)
            tcPr.append(tcB)


def add_rich_runs(
    p,
    text: str,
    math_reg: MathRegistry | None = None,
    base_size: float | None = None,
    base_italic: bool = False,
    base_bold: bool = False,
    allow_bold_tags: bool = False,
    font_name: str = FONT_NAME,
) -> None:
    """Render inline @@MATH:id@@ OMML nodes, `code`, *italic*, and (in references) **bold** spans."""
    if math_reg is not None and "$" in text:
        raise ValueError(f"Un-tokenized $ math delimiter left in text: {text[:120]}")
    pattern = (
        r"(@@MATH:\d+@@|\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)"
        if allow_bold_tags
        else r"(@@MATH:\d+@@|`[^`]+`|\*[^*]+\*)"
    )
    tokens = re.split(pattern, text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("@@MATH:") and tok.endswith("@@"):
            assert math_reg is not None
            idx = int(tok[7:-2])
            omath = math_reg.get_omath(idx)
            p._p.append(omath)
        elif allow_bold_tags and tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.font.name = font_name
            if base_size is not None:
                r.font.size = Pt(base_size)
            r.bold = True
            r.italic = base_italic
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = MONO_FONT
            if base_size is not None:
                r.font.size = Pt(max(base_size - 1.0, 7.5))
            r.italic = base_italic
            r.bold = base_bold
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.font.name = font_name
            if base_size is not None:
                r.font.size = Pt(base_size)
            r.italic = True
            r.bold = base_bold
        else:
            r = p.add_run(tok)
            r.font.name = font_name
            if base_size is not None:
                r.font.size = Pt(base_size)
            r.italic = base_italic
            r.bold = base_bold


def decode_latex_accents(s: str) -> str:
    replacements = [
        ("{\\'a}", "á"), ("\\'a", "á"),
        ("{\\'e}", "é"), ("\\'e", "é"),
        ("{\\'i}", "í"), ("\\'i", "í"), ("{\\'\\i}", "í"), ("\\'\\i", "í"),
        ("{\\'o}", "ó"), ("\\'o", "ó"),
        ("{\\'u}", "ú"), ("\\'u", "ú"),
        ("{\\v c}", "č"), ("\\v c", "č"), ("{\\v{c}}", "č"),
        ("{\\v s}", "š"), ("\\v s", "š"), ("{\\v z}", "ž"), ("\\v z", "ž"),
        ("\\&", "&"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = s.replace("{", "").replace("}", "")
    return s


def format_mdpi_author(raw_author: str) -> str:
    """Convert BibTeX author ('Last, First Middle' or '{Team Name}') to MDPI 'Last, F.M.' format."""
    a = decode_latex_accents(raw_author).strip()
    if "," not in a:
        return a
    last, firsts = [part.strip() for part in a.split(",", 1)]
    initials = []
    for token in re.split(r"\s+", firsts):
        if not token:
            continue
        if "-" in token:
            sub = "-".join(f"{seg[0].upper()}." for seg in token.split("-") if seg)
            initials.append(sub)
        else:
            initials.append(f"{token[0].upper()}.")
    return f"{last}, {''.join(initials)}"


def format_mdpi_refs(tex_text: str, bib_text: str) -> tuple[str, list[str]]:
    """Parse \\cite{...} in order of appearance and format verified MDPI AI references."""
    entries: dict[str, tuple[str, dict[str, str]]] = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", bib_text, re.S):
        etype, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        fields: dict[str, str] = {}
        for line in body.splitlines():
            fm = re.match(r"^\s*(\w+)\s*=\s*(.+?)\s*,?\s*$", line)
            if not fm:
                continue
            k = fm.group(1).lower()
            raw_v = fm.group(2).strip()
            if raw_v.startswith("{") and raw_v.endswith("}"):
                raw_v = raw_v[1:-1]
            v = re.sub(r"\s+", " ", raw_v).strip()
            fields[k] = v
        entries[key] = (etype, fields)

    order: list[str] = []

    def repl(match: re.Match[str]) -> str:
        keys = [k.strip() for k in match.group(1).split(",")]
        nums = []
        for k in keys:
            assert k in entries, f"Missing bib key: {k}"
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        nums_sorted = sorted(nums)
        parts = []
        i = 0
        while i < len(nums_sorted):
            j = i
            while j + 1 < len(nums_sorted) and nums_sorted[j + 1] == nums_sorted[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"{nums_sorted[i]}–{nums_sorted[j]}")
            else:
                parts.extend(str(n) for n in nums_sorted[i : j + 1])
            i = j + 1
        return "[" + ",".join(parts) + "]"

    resolved_text = re.sub(r"\\cite\{([^}]+)\}", repl, tex_text)

    formatted_refs: list[str] = []
    for k in order:
        etype, f = entries[k]
        raw_auth_list = re.split(r"\s+and\s+", f.get("author", ""))
        authors = "; ".join(format_mdpi_author(a) for a in raw_auth_list if a.strip())
        if authors and not authors.endswith("."):
            authors += "."
        title = decode_latex_accents(f.get("title", "")).strip()
        year = decode_latex_accents(f.get("year", "")).strip()

        if etype == "book":
            pub = decode_latex_accents(f.get("publisher", "")).strip()
            addr = decode_latex_accents(f.get("address", "")).strip()
            isbn = decode_latex_accents(f.get("isbn", "")).strip()
            doi = decode_latex_accents(f.get("doi", "")).strip()
            line = f"{authors} *{title}*; {pub}: {addr}, **{year}**; ISBN {isbn}; doi:{doi}."
        elif etype == "misc":
            hp = decode_latex_accents(f.get("howpublished", "")).strip()
            url = decode_latex_accents(f.get("url", "")).strip()
            mon = decode_latex_accents(f.get("month", "")).strip().title()
            line = f"{authors} {title}. {hp}, {mon + ' ' if mon else ''}**{year}**. Available online: {url}."
        else:
            venue = decode_latex_accents(f.get("journal") or f.get("booktitle") or "").strip()
            vol = decode_latex_accents(f.get("volume", "")).strip()
            num = decode_latex_accents(f.get("number", "")).strip()
            pages = decode_latex_accents(f.get("pages", "")).replace("--", "-").strip()
            doi = decode_latex_accents(f.get("doi", "")).strip()
            note = decode_latex_accents(f.get("note", "")).strip()

            if venue.startswith("arXiv preprint "):
                line = f"{authors} {title}. *arXiv* **{year}**, {venue.replace('arXiv preprint ', '')}."
            else:
                tail = []
                if venue:
                    tail.append(f"*{venue}*")
                if year:
                    tail[0] = f"{tail[0]} **{year}**" if tail else f"**{year}**"
                if vol:
                    vstr = f"*{vol}*"
                    if num:
                        vstr += f"({num})"
                    tail.append(vstr)
                if pages:
                    tail.append(pages)
                line = f"{authors} {title}. " + ", ".join(tail)
                if doi:
                    line += f"; doi:{doi}"
                if note and "arXiv:" in note:
                    line += f"; {note}"
                line += "."
        formatted_refs.append(line)
    return resolved_text, formatted_refs


def clean_tex_para(raw: str, math_reg: MathRegistry) -> str:
    """Tokenize $...$ math FIRST (before text regexes), then normalize remaining LaTeX prose."""
    t = re.sub(r"\s+", " ", raw).strip()
    t = math_reg.tokenize(t)
    t = t.replace("Freedman--Lane", "Freedman-Lane").replace("Smith--Hazel", "Smith-Hazel")
    t = t.replace("--", " to ")
    t = t.replace("~", " ").replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    t = t.replace("``", "\"").replace("''", "\"")
    t = t.replace("vs.\\", "vs.").replace("i.i.d.\\", "i.i.d.")
    t = t.replace("Table \\ref{tab:g4_summary}", "Table 1")
    t = t.replace("Table \\ref{tab:qtl_main}", "Table 2")
    t = t.replace("Table \\ref{tab:transplant}", "Table 3")
    t = t.replace("Table \\ref{tab:soups_all}", "Table 4")
    t = t.replace("Figure \\ref{fig:cka}", "Figure 1")
    t = t.replace("Figure \\ref{fig:qtl_lod}", "Figure 2")
    t = t.replace("Figure \\ref{fig:transplant}", "Figure 3")
    t = t.replace("Figure \\ref{fig:modern}", "Figure 4")
    t = re.sub(r"\\ref\{tab:g4_summary\}", "1", t)
    t = re.sub(r"\\ref\{tab:qtl_main\}", "2", t)
    t = re.sub(r"\\ref\{tab:transplant\}", "3", t)
    t = re.sub(r"\\ref\{tab:soups_all\}", "4", t)
    t = re.sub(r"\\ref\{fig:cka\}", "1", t)
    t = re.sub(r"\\ref\{fig:qtl_lod\}", "2", t)
    t = re.sub(r"\\ref\{fig:transplant\}", "3", t)
    t = re.sub(r"\\ref\{fig:modern\}", "4", t)
    t = re.sub(r"\\texttt\{([^}]+)\}", r"`\1`", t)
    t = re.sub(r"\\textit\{([^}]+)\}", r"*\1*", t)
    t = re.sub(r"\\url\{([^}]+)\}", r"\1", t)
    return t


def add_mdpi_para(
    doc: Document,
    anchor_el,
    style_name: str,
    text: str = "",
    math_reg: MathRegistry | None = None,
    allow_bold_tags: bool = False,
):
    p = doc.add_paragraph(style=style_name)
    if text:
        add_rich_runs(p, text, math_reg=math_reg, allow_bold_tags=allow_bold_tags)
    if anchor_el is not None:
        insert_elem_before(anchor_el, p._element)
    return p


def add_mdpi_labeled(
    doc: Document, anchor_el, style_name: str, label: str, text: str, math_reg: MathRegistry | None = None
):
    p = doc.add_paragraph(style=style_name)
    rl = p.add_run(label + " ")
    rl.bold = True
    add_rich_runs(p, text, math_reg=math_reg)
    if anchor_el is not None:
        insert_elem_before(anchor_el, p._element)
    return p


def add_mdpi_table(
    doc: Document,
    anchor_el,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_dxa: list[int],
    math_reg: MathRegistry,
    font_size: float = 8.0,
) -> None:
    cp = doc.add_paragraph(style="MDPI_4.1_table_caption")
    set_para_default_font_size(cp, 9.0)
    prefix, rest = caption.split(".", 1)
    r1 = cp.add_run(prefix + ".")
    r1.bold = True
    add_rich_runs(cp, rest, math_reg=math_reg, base_size=9.0)
    if anchor_el is not None:
        insert_elem_before(anchor_el, cp._element)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    set_table_mdpi_indent_and_width(tbl, sum(col_widths_dxa), MDPI_IND_DXA)
    apply_col_widths(tbl, col_widths_dxa)

    for c_idx, h in enumerate(headers):
        p = tbl.rows[0].cells[c_idx].paragraphs[0]
        p.style = doc.styles["MDPI_4.2_table_body"]
        set_para_default_font_size(p, font_size)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        add_rich_runs(p, h, math_reg=math_reg, base_size=font_size, base_bold=True)

    for r_idx, row_data in enumerate(rows, start=1):
        for c_idx, val in enumerate(row_data):
            p = tbl.rows[r_idx].cells[c_idx].paragraphs[0]
            p.style = doc.styles["MDPI_4.2_table_body"]
            set_para_default_font_size(p, font_size)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_rich_runs(p, val, math_reg=math_reg, base_size=font_size)

    set_booktabs_borders(tbl, has_header=True)
    if anchor_el is not None:
        insert_elem_before(anchor_el, tbl._tbl)


def add_mdpi_figure(
    doc: Document, anchor_el, img_path: Path, caption: str, math_reg: MathRegistry, width_in: float = 5.3
) -> None:
    assert img_path.exists(), f"Missing image: {img_path}"
    ip = doc.add_paragraph(style="MDPI_5.2_figure")
    pPr = ip._p.get_or_add_pPr()
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), str(MDPI_IND_DXA))
    pPr.append(ind)
    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ip.add_run().add_picture(str(img_path), width=Inches(min(width_in, 5.4)))
    if anchor_el is not None:
        insert_elem_before(anchor_el, ip._element)

    cp = doc.add_paragraph(style="MDPI_5.1_figure_caption")
    set_para_default_font_size(cp, 9.0)
    prefix, rest = caption.split(".", 1)
    r1 = cp.add_run(prefix + ".")
    r1.bold = True
    add_rich_runs(cp, rest, math_reg=math_reg, base_size=9.0)
    if anchor_el is not None:
        insert_elem_before(anchor_el, cp._element)


def add_mdpi_side_by_side_figure(
    doc: Document,
    anchor_el,
    img_left: Path,
    img_right: Path,
    caption: str,
    math_reg: MathRegistry,
    each_width_in: float = 2.65,
) -> None:
    assert img_left.exists() and img_right.exists()
    tbl = doc.add_table(rows=1, cols=2)
    set_table_mdpi_indent_and_width(tbl, MDPI_COL_DXA, MDPI_IND_DXA)
    apply_col_widths(tbl, [MDPI_COL_DXA // 2, MDPI_COL_DXA - MDPI_COL_DXA // 2])
    for ci, img_p in enumerate((img_left, img_right)):
        p = tbl.rows[0].cells[ci].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(img_p), width=Inches(each_width_in))
    if anchor_el is not None:
        insert_elem_before(anchor_el, tbl._tbl)

    cp = doc.add_paragraph(style="MDPI_5.1_figure_caption")
    set_para_default_font_size(cp, 9.0)
    prefix, rest = caption.split(".", 1)
    r1 = cp.add_run(prefix + ".")
    r1.bold = True
    add_rich_runs(cp, rest, math_reg=math_reg, base_size=9.0)
    if anchor_el is not None:
        insert_elem_before(anchor_el, cp._element)


def strip_template_body_between(doc: Document, start_after_el, end_before_el) -> None:
    body_el = doc._body._body
    removing = False
    for child in list(body_el):
        if child is start_after_el:
            removing = True
            continue
        if child is end_before_el:
            break
        if removing:
            body_el.remove(child)


def build_main_docx(template_path: Path) -> None:
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    bib = (HERE / "references.bib").read_text(encoding="utf-8")
    resolved_tex, refs_list = format_mdpi_refs(tex, bib)

    math_reg = MathRegistry()

    # Pre-tokenize ALL content before calling math_reg.compile_all() once
    abs_m = re.search(r"\\abstract\{(.*?)\}\s*\n", resolved_tex, re.S)
    kw_m = re.search(r"\\keyword\{(.*?)\}\s*\n", resolved_tex, re.S)
    abs_clean = clean_tex_para(abs_m.group(1), math_reg)
    kw_clean = clean_tex_para(kw_m.group(1), math_reg)

    body_start = resolved_tex.index("\\section{Introduction}")
    body_end = resolved_tex.index("\\supplementary{")
    body = resolved_tex[body_start:body_end]
    body = re.sub(r"\\begin\{table\}.*?\\label\{([^}]+)\}.*?\\end\{table\}", r"\n@@TABLE:\1@@\n", body, flags=re.S)
    body = re.sub(r"\\begin\{figure\}.*?\\label\{([^}]+)\}.*?\\end\{figure\}", r"\n@@FIG:\1@@\n", body, flags=re.S)
    body = body.replace("\\vspace{6pt}", "")

    tables_spec = {
        "tab:g4_summary": (
            r"Table 1. Gate G4 functional integrity verification across representative crosses. All identity mosaics reproduce parent logits to $0.00 \times 10^0$ tolerance and median 50/50 mosaic loss remains well below the $1.05 \max(\mathcal{L}_A, \mathcal{L}_B)$ threshold.",
            ["Model Cross", "Granularities (Loci)", "Max Diff", r"Parent Loss ($\mathcal{L}_A / \mathcal{L}_B$)", "Median Loss", "Threshold"],
            [
                ["Qwen2.5-0.5B A0xA2", "26 / 50 / 410", r"$0.00 \times 10^0$", "2.8570 / 2.8603", "2.8582 to 2.8583", "3.0033"],
                ["Qwen2.5-0.5B A1xA3", "26 / 50 / 410", r"$0.00 \times 10^0$", "2.8697 / 2.8699", "2.8697 to 2.8698", "3.0134"],
                ["Qwen3.5-0.8B A0xA2", "26 / 50 / 266", r"$0.00 \times 10^0$", "2.9757 / 2.9794", "2.9763 to 2.9778", "3.1284"],
                ["Qwen3.5-2B A0xA2", "26 / 50 / 266", r"$0.00 \times 10^0$", "2.7780 / 2.7798", "2.7785 to 2.7795", "2.9188"],
                ["Gemma-4-E2B A0xA2", "37 / 72 / 352", r"$0.00 \times 10^0$", "5.5511 / 5.7211", "5.6234 to 5.6390", "6.0071"],
                ["Gemma-4-E4B A0xA2", "44 / 86 / 464", r"$0.00 \times 10^0$", "5.5013 / 5.8530", "5.6254 to 5.6727", "6.1457"],
            ],
            [1750, 1250, 820, 1450, 1587, 1000],
        ),
        "tab:qtl_main": (
            r"Table 2. Freedman-Lane QTL five-fold cross-validated $R^2$, significant locus count ($n_{\mathrm{sig}}$ at $\alpha = 0.05$), and shallow depth-enrichment $p$-values at G-block granularity across crosses and architectures.",
            ["Model / Cross", r"$n$", r"Reward CV $R^2$ ($n_{\mathrm{sig}}$)", r"LM Loss CV $R^2$ ($n_{\mathrm{sig}}$)", r"KL CV $R^2$ ($n_{\mathrm{sig}}$)", r"KL $p$"],
            [
                ["Qwen2.5-0.5B A0xA2 (s0 to s2)", r"$3 \times 256$", "0.033 to 0.656 (0 to 3)", "0.774 to 0.824 (3 to 5)", "0.845 to 0.873 (4 to 8)", "0.001"],
                ["Qwen2.5-0.5B A1xA3_final", "256", "0.449 (4)", "0.982 (3)", "0.829 (5)", "0.082"],
                ["Qwen2.5-0.5B A1xA5_final", "256", "-0.004 (0)", "0.887 (3)", "0.849 (3)", "0.465"],
                ["Qwen2.5-1.5B A0xA2", "256", "0.349 (5)", "0.030 (1)", "0.892 (4)", "0.001"],
                ["Gemma-2-2B A0xA2", "192", "-0.045 (0)", "0.509 (5)", "0.728 (3)", "0.929"],
                ["SmolLM2-1.7B A0xA2 (null)", "192", "1.000 (0)", "-0.047 (0)", "-0.046 (1)", "0.559"],
                ["Qwen3.5-0.8B A0xA2", "192", "0.867 (4)", "0.925 (1)", "0.922 (4)", "0.001"],
                ["Qwen3.5-2B A0xA2", "128", "-0.023 (0)", "0.864 (3)", "0.912 (3)", "0.001"],
                ["Gemma-4-E2B A0xA2", "128", "-0.073 (0)", "0.893 (2)", "0.916 (2)", "0.389"],
                ["Gemma-4-E4B A0xA2", "96", "0.019 (0)", "0.799 (1)", "0.635 (4)", "0.978"],
            ],
            [1850, 650, 1600, 1600, 1557, 600],
        ),
        "tab:transplant": (
            r"Table 3. Reciprocal transplantation on untouched prompts ($n = 384$). Rescue reverts candidate hotspots from Parent B (RL child) back to Parent A; Transfer places only candidate hotspots from Parent B into Parent A.",
            ["Cross / Transplanted Loci", "Metric", "Parent A", "Parent B (Child)", "Rescue", "Transfer"],
            [
                ["A0xA2 (L2+L3 MLPs, 3 seeds)", "Accuracy", "0.0781", "0.2526 to 0.2969", "0.2734 to 0.2865", "0.0964 to 0.1016"],
                ["A0xA2 (L2+L3 MLPs, 3 seeds)", "LM Loss", "2.4863", "2.4876 to 2.4881", "2.4868 to 2.4873", "2.4868 to 2.4871"],
                ["A1xA3_final (L21 MLP, s0)", "Accuracy", "0.2865", "0.3698", "0.3672", "0.2865"],
                ["A1xA3_final (L21 MLP, s0)", "LM Loss", "2.4988", "2.5028", "2.4997", "2.5012"],
                ["Gemma-2-2B (L12 Attn+MLP, L14 MLP)", "Accuracy", "0.1094", "0.3047", "0.2943", "0.1354"],
                ["Gemma-2-2B (L12 Attn+MLP, L14 MLP)", "LM Loss", "4.5948", "4.6038", "4.6023", "4.5960"],
            ],
            [2100, 850, 850, 1350, 1350, 1357],
        ),
        "tab:soups_all": (
            r"Table 4. Held-out evaluation ($n = 384$, prompts 128 to 511) comparing Parent A, Parent B, Uniform 50/50 Soup, best-accuracy QLL Soup, and lowest-forgetting discrete QLL Soup across all learning crosses.",
            ["Model Cross", "Parent A (Acc/Loss)", "Parent B (Acc/Loss)", "Uniform 50/50", "Best Acc QLL", r"Low-Loss QLL ($\lambda$)"],
            [
                ["Qwen2.5-0.5B A0xA2 (s0)", "0.1776 / 2.4863", "0.3526 / 2.4881", "0.3109 / 2.4870", "0.3318 / 2.4866", "0.3188 / 2.4866 (2.0)"],
                ["Qwen2.5-0.5B A0xA2 (s1)", "0.1776 / 2.4863", "0.3969 / 2.4876", "0.3292 / 2.4868", "0.3812 / 2.4875", "0.3370 / 2.4863 (2.0)"],
                ["Qwen2.5-0.5B A0xA2 (s2)", "0.1776 / 2.4863", "0.3813 / 2.4880", "0.3214 / 2.4869", "0.3760 / 2.4872", "0.3552 / 2.4864 (1.0)"],
                ["Qwen2.5-0.5B A1xA3 (s0)", "0.3919 / 2.4988", "0.4698 / 2.5028", "0.3549 / 2.5003", "0.4307 / 2.4992", "0.3865 / 2.4982 (2.0)"],
                ["Qwen2.5-1.5B A0xA2", "0.2870 / 2.2159", "0.5167 / 2.2167", "0.4099 / 2.2163", "0.4383 / 2.2163", "0.4307 / 2.2162 (1.0)"],
                ["Gemma-2-2B A0xA2", "0.1760 / 4.8187", "0.4036 / 4.8294", "0.3299 / 4.8248", "0.3477 / 4.8255", "0.3057 / 4.8175 (2.0)"],
                ["Qwen3.5-0.8B A0xA2", "0.2221 / 2.6333", "0.7951 / 2.6366", "0.6956 / 2.6336", "0.7896 / 2.6330", "0.7583 / 2.6302 (2.0)"],
                ["Qwen3.5-2B A0xA2", "0.3518 / 2.4145", "0.8406 / 2.4150", "0.8247 / 2.4145", "0.8797 / 2.4138", "0.8367 / 2.4125 (1.0)"],
                ["Gemma-4-E2B A0xA2", "0.1979 / 4.4170", "0.3865 / 4.5560", "0.3206 / 4.4889", "0.3734 / 4.5070", "0.3208 / 4.4123 (2.0)"],
                ["Gemma-4-E4B A0xA2", "0.2867 / 4.4666", "0.1000 / 4.8217", "0.1208 / 4.6080", "0.2859 / 4.4361", "0.2859 / 4.4361 (2.0)"],
                ["SmolLM2-1.7B (null)", "0.2404 / 2.2904", "0.2401 / 2.2904", "0.2352 / 2.2904", "0.2404 / 2.2904", "0.2344 / 2.2904 (0.25)"],
            ],
            [1650, 1180, 1180, 1180, 1210, 1457],
        ),
    }

    tokenized_tables = {}
    for tkey, (cap, hdrs, rws, widths) in tables_spec.items():
        tokenized_tables[tkey] = (
            math_reg.tokenize(cap),
            [math_reg.tokenize(h) for h in hdrs],
            [[math_reg.tokenize(c) for c in row] for row in rws],
            widths,
        )

    fig_captions = {
        "fig:cka": math_reg.tokenize(
            "Figure 1. Clean CKA relative to the base model Qwen2.5-0.5B (A0) across transformer layers after removing attention-sink outliers at token 0. Shallow layers remain conserved (> 0.999) across all supervised and RL arms, while representational changes localize to deeper layers."
        ),
        "fig:qtl_lod": math_reg.tokenize(
            "Figure 2. Freedman-Lane LOD profiles for Pile LM loss across G-block loci in Qwen2.5-0.5B. Left: Pure GRPO (A0xA2) concentrates forgetting in shallow L2 and L3 MLPs. Right: SFT-then-GRPO (A1xA3_final) shifts the dominant hotspot to deep Layer 21."
        ),
        "fig:transplant": math_reg.tokenize(
            "Figure 3. Reciprocal transplantation across A0xA2 (L2+L3 MLPs, 3 seeds) and A1xA3_final (L21 MLP, seed 0), demonstrating causal separation between task accuracy and pretraining LM loss degradation."
        ),
        "fig:modern": math_reg.tokenize(
            r"Figure 4. Cross-architecture validation of QLL across Qwen3.5-0.8B, Qwen3.5-2B, Gemma-4-E2B, and Gemma-4-E4B. Top row: Held-out accuracy versus Pile LM loss showing QLL discrete and continuous selection soups dominating uniform 50/50 souping, including transgressive accuracy above Parent B in Qwen3.5-2B and catastrophic-drift recovery in Gemma-4-E4B. Bottom row: Freedman-Lane G-block LOD profiles showing architectural divergence in forgetting and KL hotspots (dotted line: $\alpha = 0.05$ permutation threshold)."
        ),
    }

    parsed_blocks: list[tuple[str, str]] = []
    sec_num = 0
    sub_num = 0
    for block in re.split(r"\n\s*\n", body):
        blk = block.strip()
        if not blk:
            continue
        if blk.startswith("\\section{"):
            sec_num += 1
            sub_num = 0
            title = clean_tex_para(re.match(r"\\section\{([^}]+)\}", blk).group(1), math_reg)
            parsed_blocks.append(("h1", f"{sec_num}. {title}"))
        elif blk.startswith("\\subsection{"):
            sub_num += 1
            title = clean_tex_para(re.match(r"\\subsection\{([^}]+)\}", blk).group(1), math_reg)
            parsed_blocks.append(("h2", f"{sec_num}.{sub_num}. {title}"))
        elif blk.startswith("@@TABLE:"):
            tkey = blk.split("@@TABLE:")[1].split("@@")[0]
            parsed_blocks.append(("table", tkey))
        elif blk.startswith("@@FIG:"):
            fkey = blk.split("@@FIG:")[1].split("@@")[0]
            parsed_blocks.append(("fig", fkey))
        else:
            parsed_blocks.append(("prose", clean_tex_para(blk, math_reg)))

    back_items = [
        ("supplementary", "Supplementary Materials:"),
        ("authorcontributions", "Author Contributions:"),
        ("funding", "Funding:"),
        ("institutionalreview", "Institutional Review Board Statement:"),
        ("informedconsent", "Informed Consent Statement:"),
        ("dataavailability", "Data Availability Statement:"),
        ("acknowledgments", "Acknowledgments:"),
        ("conflictsofinterest", "Conflicts of Interest:"),
    ]
    parsed_back: list[tuple[str, str]] = []
    for cmd, lbl in back_items:
        bm = re.search(rf"\\{cmd}\{{(.*?)\}}\s*\n", resolved_tex, re.S)
        if bm:
            parsed_back.append((lbl, clean_tex_para(bm.group(1), math_reg)))

    # Batch-compile ALL LaTeX $...$ math expressions into OMML once
    math_reg.compile_all()

    # Build DOCX inside ai-template.dot
    doc = load_mdpi_template(template_path)
    p_type, p_title, p_auth, p_aff1, p_aff2, p_corres, p_abs_hdr, p_abs_txt, p_kw, p_line = doc.paragraphs[:10]
    p_notes = doc.paragraphs[-1]

    clear_paragraph_runs(p_type)
    p_type.add_run("Article")

    clear_paragraph_runs(p_title)
    p_title.add_run("Quantitative Language Loci for Causal Dissection of Reinforcement Learning Fine-Tuning and Selection-Theory Model Soups")

    clear_paragraph_runs(p_auth)
    r_name = p_auth.add_run("Vlatko Galic ")
    r_name.bold = True
    r_sup = p_auth.add_run("1,*")
    r_sup.bold = True
    r_sup.font.superscript = True

    clear_paragraph_runs(p_aff1)
    r_a1 = p_aff1.add_run("1")
    r_a1.font.superscript = True
    p_aff1.add_run("\tIndependent Researcher, Zagreb, Croatia; vlatkog387@gmail.com")

    p_aff2._element.getparent().remove(p_aff2._element)

    clear_paragraph_runs(p_corres)
    r_cs = p_corres.add_run("*")
    r_cs.font.superscript = True
    p_corres.add_run("\tCorrespondence: vlatkog387@gmail.com")

    clear_paragraph_runs(p_abs_txt)
    add_rich_runs(p_abs_txt, abs_clean, math_reg=math_reg)

    clear_paragraph_runs(p_kw)
    rk_lbl = p_kw.add_run("Keywords: ")
    rk_lbl.bold = True
    add_rich_runs(p_kw, kw_clean, math_reg=math_reg)

    strip_template_body_between(doc, p_line._element, p_notes._element)
    anchor = p_notes._element

    for kind, val in parsed_blocks:
        if kind == "h1":
            add_mdpi_para(doc, anchor, "MDPI_2.1_heading1", val, math_reg=math_reg)
        elif kind == "h2":
            add_mdpi_para(doc, anchor, "MDPI_2.2_heading2", val, math_reg=math_reg)
        elif kind == "table":
            cap, hdrs, rws, widths = tokenized_tables[val]
            add_mdpi_table(doc, anchor, cap, hdrs, rws, widths, math_reg=math_reg, font_size=7.5 if val == "tab:soups_all" else 8.0)
        elif kind == "fig":
            cap = fig_captions[val]
            if val == "fig:cka":
                add_mdpi_figure(doc, anchor, FIGS / "fig1_same_layer_cka.png", cap, math_reg=math_reg, width_in=5.15)
            elif val == "fig:qtl_lod":
                add_mdpi_side_by_side_figure(
                    doc, anchor,
                    FIGS / "fig5_qtl_lod_A0xA2_G-block_lm_loss.png",
                    FIGS / "fig5_qtl_lod_A1xA3_final_G-block_lm_loss.png",
                    cap, math_reg=math_reg,
                )
            elif val == "fig:transplant":
                add_mdpi_figure(doc, anchor, FIGS / "fig12_reciprocal_transplant.png", cap, math_reg=math_reg, width_in=5.25)
            elif val == "fig:modern":
                add_mdpi_figure(doc, anchor, FIGS / "fig15_modern_architectures.png", cap, math_reg=math_reg, width_in=5.35)
        else:
            add_mdpi_para(doc, anchor, "MDPI_3.1_text", val, math_reg=math_reg)

    for lbl, txt in parsed_back:
        add_mdpi_labeled(doc, anchor, "MDPI_6.2_back_matter", lbl, txt, math_reg=math_reg)

    add_mdpi_para(doc, anchor, "MDPI_2.1_heading1", "Abbreviations")
    add_mdpi_para(doc, anchor, "MDPI_3.1_text", "The following abbreviations are used in this manuscript:")
    abbr_rows = [
        ["CKA", "Centered Kernel Alignment"],
        ["CRediT", "Contributor Roles Taxonomy"],
        ["GRPO", "Group Relative Policy Optimization"],
        ["KL", "Kullback-Leibler divergence"],
        ["LD", "Linkage Disequilibrium"],
        ["LM", "Language Modeling"],
        ["LOD", "Log-Odds Ratio"],
        ["MLP", "Multilayer Perceptron"],
        ["PLE", "Per-Layer Embeddings"],
        ["QLL", "Quantitative Language Loci"],
        ["QTL", "Quantitative Trait Loci"],
        ["RIL", "Recombinant Inbred Line"],
        ["RL", "Reinforcement Learning"],
        ["SFT", "Supervised Fine-Tuning"],
    ]
    abbr_tbl = doc.add_table(rows=len(abbr_rows), cols=2)
    set_table_mdpi_indent_and_width(abbr_tbl, MDPI_COL_DXA, MDPI_IND_DXA)
    apply_col_widths(abbr_tbl, [1500, MDPI_COL_DXA - 1500])
    for r_idx, (short, full) in enumerate(abbr_rows):
        for c_idx, txt in enumerate((short, full)):
            cell = abbr_tbl.rows[r_idx].cells[c_idx]
            set_cell_margins(cell, top=25, bottom=25, left=0, right=60)
            p = cell.paragraphs[0]
            p.style = doc.styles["MDPI_4.2_table_body"]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(txt)
            r.font.size = Pt(9.0)
    insert_elem_before(anchor, abbr_tbl._tbl)

    add_mdpi_para(doc, anchor, "MDPI_2.1_heading1", "References")
    for ref in refs_list:
        add_mdpi_para(doc, anchor, "MDPI_8.1_references", ref, allow_bold_tags=True)

    out_path = HERE / "main.docx"
    try:
        doc.save(out_path)
    except PermissionError:
        out_path = HERE / "main_updated.docx"
        doc.save(out_path)
    print(f"Wrote {out_path} (refs={len(refs_list)}, paragraphs={len(doc.paragraphs)}, tables={len(doc.tables)}, omath_formulas={len(math_reg._id_to_omath)})")


def build_supplementary_docx(template_path: Path) -> None:
    math_reg = MathRegistry()

    intro_txt = math_reg.tokenize(
        "This supplementary document provides full per-granularity Gate G0 and Gate G4 integrity metrics (Table S1), complete Smith-Hazel regularization sweeps across all eleven experimental crosses (Table S2), top localized Quantitative Language Loci (QLL) peaks for each phenotype across the evaluated model families (Table S3), and supporting figures documenting probe transfer, linkage disequilibrium decay, pretraining LD dynamics, sparse subnetwork overlap, and behavioral Track 2 localization (Figures S1 to S5)."
    )

    t_s1 = (
        math_reg.tokenize(r"Table S1. Complete Gate G0 (base plus Gaussian perturbation) and Gate G4 (parent-child cross) verification across models and granularities. Every mosaic achieves $0.00 \times 10^0$ identity-swap logit deviation and satisfies $M_{\mathrm{med}} \le 1.05 \max(\mathcal{L}_A, \mathcal{L}_B)$."),
        ["Model / Cross", "Granularity (Loci)", "Diff Pa / Pb", math_reg.tokenize(r"Parent Loss ($\mathcal{L}_A / \mathcal{L}_B$)"), "Median Loss", "Threshold"],
        [
            ["Qwen2.5-0.5B A0xA2", "G-layer (26) / G-block (50) / G-head (410)", "0.0 / 0.0", "2.8570 / 2.8603", "2.8582 to 2.8583", "3.0033"],
            ["Qwen2.5-0.5B A1xA3", "G-layer (26) / G-block (50) / G-head (410)", "0.0 / 0.0", "2.8697 / 2.8699", "2.8697 to 2.8698", "3.0134"],
            ["Qwen2.5-1.5B A0xA2", "G-layer (30) / G-block (58) / G-head (422)", "0.0 / 0.0", "2.6352 / 2.6353", "2.6352 to 2.6353", "2.7671"],
            ["Gemma-2-2B A0xA2", "G-layer (28) / G-block (54) / G-head (340)", "0.0 / 0.0", "5.7296 / 5.7382", "5.7334 to 5.7344", "6.0252"],
            ["SmolLM2-1.7B A0xA2", "G-layer (26) / G-block (50) / G-head (1562)", "0.0 / 0.0", "2.5596 / 2.5596", "2.5596", "2.6876"],
            ["Qwen3.5-0.8B (G0)", "G-layer (26) / G-block (50) / G-head (266)", "0.0 / 0.0", "2.9757 / 3.0995", "3.0290 to 3.0452", "3.2545"],
            ["Qwen3.5-0.8B A0xA2 (G4)", "G-layer (26) / G-block (50) / G-head (266)", "0.0 / 0.0", "2.9757 / 2.9794", "2.9763 to 2.9778", "3.1284"],
            ["Qwen3.5-2B (G0)", "G-layer (26) / G-block (50) / G-head (266)", "0.0 / 0.0", "2.7778 / 2.8807", "2.8225 to 2.8328", "3.0247"],
            ["Qwen3.5-2B A0xA2 (G4)", "G-layer (26) / G-block (50) / G-head (266)", "0.0 / 0.0", "2.7780 / 2.7798", "2.7785 to 2.7795", "2.9188"],
            ["Gemma-4-E2B (G0)", "G-layer (37) / G-block (72) / G-head (352)", "0.0 / 0.0", "5.5511 / 5.2180", "5.2547 to 5.4804", "5.8286"],
            ["Gemma-4-E2B A0xA2 (G4)", "G-layer (37) / G-block (72) / G-head (352)", "0.0 / 0.0", "5.5511 / 5.7211", "5.6234 to 5.6390", "6.0071"],
            ["Gemma-4-E4B (G0)", "G-layer (44) / G-block (86) / G-head (464)", "0.0 / 0.0", "5.5013 / 5.7650", "5.5347 to 5.6183", "6.0532"],
            ["Gemma-4-E4B A0xA2 (G4)", "G-layer (44) / G-block (86) / G-head (464)", "0.0 / 0.0", "5.5013 / 5.8530", "5.6254 to 5.6727", "6.1457"],
        ],
        [1550, 1950, 750, 1300, 1450, 857],
    )

    t_s2_rows_raw = [
        ["Qwen3.5-0.8B", "Parent A / Parent B / Uniform", "0.2221 / 2.6333 (Pa)", "0.7951 / 2.6366 (Pb) | Uni: 0.6956 / 2.6336"],
        ["Qwen3.5-0.8B", r"$\lambda = 0.0$", "0.7888 / 2.6329 (42)", "0.7896 / 2.6330 (0.675)"],
        ["Qwen3.5-0.8B", r"$\lambda = 0.25$", "0.7799 / 2.6312 (35)", "0.7841 / 2.6326 (0.641)"],
        ["Qwen3.5-0.8B", r"$\lambda = 0.5$", "0.7719 / 2.6308 (31)", "0.7732 / 2.6321 (0.615)"],
        ["Qwen3.5-0.8B", r"$\lambda = 1.0$", "0.7638 / 2.6303 (29)", "0.7737 / 2.6317 (0.578)"],
        ["Qwen3.5-0.8B", r"$\lambda = 2.0$", "0.7583 / 2.6302 (26)", "0.7513 / 2.6314 (0.539)"],
        ["Qwen3.5-2B", "Parent A / Parent B / Uniform", "0.3518 / 2.4145 (Pa)", "0.8406 / 2.4150 (Pb) | Uni: 0.8247 / 2.4145"],
        ["Qwen3.5-2B", r"$\lambda = 0.0$", "0.8346 / 2.4140 (41)", "0.8792 / 2.4141 (0.632)"],
        ["Qwen3.5-2B", r"$\lambda = 0.25$", "0.8594 / 2.4129 (38)", "0.8797 / 2.4138 (0.618)"],
        ["Qwen3.5-2B", r"$\lambda = 0.5$", "0.8594 / 2.4129 (38)", "0.8792 / 2.4135 (0.606)"],
        ["Qwen3.5-2B", r"$\lambda = 1.0$", "0.8367 / 2.4125 (37)", "0.8737 / 2.4132 (0.587)"],
        ["Qwen3.5-2B", r"$\lambda = 2.0$", "0.8393 / 2.4126 (36)", "0.8708 / 2.4132 (0.561)"],
        ["Gemma-4-E2B", "Parent A / Parent B / Uniform", "0.1979 / 4.4170 (Pa)", "0.3865 / 4.5560 (Pb) | Uni: 0.3206 / 4.4889"],
        ["Gemma-4-E2B", r"$\lambda = 0.0$", "0.3734 / 4.5070 (43)", "0.3370 / 4.4984 (0.524)"],
        ["Gemma-4-E2B", r"$\lambda = 0.25$", "0.3552 / 4.4607 (40)", "0.3365 / 4.4785 (0.507)"],
        ["Gemma-4-E2B", r"$\lambda = 0.5$", "0.3552 / 4.4586 (39)", "0.3232 / 4.4589 (0.491)"],
        ["Gemma-4-E2B", r"$\lambda = 1.0$", "0.3211 / 4.4224 (34)", "0.3258 / 4.4394 (0.468)"],
        ["Gemma-4-E2B", r"$\lambda = 2.0$", "0.3208 / 4.4123 (34)", "0.3255 / 4.4343 (0.450)"],
        ["Gemma-4-E4B", "Parent A / Parent B / Uniform", "0.2867 / 4.4666 (Pa)", "0.1000 / 4.8217 (Pb) | Uni: 0.1208 / 4.6080"],
        ["Gemma-4-E4B", r"$\lambda = 0.0$", "0.1521 / 4.5536 (41)", "0.1260 / 4.5684 (0.485)"],
        ["Gemma-4-E4B", r"$\lambda = 0.25$", "0.1755 / 4.5075 (40)", "0.1521 / 4.5451 (0.459)"],
        ["Gemma-4-E4B", r"$\lambda = 0.5$", "0.1807 / 4.5070 (42)", "0.1625 / 4.5194 (0.440)"],
        ["Gemma-4-E4B", r"$\lambda = 1.0$", "0.2740 / 4.4448 (32)", "0.2115 / 4.4948 (0.418)"],
        ["Gemma-4-E4B", r"$\lambda = 2.0$", "0.2859 / 4.4361 (28)", "0.2315 / 4.4755 (0.403)"],
    ]
    t_s2 = (
        math_reg.tokenize(r"Table S2. Full Smith-Hazel regularization sweep across $\lambda \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$ on held-out evaluation prompts ($n = 384$) for modern architectures (Qwen3.5 and Gemma 4)."),
        ["Model", "Condition", math_reg.tokenize(r"Discrete Acc / Loss ($n_{Pb}$)"), math_reg.tokenize(r"Continuous Acc / Loss ($\bar{\alpha}$)")],
        [[math_reg.tokenize(c) for c in row] for row in t_s2_rows_raw],
        [1200, 1650, 2100, 2907],
    )

    t_s3 = (
        math_reg.tokenize(r"Table S3. Top significant G-block QTL peaks (Freedman-Lane LOD and additive effect $\hat{\beta}$) in the four next-generation architectures."),
        ["Model", "Phenotype", "Peak Locus (Layer)", math_reg.tokenize(r"LOD ($\alpha=0.05$ Thresh)"), "Additive Effect"],
        [
            ["Qwen3.5-0.8B", "Reward", "Locus 14 (Layer 6 MLP)", "5.43 (2.36)", "+0.0744"],
            ["Qwen3.5-0.8B", "LM Loss", "Locus 47 (Layer 23 Attn)", "27.81 (2.40)", "+0.0014"],
            ["Qwen3.5-0.8B", "Policy KL", "Locus 10 (Layer 4 MLP)", "5.09 (2.41)", "+0.0321"],
            ["Qwen3.5-2B", "LM Loss", "Locus 48 (Layer 23 MLP)", "16.19 (2.32)", "+0.0009"],
            ["Qwen3.5-2B", "Policy KL", "Locus 18 (Layer 8 MLP)", "4.01 (2.40)", "+0.0173"],
            ["Gemma-4-E2B", "LM Loss", "Locus 28 (Layer 13 MLP)", "30.61 (2.66)", "+0.0377"],
            ["Gemma-4-E2B", "Policy KL", "Locus 28 (Layer 13 MLP)", "18.57 (2.44)", "+0.0336"],
            ["Gemma-4-E4B", "LM Loss", "Locus 22 (Layer 10 MLP)", "3.13 (2.53)", "+0.0199"],
            ["Gemma-4-E4B", "Policy KL", "Locus 46 (Layer 22 MLP)", "7.37 (2.67)", "+0.0331"],
        ],
        [1350, 1050, 2250, 1750, 1457],
    )

    supp_figs = [
        ("fig2_probes_transfer_capacity.png", math_reg.tokenize("Figure S1. Layer-wise linear probe frozen transfer accuracy versus retrained capacity accuracy across Qwen2.5-0.5B post-training arms.")),
        ("fig3_ld_decay_meff.png", math_reg.tokenize(r"Figure S2. Positional autocorrelation decay rate and effective dimensionality ($M_{\mathrm{eff}}$) across depth after Clean CKA masking.")),
        ("fig7_pretrain_ld.png", math_reg.tokenize("Figure S3. Pretraining linkage decay trajectory across Pythia-1B checkpoints showing emergence and stabilization of depthwise representation modularity.")),
        ("fig8_subnetwork_overlap.png", math_reg.tokenize("Figure S4. Pairwise cosine similarity and top-5% parameter-delta Jaccard overlap across Qwen2.5-0.5B seeds and arms, exceeding stratified permutation nulls by 10.1 to 23.1 fold.")),
        ("fig11_track2_shallow_values.png", math_reg.tokenize(r"Figure S5. Behavioral honesty track (`cd3_honesty`): value adherence collapse under conflicting GRPO ($63.5\% \to 0.0\%$), probe controls relative to raw arithmetic shortcuts, and QTL localization at Layer 13.")),
    ]

    math_reg.compile_all()

    doc = load_mdpi_template(template_path)
    p_type, p_title, p_auth, p_aff1, p_aff2, p_corres, p_abs_hdr, p_abs_txt, p_kw, p_line = doc.paragraphs[:10]
    p_notes = doc.paragraphs[-1]

    if doc.tables:
        t0 = doc.tables[0]._tbl
        t0.getparent().remove(t0)

    clear_paragraph_runs(p_type)
    p_type.add_run("Supplementary Materials")

    clear_paragraph_runs(p_title)
    p_title.add_run("Quantitative Language Loci for Causal Dissection of Reinforcement Learning Fine-Tuning and Selection-Theory Model Soups")

    clear_paragraph_runs(p_auth)
    r_name = p_auth.add_run("Vlatko Galic ")
    r_name.bold = True
    r_sup = p_auth.add_run("1,*")
    r_sup.bold = True
    r_sup.font.superscript = True

    clear_paragraph_runs(p_aff1)
    r_a1 = p_aff1.add_run("1")
    r_a1.font.superscript = True
    p_aff1.add_run("\tIndependent Researcher, Zagreb, Croatia; vlatkog387@gmail.com")

    clear_paragraph_runs(p_corres)
    r_cs = p_corres.add_run("*")
    r_cs.font.superscript = True
    p_corres.add_run("\tCorrespondence: vlatkog387@gmail.com")

    for el in (p_aff2._element, p_abs_hdr._element, p_abs_txt._element, p_kw._element):
        el.getparent().remove(el)

    strip_template_body_between(doc, p_line._element, p_notes._element)
    anchor = p_notes._element

    add_mdpi_para(doc, anchor, "MDPI_2.1_heading1", "Supplementary Verification and Extended Experimental Tables")
    add_mdpi_para(doc, anchor, "MDPI_3.1_text", intro_txt, math_reg=math_reg)

    add_mdpi_table(doc, anchor, t_s1[0], t_s1[1], t_s1[2], t_s1[3], math_reg=math_reg, font_size=7.5)
    add_mdpi_table(doc, anchor, t_s2[0], t_s2[1], t_s2[2], t_s2[3], math_reg=math_reg, font_size=7.5)
    add_mdpi_table(doc, anchor, t_s3[0], t_s3[1], t_s3[2], t_s3[3], math_reg=math_reg, font_size=8.0)

    for fn, cap in supp_figs:
        add_mdpi_figure(doc, anchor, FIGS / fn, cap, math_reg=math_reg, width_in=5.25)

    out_path = HERE / "supplementary.docx"
    doc.save(out_path)
    print(f"Wrote {out_path} (paragraphs={len(doc.paragraphs)}, tables={len(doc.tables)}, omath_formulas={len(math_reg._id_to_omath)})")


def build_cover_letter_docx() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)

    text = (HERE / "cover_letter.md").read_text(encoding="utf-8")
    for blk in re.split(r"\n\s*\n", text):
        blk = blk.strip()
        if not blk:
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if "\n" in blk else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.15
        for li, line in enumerate(blk.split("\n")):
            if li > 0:
                p.add_run().add_break()
            add_rich_runs(p, line.strip(), base_size=10.5)
    out_path = HERE / "cover_letter.docx"
    doc.save(out_path)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Path to MDPI ai-template.dot")
    args = parser.parse_args()
    build_main_docx(args.template)
    build_supplementary_docx(args.template)
    build_cover_letter_docx()


if __name__ == "__main__":
    main()
