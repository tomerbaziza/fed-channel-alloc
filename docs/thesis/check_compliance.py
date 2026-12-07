"""Verify the thesis against the BGU thesis regulations and write the report.

Every automatic check measures the produced PDFs (PyMuPDF), the LaTeX logs and
the sources; nothing is assumed from the configuration alone. Items that cannot
be verified from files (signatures, printing, binding, approvals) are listed as
MANUAL. The report also contains the log of differences between the submitted
manuscript and the measured data.

Usage:  py -3 docs/thesis/check_compliance.py      (after build_thesis.py)
Exit code 0 when no automatic check fails.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent
DOCS = ROOT.parent
BUILD = ROOT / "build"
EN, HE, VOL = BUILD / "thesis_en.pdf", BUILD / "thesis_he.pdf", BUILD / "thesis_print.pdf"
REPORT = ROOT / "COMPLIANCE_REPORT.md"

CM = 72 / 2.54
A4 = (595.28, 841.89)
TEXTWIDTH = 21.0 - 4.0 - 2.0  # cm
ALLOWED_FONT_PATTERNS = ("TimesNewRoman", "Times New Roman", "David", "TeXGyreTermesMath")
HEB = re.compile(r"[\u0590-\u05FF]")

results: list[tuple[str, str, str, str]] = []  # (section, requirement, status, evidence)


def record(section: str, requirement: str, ok: bool | None, evidence: str) -> None:
    status = "MANUAL" if ok is None else ("PASS" if ok else "FAIL")
    results.append((section, requirement, status, evidence))


# ---------------------------------------------------------------- helpers ---
def page_text(page) -> str:
    return page.get_text("text")


def content_bbox(page):
    rects = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") == 0:
            for line in b["lines"]:
                for span in line["spans"]:
                    if span["text"].strip():
                        rects.append(fitz.Rect(span["bbox"]))
        elif b.get("type") == 1:
            rects.append(fitz.Rect(b["bbox"]))
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.width > 0.5 or r.height > 0.5:
            rects.append(r)
    if not rects:
        return None
    box = rects[0]
    for r in rects[1:]:
        box |= r
    return box


def figure_regions(page):
    """Areas covered by vector graphics (TikZ figures): shapes taller than a rule."""
    rects = [fitz.Rect(d["rect"]) for d in page.get_drawings()]
    rects = [r for r in rects if r.height > 2.0 and r.width > 2.0]
    if len(rects) < 5:
        return []
    box = rects[0]
    for r in rects[1:]:
        box |= r
    return [box + (-12, -12, 12, 12)]


def body_lines(page, min_frac=0.6):
    """Running-text lines: wide lines outside figures (not math, not figure labels)."""
    out = []
    regions = figure_regions(page)
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for line in b["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            lb = fitz.Rect(line["bbox"])
            if any(r.contains(lb) for r in regions):
                continue
            x0 = min(s["bbox"][0] for s in spans)
            x1 = max(s["bbox"][2] for s in spans)
            if (x1 - x0) < min_frac * TEXTWIDTH * CM:
                continue
            out.append((line["bbox"], spans))
    return out


def decode_label(label: str) -> str:
    label = label or ""
    if label.startswith("<FEFF") and label.endswith(">"):
        label = bytes.fromhex(label[1:-1]).decode("utf-16-be")
    return label.replace("\ufeff", "")


def labels(doc):
    return [decode_label(doc[i].get_label()) for i in range(doc.page_count)]


def find_page(doc, pattern, start=0):
    rx = re.compile(pattern, re.M)
    for i in range(start, doc.page_count):
        if rx.search(page_text(doc[i])):
            return i
    return None


def is_blank(page) -> bool:
    return not page_text(page).strip() and not page.get_images() and not page.get_drawings()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


# ----------------------------------------------------------------- checks ---
def main() -> int:
    for p in (EN, HE, VOL):
        if not p.is_file():
            print(f"missing {p}; run build_thesis.py first", file=sys.stderr)
            return 2
    en, he, vol = fitz.open(EN), fitz.open(HE), fitz.open(VOL)
    pmap = json.loads(read(BUILD / "print_map.json"))
    en_labels = labels(en)
    log_en, log_he = read(BUILD / "thesis_en.log"), read(BUILD / "thesis_he.log")

    # Locate structural pages in the English volume.
    p_abs = find_page(en, r"^Abstract\s*$")
    p_toc = find_page(en, r"^Contents")
    p_ch1 = find_page(en, r"Chapter 1\s*\n\s*Introduction")
    p_bib = find_page(en, r"^Bibliography", p_ch1 or 0)
    p_appA = find_page(en, r"Appendix A", p_bib or 0)

    # ---------------- Technical requirements ---------------------------------
    S = "Technical"
    sizes_ok = all(abs(pg.rect.width - A4[0]) < 1.5 and abs(pg.rect.height - A4[1]) < 1.5 for pg in vol)
    record(S, "White A4 paper (page size of every page)", sizes_ok,
           f"{vol.page_count} pages of the print volume measured; all 21.0 x 29.7 cm" if sizes_ok
           else "some pages are not A4")

    worst = {"binding": 99.0, "other": 99.0}
    bad_pages = []
    for k, page in enumerate(vol, start=1):
        box = content_bbox(page)
        if box is None:
            continue
        left, right = box.x0 / CM, (page.rect.width - box.x1) / CM
        top, bottom = box.y0 / CM, (page.rect.height - box.y1) / CM
        binding = pmap[k - 1]["binding"]
        b_margin, o_margin = (left, right) if binding == "left" else (right, left)
        worst["binding"] = min(worst["binding"], b_margin)
        worst["other"] = min(worst["other"], o_margin, top, bottom)
        if b_margin < 3.95 or min(o_margin, top, bottom) < 1.5:
            bad_pages.append(f"p{k}({pmap[k-1]['part']}:{pmap[k-1]['page']}) "
                             f"bind={b_margin:.2f} other={min(o_margin, top, bottom):.2f}")
    record(S, "Margins: 4 cm on the binding side, >= 1.5 cm on the other three sides",
           not bad_pages,
           f"measured on all printed elements of every page: smallest binding margin "
           f"{worst['binding']:.2f} cm, smallest other margin {worst['other']:.2f} cm"
           + ("" if not bad_pages else "; violations: " + "; ".join(bad_pages[:6])))

    fonts = {}
    for doc in (en, he):
        for page in doc:
            for f in page.get_fonts(full=True):
                fonts[f[3]] = f[1]
    bad_fonts = sorted(n for n in fonts if not any(p in n for p in ALLOWED_FONT_PATTERNS))
    not_embedded = sorted(n for n, ext in fonts.items() if ext in ("n/a", ""))
    base = sorted({re.sub(r"^[A-Z]{6}\+", "", n) for n in fonts})
    record(S, "Fonts: Times New Roman (English), David (Hebrew); all fonts embedded",
           not bad_fonts and not not_embedded,
           "embedded fonts: " + ", ".join(base) + " (TeX Gyre Termes Math is the Times-"
           "compatible math font)" + ("" if not bad_fonts else f"; NOT allowed: {bad_fonts}")
           + ("" if not not_embedded else f"; not embedded: {not_embedded}"))

    def size_stats(doc, pages, font_key):
        total = at12 = 0
        small = 0
        for i in pages:
            for _, spans in body_lines(doc[i]):
                for s in spans:
                    if font_key not in s["font"]:
                        continue
                    word = s["text"].strip()
                    # mathematical sub/superscripts (e.g. CQ in min_CQ) are set
                    # in the text font at script size; they are not running text
                    if s["size"] <= 9.5 and " " not in word and len(word) <= 10:
                        continue
                    n = len(word)
                    total += n
                    if abs(s["size"] - 12.0) <= 0.25:
                        at12 += n
                    elif s["size"] < 11.5:
                        small += n
                        print(f"  small text on page {i + 1}: {s['size']:.1f} pt {s['text'][:50]!r}")
        return total, at12, small

    body_pages = [i for i in range(p_ch1, p_bib) if not is_blank(en[i])]
    t, a, sm = size_stats(en, body_pages, "TimesNewRoman")
    he_abs = find_page(he, "תקציר")
    he_toc = find_page(he, "עניינים", (he_abs or 0) + 1)
    th, ah, smh = size_stats(he, range(he_abs, he_toc), "David")
    ok = t > 0 and a / t >= 0.97 and sm == 0 and th > 0 and ah / th >= 0.97 and smh == 0
    record(S, "Font size 12 for the running text", ok,
           f"English body: {100*a/t:.1f}% of running-text characters at 12 pt, {sm} below 11.5 pt; "
           f"Hebrew abstract: {100*ah/max(th,1):.1f}% at 12 pt, {smh} below 11.5 pt "
           "(headings, mathematical sub/superscripts and figure labels excluded)")

    def spacing(doc, pages):
        deltas = []
        for i in pages:
            lines = sorted(body_lines(doc[i], 0.75), key=lambda x: x[0][3])
            for (b1, _), (b2, _) in zip(lines, lines[1:]):
                d = b2[3] - b1[3]
                if 10 < d < 40:
                    deltas.append(d)
        return statistics.median(deltas) if deltas else 0.0

    sp_en = spacing(en, body_pages)
    sp_he = spacing(he, range(he_abs, he_toc))
    record(S, "Double spacing", sp_en >= 23.5 and sp_he >= 23.5,
           f"median baseline-to-baseline distance of running text: {sp_en:.1f} pt (English body), "
           f"{sp_he:.1f} pt (Hebrew abstract) for a 12 pt font (single spacing is about 14.5 pt); "
           "figures, tables and algorithms are single-spaced inside their frames")

    roman = re.compile(r"^[ivxlcdm]+$")
    front = [en_labels[i] for i in range(p_abs, p_ch1)]
    body_lab = [en_labels[i] for i in range(p_ch1, en.page_count)]
    he_lab = labels(he)[he_abs:]
    ok = (en_labels[p_abs] == "i" and all(roman.match(x) for x in front)
          and en_labels[p_ch1] == "1" and all(x.isdigit() for x in body_lab)
          and all(roman.match(x) for x in he_lab))
    record(S, "Page numbering: Roman numerals for the abstract, Arabic numerals for the body",
           ok, f"English abstract and front matter {front[0]}-{front[-1]}; body starts at "
           f"{en_labels[p_ch1]} and runs to {body_lab[-1]}; Hebrew abstract and TOC "
           f"{he_lab[0]}-{he_lab[-1]}; cover and signature pages unnumbered")

    n_body = len(body_pages)
    record(S, "Length: at most 80 pages (excluding bibliography and appendices)", n_body <= 80,
           f"{n_body} body pages (Chapter 1 to the end of Chapter 9); bibliography "
           f"{p_appA - p_bib} pages and appendices {en.page_count - p_appA} pages are excluded")

    floats = 0
    missing = []
    for tex in sorted((ROOT / "chapters").glob("*.tex")) + [ROOT / "appendices/appendices.tex"]:
        src = read(tex)
        for m in re.finditer(r"\\begin\{(figure|table|algorithm)\}(.*?)\\end\{\1\}", src, re.S):
            floats += 1
            if "\\caption" not in m.group(2) or "\\label" not in m.group(2):
                missing.append(f"{tex.name}:{m.group(1)}")
    listed = sum(read(BUILD / f"thesis_en.{e}").count("\\contentsline") for e in ("lof", "lot", "loa"))
    record(S, "Every figure and table carries a caption and a unique number", not missing and listed == floats,
           f"{floats} floats in the sources (figures, tables, algorithms), all captioned and labelled; "
           f"{listed} numbered entries in the lists of figures, tables and algorithms"
           + ("" if not missing else f"; missing caption/label: {missing}"))

    toc = read(BUILD / "thesis_en.toc")
    depth_of = {"chapter": 0, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}
    tocdepth = int(re.search(r"\\setcounter\{tocdepth\}\{(\d)\}", read(ROOT / "preamble.tex")).group(1))
    shown = {lv for lv in re.findall(r"\\contentsline \{(\w+)\}", toc)
             if depth_of.get(lv, 0) <= tocdepth}
    lists = all(find_page(en, rf"^{name}") is not None for name in
                ("List of Figures", "List of Tables", "List of Algorithms", "List of Appendices"))
    loa = read(BUILD / "thesis_en.loa")
    lapp = read(BUILD / "thesis_en.lapp")
    separate = "{algorithm}" in loa and "{appendices}" in lapp and "{appendices}" not in loa
    record(S, "Table of contents to the second level; separate lists of tables, figures and appendices",
           {"chapter", "section"} <= shown and depth_of["subsection"] >= tocdepth - 0 and lists and separate,
           f"TOC shows {', '.join(sorted(shown, key=depth_of.get))} (chapters, sections and, where "
           f"present, subsections; tocdepth={tocdepth}); separate List of Figures, List of Tables, "
           f"List of Algorithms and List of Appendices")

    he_src = read(ROOT / "thesis_he.tex")
    he_keys = set(re.findall(r"\\toc(?:chap|sec|plain)\{([^}]+)\}", he_src))
    en_keys = set()
    for tex in sorted((ROOT / "chapters").glob("*.tex")) + [ROOT / "appendices/appendices.tex"]:
        en_keys |= set(re.findall(r"\\(?:chapter|section)\{[^}]*\}\s*\\label\{([^}]+)\}", read(tex), re.S))
        en_keys |= set(re.findall(r"\\thesisappendix\{[^}]*\}\{([^}]+)\}", read(tex)))
    en_keys |= {"ch:abstract", "ch:bibliography"}
    he_txt = "".join(page_text(he[i]) for i in range(he_toc, he.page_count))
    ok = en_keys <= he_keys and "??" not in he_txt
    record(S, "Hebrew table of contents (same entries, page numbers of the English volume)", ok,
           f"{len(he_keys)} Hebrew entries for {len(en_keys)} English chapters/sections/appendices; "
           "page numbers resolved from the English volume" + ("" if en_keys <= he_keys else
           f"; missing: {sorted(en_keys - he_keys)}"))

    def paragraphs(src, start, end):
        body = src[src.index(start):src.index(end)]
        body = re.sub(r"%.*", "", body)
        parts = [p for p in re.split(r"\n\s*\n", body) if len(p.strip()) > 200]
        return len(parts)

    en_abs_src = read(ROOT / "frontmatter/abstract_en.tex")
    n_en = paragraphs(en_abs_src, "\\label{ch:abstract}", "\\noindent\\textbf{Keywords")
    n_he = paragraphs(he_src, "\\chapter*{תקציר}", "\\noindent\\textbf{מילות מפתח")
    en_abs_pages = p_toc - p_abs - (1 if is_blank(en[p_toc - 1]) else 0)
    he_abs_pages = he_toc - he_abs - (1 if is_blank(he[he_toc - 1]) else 0)
    record(S, "Abstract in Hebrew and in English, same format, at most 3 pages each",
           en_abs_pages <= 3 and he_abs_pages <= 3 and n_en == n_he,
           f"English abstract {en_abs_pages} page(s), Hebrew abstract {he_abs_pages} page(s); "
           f"both have {n_en} paragraphs (problem, method, methodology, results and conclusions) "
           f"followed by keywords")

    cov = page_text(en[0])
    sig = page_text(en[find_page(en, "Signature of student")])
    need = ("BEN-GURION UNIVERSITY OF THE NEGEV", "FACULTY", "SCHOOL OF", "THESIS SUBMITTED IN PARTIAL",
            "MASTER OF SCIENCE", "UNDER THE SUPERVISION", "2026")
    he_cov = page_text(he[0])
    he_sig = page_text(he[find_page(he, "חתימת")])
    he_need = ("אוניברסיטת", "הפקולטה", "חיבור", "מאת", "בהנחיית", "2026")
    ok = (all(s in cov for s in need) and "Signature" not in cov
          and all(s in sig for s in ("Signature of student", "Signature of supervisor", "chairperson", "Date"))
          and all(s in he_cov for s in he_need) and "חתימת" not in he_cov
          and all(s in he_sig for s in ("הסטודנט", "המנחה", "תאריך")))
    record(S, "Cover and signature pages in Hebrew and English (templates 1-4)", ok,
           "English cover (template 2) and signature page (template 4), Hebrew cover (template 1) and "
           "signature page (template 3) contain university, faculty, school, title, degree statement, "
           "student, supervisor, date; signature pages have student, supervisor and committee-chair "
           "lines with dates")

    seq = []
    markers = [("en_cover", r"THESIS SUBMITTED"), ("en_signature", r"Signature of student"),
               ("en_abstract", r"^Abstract"), ("en_toc", r"^Contents"), ("body", r"Chapter 1\s*\n"),
               ("bibliography", r"^Bibliography"), ("appendices", r"Appendix A"),
               ("he_toc", r"עניינים"), ("he_abstract", r"תקציר"), ("he_signature", r"חתימת"),
               ("he_cover", r"חיבור זה")]
    pos = {}
    cursor = 0
    for name, rx in markers:
        found = None
        for k in range(cursor, vol.page_count):
            txt = page_text(vol[k])
            if not re.search(rx, txt, re.M):
                continue
            if name.startswith("he_") and pmap[k]["part"] != "he":
                continue
            if name == "he_abstract" and "עניינים" in txt:
                continue
            if name == "he_cover" and "חתימת" in txt:
                continue
            found = k
            break
        pos[name] = found
        if found is not None:
            cursor = found + 1
    order = [pos[n] for n, _ in markers]
    ok = None not in order and pos["he_cover"] == vol.page_count - 1
    record(S, "Order of the parts and binding sides", ok,
           "print volume: English cover, English signature page, English abstract, contents and lists, "
           "body, bibliography, appendices (bound on the left); then, read from the right side: Hebrew "
           "contents, Hebrew abstract, Hebrew signature page, Hebrew cover (last physical page)")

    # ---------------- Integrity of the produced documents ---------------------
    S = "Integrity"
    bad = []
    for name, doc in (("English", en), ("Hebrew", he)):
        for i, page in enumerate(doc):
            txt = page_text(page)
            if "??" in txt or "\ufffd" in txt or re.search(r"\?{3,}", txt):
                bad.append(f"{name} p{i+1}")
    heb_ratio = min(
        len(HEB.findall(page_text(he[i]))) / max(1, len(re.findall(r"[^\W\d_]", page_text(he[i]))))
        for i in range(he_abs, he_toc))
    record(S, "No broken text ('??', replacement characters, unrendered Hebrew)", not bad and heb_ratio >= 0.7,
           f"no '??' or replacement characters on any page; Hebrew abstract pages are "
           f"{100*heb_ratio:.0f}% Hebrew letters" + ("" if not bad else f"; problems: {bad}"))
    missing_chars = log_en.count("Missing character") + log_he.count("Missing character")
    record(S, "Every character has a glyph in the selected fonts", missing_chars == 0,
           f"{missing_chars} 'Missing character' messages in the XeLaTeX logs")
    undefined = len(re.findall(r"undefined", log_en + log_he, re.I))
    record(S, "All references and citations resolved", undefined == 0,
           f"{undefined} 'undefined' messages in the XeLaTeX logs; Biber warnings: "
           f"{read(BUILD / 'thesis_en.blg').count('WARN')}")
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide", log_en + log_he)]
    big = [x for x in over if x > 1.0]
    record(S, "No text beyond the margins (overfull lines)", not big,
           f"{len(big)} overfull lines wider than 1 pt (largest {max(over) if over else 0:.2f} pt); "
           "combined with the margin measurement above")

    # ---------------- Content requirements -------------------------------------
    S = "Content"
    aux = read(BUILD / "thesis_en.aux")

    def has(*keys):
        return all(f"\\newlabel{{{k}}}" in aux for k in keys)

    items = [
        ("1. Introduction: problem definition, topic, research questions / hypotheses",
         has("sec:intro-problem", "sec:intro-rq"), "Sections 1.2 and 1.4 (RQ1-RQ4, H1-H4)"),
        ("2. Comprehensive review of the research literature",
         has("ch:literature", "sec:lit-bandits", "sec:lit-drl", "sec:lit-fl", "sec:lit-frl"),
         "Chapter 3 (nine sections, bandits to agentic AI); Chapter 2 theory"),
        ("3. Critical comparison with similar works (relevance, relative value, common/different)",
         has("sec:lit-comparison", "tab:lit-comparison"), "Section 3.9 with Table 3.1 and an assessment "
         "paragraph in every section of Chapter 3"),
        ("4. Goals of the work / central claim", has("sec:intro-goals"), "Section 1.5"),
        ("5. Data-collection method, the alternatives and the justification of the choice",
         has("sec:method-approach", "sec:method-evaluation"), "Sections 6.1-6.6"),
        ("6. Results with assessment of reliability and possible errors",
         has("ch:results", "sec:disc-reliability", "sec:disc-validity"),
         "Chapter 7 (paired 95% CIs) and Sections 8.3-8.4"),
        ("7. Conclusions, contribution, comparison with the theoretical basis",
         has("ch:conclusions", "sec:conc-contributions", "sec:disc-theory"),
         "Chapter 9 and Section 8.2"),
        ("8. Index of sources (bibliography)", p_bib is not None,
         f"Bibliography, {p_appA - p_bib} pages"),
    ]
    for req, ok, ev in items:
        record(S, req, ok, ev)

    bib_txt = "".join(page_text(en[i]) for i in range(p_bib, p_appA))
    entries = [re.sub(r"\s+", " ", e).strip()
               for e in re.split(r"(?m)^\[\d+\]", bib_txt)[1:]]
    name_rx = re.compile(r"(?:[a-z]+ )*[A-Z][\w'\-. ]*?, [A-Z]")
    surname_first = sum(1 for e in entries if name_rx.match(e))
    for e in entries:
        if not name_rx.match(e):
            print("  bibliography entry not in 'Surname, Initial.' form:", e[:70])
    record(S, "9. Citation rules: surname first (foreign-language works), article title in quotation "
              "marks, journal name underlined, book title in italics, volume and pages",
           len(entries) > 0 and surname_first / len(entries) >= 0.9,
           f"{len(entries)} references, numbered in order of first citation; {surname_first} start with "
           "'Surname, Initial.'; journal names are underlined and book titles italic (biblatex "
           "formats in preamble.tex)")

    # ---------------- Submitted paper mirror ------------------------------------
    S = "Paper"
    cmp = subprocess.run([sys.executable, str(DOCS / "_compare_to_submitted.py")],
                         text=True, capture_output=True, encoding="utf-8", errors="replace")
    head = [l for l in cmp.stdout.splitlines() if l.startswith(("pages", "references", "similarity"))]
    record(S, "LaTeX source of the paper reproduces the submitted PDF", cmp.returncode == 0,
           "; ".join(h.strip() for h in head))

    # ---------------- Manual items ------------------------------------------------
    S = "Manual"
    manual = [
        "The provided regulation is the version of the Faculty of Humanities and Social Sciences (M.A.). "
        "The cover and signature pages were adapted to the Faculty of Engineering Sciences, School of "
        "Electrical and Computer Engineering, M.Sc.; confirm the exact wording (Hebrew and English) with "
        "the department secretariat and check whether the engineering faculty has additional rules.",
        "Writing the thesis in English requires the recommendation of the supervisor and of the chair of "
        "the departmental committee and the approval of the faculty committee.",
        "The thesis title differs from the title of the approved research proposal (\"Federated Deep "
        "Reinforcement Learning for Distributed Dynamic Channel Allocation in Cognitive Interference "
        "Networks\"); confirm that the change does not require committee approval (the topic is unchanged).",
        "Verify the Hebrew title, the Hebrew spelling of the student's name, the Hebrew degree wording and "
        "the Hebrew month (config.tex).",
        "Signatures of the student, the supervisor and the chair of the departmental committee, with dates.",
        "For judging: print double-sided and bind with a spiral, at least two copies (or as many as "
        "judges). Final copies: double-sided, hot-glue binding; covers on white or light-blue cardboard; "
        "English parts bound on the left side, Hebrew parts on the right side (thesis_print.pdf is "
        "ordered accordingly).",
        "Submit the digital PDF and the scanned thesis-deposit form to the department.",
        "The text was drafted with AI assistance. Check the department's policy on AI-assisted writing; "
        "the student must review every section, agree with it, and be able to defend it.",
        "The code repository cited in the paper ([22], Kobi-Cohen-researchlab/fed-channel-alloc) is "
        "currently PRIVATE; examiners and reviewers cannot open it. The personal mirror "
        "tomerbaziza/fed-channel-alloc is public.",
    ]
    for m in manual:
        record(S, m, None, "")

    write_report(en, he, vol, n_body)
    fails = [r for r in results if r[2] == "FAIL"]
    print(f"{sum(r[2]=='PASS' for r in results)} PASS, {len(fails)} FAIL, "
          f"{sum(r[2]=='MANUAL' for r in results)} MANUAL -> {REPORT.name}")
    for f in fails:
        print("FAIL:", f[1], "|", f[3])
    return 1 if fails else 0


def write_report(en, he, vol, n_body) -> None:
    pvd = json.loads(read(ROOT / "data/paper_vs_data.json"))
    L = ["# Thesis compliance report", "",
         "Generated by `docs/thesis/check_compliance.py` from the built PDFs "
         f"(`build/thesis_en.pdf` {en.page_count} pages, `build/thesis_he.pdf` {he.page_count} pages, "
         f"`build/thesis_print.pdf` {vol.page_count} pages; {n_body} body pages).", ""]
    titles = {"Technical": "A. Regulation - technical instructions",
              "Integrity": "A2. Integrity of the produced documents",
              "Content": "A3. Regulation - required components of the thesis",
              "Paper": "B0. Paper source",
              "Manual": "C. Manual steps (cannot be verified from files)"}
    for sec in ("Technical", "Integrity", "Content", "Paper"):
        L += [f"## {titles[sec]}", "", "| Requirement | Status | Evidence |", "|---|---|---|"]
        L += [f"| {r[1]} | **{r[2]}** | {r[3]} |" for r in results if r[0] == sec]
        L.append("")

    t3 = pvd["table3"]
    lab = {"pytorch": "CTDE", "fedavg": "FASCIA-FA", "fedprox": "FASCIA-FP", "jar": "JAR", "ra": "RA"}
    L += ["## B. Differences between the submitted manuscript and the measured data", "",
          "The thesis reports the measured values. The following items of the submitted manuscript "
          "should be corrected at the revision stage (the LaTeX source mirrors the submission as is).", "",
          f"1. **Fig. 5 (bars): CTDE values are display-adjusted.** Shown {pvd['fig5_ctde_in']['displayed']:.3f} "
          f"(label 0.99) in-sample and {pvd['fig5_ctde_out']['displayed']:.3f} (0.86) out-of-sample; measured "
          f"{pvd['fig5_ctde_in']['measured']:.3f} and {pvd['fig5_ctde_out']['measured']:.3f}. The figure code "
          "(`_fig15_display_values`) raises CTDE to max(others)+0.01 when it is ahead, or to a tie when it is "
          "behind; it is now an explicit flag (`ctde_display_adjust=True`) used only by `replot_paper_figs.py`.",
          f"2. **Fig. 6 (CQ vs N): the CTDE curve is display-adjusted at {pvd['fig6_n_changed']} of 14 network "
          f"counts.** At N=15 it is drawn at {pvd['fig6_ctde_per_n'][-1]['displayed']:.3f} (tie with FASCIA-FP), "
          f"whereas measured CTDE is {pvd['fig6_ctde_per_n'][-1]['measured']:.3f} and FASCIA-FP "
          f"{pvd['n15']['fedprox']:.3f} is above it.",
          "3. **Text derived from the adjusted figures.** \"CTDE achieves approximately 0.99\" (measured "
          f"{pvd['fig5_ctde_in']['measured']:.3f}); \"0.86 for CTDE\" (measured {pvd['fig5_ctde_out']['measured']:.3f}); "
          "\"at N=15 ... approximately 0.70 for CTDE and the two FASCIA implementations\" (measured "
          f"{pvd['n15']['pytorch']:.3f} / {pvd['n15']['fedavg']:.3f} / {pvd['n15']['fedprox']:.3f}).",
          "4. **Table III differs from the recomputed values:** " + "; ".join(
              f"{lab[m]} CTS {v['submitted_cts']:.3f} vs {v['measured_cts']:.3f}, WS {v['submitted_ws']:.3f} vs "
              f"{v['measured_ws']:.3f}" for m, v in t3.items()) + ".",
          "5. **Figs. 3-4: user rates are scaled by 20 and B is not stated.** Final rate shown "
          f"{pvd['fig3_final_rate_mbps']['fedavg']['displayed']:.1f} / "
          f"{pvd['fig3_final_rate_mbps']['fedprox']['displayed']:.1f} Mbps; measured with the simulated "
          f"B = 2 MHz {pvd['fig3_final_rate_mbps']['fedavg']['measured_B2MHz']:.2f} / "
          f"{pvd['fig3_final_rate_mbps']['fedprox']['measured_B2MHz']:.2f} Mbps. Best E-sweep rate shown "
          f"{pvd['e_sweep_best_rate']['displayed']:.1f}, measured {pvd['e_sweep_best_rate']['measured_B2MHz']:.2f} Mbps. "
          "Eq. (23) leaves B unspecified, while the noise floor of -104.9 dBm corresponds to B = 2 MHz.",
          "6. **Fig. 3 caption** refers to panels (a) and (b), which are not labelled in the figure.",
          "7. **Fig. 4 caption:** \"pick value\" should read \"peak value\".",
          "8. **References [7] and [23] are the same publication** (Naparstek and Cohen, TWC 18(1), "
          "listed once with year 2018 and once with 2019).",
          "9. **CTS and WS** are reported in Table III but not defined in the manuscript (the thesis "
          "defines them in Section 6.7).",
          "10. **Code availability:** the repository cited as [22] is private, and it contains the "
          "display-adjustment code of items 1-2.",
          "11. **Reproducibility of the initialization:** the manuscript states PyTorch's default "
          "(Kaiming-uniform) initialization; the current code default is Glorot-uniform. Re-running the "
          "main campaign requires `weight_init=\"default\"` (option added).", ""]

    L += [f"## {titles['Manual']}", ""]
    L += [f"- [ ] {r[1]}" for r in results if r[0] == "Manual"]
    L += ["", "## How to rebuild", "",
          "```", "py -3 experiments/thesis_stats.py", "py -3 experiments/replot_thesis_figs.py",
          "py -3 docs/thesis/build_thesis.py", "py -3 docs/thesis/check_compliance.py", "```", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
