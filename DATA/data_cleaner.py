#!/usr/bin/env python3
"""
data_cleaner.py

Stream-extracts plain-ish text from a MediaWiki XML dump.

Goal: produce a reasonably clean data.txt for training tiny LMs.
Not a perfect wiki parser—intentionally minimal and robust.

Usage examples:
  python data_cleaner.py --in partial.xml --out data.txt --max_mb 500 --keep_headings
  python data_cleaner.py --in partial.xml --out data.txt --max_mb 200 --keep_headings --min_line_len 30
  python data_cleaner.py --in enwiki-part.xml.bz2 --out data.txt --max_mb 300 --keep_headings
"""

import argparse
import bz2
import html
import io
import re
from typing import Iterable, TextIO


# ----------------------------
# Minimal "good enough" cleanup
# ----------------------------

RE_XML_TAG = re.compile(r"<[^>]+>")  # safety net
RE_WIKI_LINK = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]")      # [[target|text]] -> text
RE_WIKI_LINK_SIMPLE = re.compile(r"\[\[([^\]]+)\]\]")          # [[text]] -> text
RE_TEMPLATE_SHALLOW = re.compile(r"\{\{[^{}]*\}\}")            # shallow {{...}} templates (single-line-ish)

RE_TABLE_LINE = re.compile(r"^\{\||^\|\}|^\|-|^\|")            # basic table markers
RE_FILE_WRAPPED = re.compile(r"^\[\[(File|Image):", re.IGNORECASE)
RE_CATEGORY_LINE = re.compile(r"^\[\[Category:", re.IGNORECASE)

RE_REF_INLINE_ESC = re.compile(r"&lt;ref[^&]*&gt;.*?&lt;/ref&gt;")  # escaped refs on one line
RE_REF_SELF_CLOSING_ESC = re.compile(r"&lt;ref[^&]*/&gt;")          # escaped <ref .../>
RE_REF_TAGS_ESC = re.compile(r"&lt;/?ref[^&]*?&gt;")               # leftover escaped ref tags


def clean_wikitext_line(line: str, keep_headings: bool) -> str:
    """
    Apply light cleanup to a single line of wikitext.
    We do NOT aim for perfect fidelity—just remove the worst noise.
    """
    line = line.strip()
    if not line:
        return ""

    # Drop obvious non-prose lines
    if RE_FILE_WRAPPED.match(line):
        return ""
    if line.lower().startswith("file:") or line.lower().startswith("image:"):
        return ""
    if RE_CATEGORY_LINE.match(line):
        return ""
    if RE_TABLE_LINE.match(line):
        return ""

    # Headings: keep or drop
    # Wiki headings look like "== Heading ==" (various levels)
    if line.startswith("=") and line.endswith("="):
        if keep_headings:
            # normalize headings: "==History==" -> "History"
            line = line.strip("=").strip()
            return line if line else ""
        return ""

    # Normalize some common HTML entities
    # (html.unescape handles &nbsp; -> \xa0)
    line = html.unescape(line)
    line = line.replace("\xa0", " ")

    # Remove <ref>...</ref> if present after unescape (single-line)
    line = re.sub(r"<ref[^>]*>.*?</ref>", "", line)
    line = re.sub(r"<ref[^>]*/\s*>", "", line)

    # Remove escaped refs that might remain (from partially-escaped content)
    line = RE_REF_INLINE_ESC.sub("", line)
    line = RE_REF_SELF_CLOSING_ESC.sub("", line)
    line = RE_REF_TAGS_ESC.sub("", line)

    # Remove external link markup: [http://... label] -> label
    line = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", line)
    line = re.sub(r"\[https?://[^\]]+\]", "", line)

    # Simplify wiki links
    line = RE_WIKI_LINK.sub(r"\2", line)
    line = RE_WIKI_LINK_SIMPLE.sub(r"\1", line)

    # Remove shallow templates {{...}} repeatedly
    for _ in range(3):
        new_line = RE_TEMPLATE_SHALLOW.sub("", line)
        if new_line == line:
            break
        line = new_line

    # Remove leftover HTML tags if any slipped in
    line = RE_XML_TAG.sub("", line)

    # Remove bold/italic markup: ''text'' or '''text'''
    line = line.replace("'''", "").replace("''", "")

    # Collapse whitespace
    line = re.sub(r"\s+", " ", line).strip()
    return line


# ----------------------------
# Stateful skipping (multi-line junk blocks)
# ----------------------------

RE_TABLE_START = re.compile(r"^\{\|")
RE_TABLE_END = re.compile(r"^\|\}")
RE_TABLE_ROW = re.compile(r"^\|-")
RE_TABLE_CELL = re.compile(r"^[!|]")  # wiki table header/cell lines like "! Element" or "| data"

RE_FILE_BARE = re.compile(r"^File:", re.IGNORECASE)
RE_IMAGE_BARE = re.compile(r"^Image:", re.IGNORECASE)


def should_skip_line_stateful(line: str, state: dict) -> bool:
    """
    Return True if the line should be skipped entirely.
    Updates `state` to handle multi-line comment/table/template blocks.
    """
    s = line.strip()
    if not s:
        return True

    # --- HTML comments <!-- ... -->
    if state["in_comment"]:
        if "-->" in s:
            state["in_comment"] = False
        return True
    if "<!--" in s:
        if "-->" not in s:
            state["in_comment"] = True
        return True

    # --- Wiki tables {| ... |}
    if state["in_table"]:
        if RE_TABLE_END.match(s):
            state["in_table"] = False
        return True
    if RE_TABLE_START.match(s):
        state["in_table"] = True
        return True
    if RE_TABLE_ROW.match(s) or RE_TABLE_CELL.match(s):
        # Sometimes tables leak even without proper start/end in partial dumps
        return True

    # --- Drop file/image lines (both wrapped and bare)
    if RE_FILE_BARE.match(s) or RE_IMAGE_BARE.match(s):
        return True
    if s.startswith("[[File:") or s.startswith("[[Image:"):
        return True

    # --- Multi-line templates: track {{ ... }} depth across lines
    # If we are currently inside a template block, skip until depth returns to 0.
    opens = s.count("{{")
    closes = s.count("}}")

    if state["template_depth"] > 0:
        state["template_depth"] += opens - closes
        if state["template_depth"] <= 0:
            state["template_depth"] = 0
        return True

    # If this line starts a template block (common for Infobox/Image frame/Cite/etc.)
    # We only enter "template skipping" when the line begins with "{{" to avoid
    # nuking normal prose that incidentally contains templates mid-line.
    if s.startswith("{{"):
        depth = opens - closes
        if depth > 0:
            state["template_depth"] = depth
            return True
        # If it opens & closes on same line, let the normal cleaner handle it.
        # (e.g., {{convert|...}})

    return False


# ----------------------------
# Streaming XML extraction
# ----------------------------

def open_maybe_bz2(path: str) -> TextIO:
    """
    Open .xml or .bz2 as a text stream (UTF-8) without loading into memory.
    """
    if path.endswith(".bz2"):
        return io.TextIOWrapper(bz2.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def extract_text_blocks(lines: Iterable[str]) -> Iterable[str]:
    """
    Yield raw wikitext found inside <text ...> ... </text> blocks.
    This is a simple state machine that streams line-by-line.
    """
    in_text = False

    for line in lines:
        if not in_text:
            start_idx = line.find("<text")
            if start_idx == -1:
                continue
            gt = line.find(">", start_idx)
            if gt == -1:
                continue
            in_text = True
            after = line[gt + 1 :]

            end_idx = after.find("</text>")
            if end_idx != -1:
                yield after[:end_idx]
                in_text = False
            else:
                yield after
        else:
            end_idx = line.find("</text>")
            if end_idx != -1:
                yield line[:end_idx]
                in_text = False
            else:
                yield line


def write_clean_corpus(
    in_path: str,
    out_path: str,
    max_bytes: int,
    keep_headings: bool,
    min_line_len: int,
    progress_every_mb: int = 50,
) -> None:
    """
    Stream input, clean lines, write to out_path until max_bytes is reached.
    """
    written = 0
    next_progress = progress_every_mb * 1024 * 1024

    # Stateful skipping flags
    state = {"in_comment": False, "in_table": False, "template_depth": 0}

    with open_maybe_bz2(in_path) as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for raw in extract_text_blocks(f_in):
            for line in raw.splitlines():
                if should_skip_line_stateful(line, state):
                    continue

                cleaned = clean_wikitext_line(line, keep_headings=keep_headings)
                if not cleaned:
                    continue
                if len(cleaned) < min_line_len:
                    continue

                to_write = cleaned + "\n"
                b = to_write.encode("utf-8")

                if written + len(b) > max_bytes:
                    print(f"Reached max size limit: {written / 1024 / 1024:.2f} MB")
                    return

                f_out.write(to_write)
                written += len(b)

                if written >= next_progress:
                    print(f"Wrote {written / 1024 / 1024:.1f} MB so far...")
                    next_progress += progress_every_mb * 1024 * 1024

    print(f"Done. Wrote {written / 1024 / 1024:.2f} MB to {out_path}")


# ----------------------------
# CLI
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True,
                    help="Input .xml or .bz2 MediaWiki dump (can be partial)")
    ap.add_argument("--out", dest="out_path", default="data.txt",
                    help="Output plain-ish text file")
    ap.add_argument("--max_mb", type=int, default=500,
                    help="Stop after writing this many MB of output text")
    ap.add_argument("--keep_headings", action="store_true",
                    help="Keep section headings (recommended for structure)")
    ap.add_argument("--min_line_len", type=int, default=20,
                    help="Drop very short lines (reduces junk)")
    args = ap.parse_args()

    max_bytes = args.max_mb * 1024 * 1024
    write_clean_corpus(
        in_path=args.in_path,
        out_path=args.out_path,
        max_bytes=max_bytes,
        keep_headings=args.keep_headings,
        min_line_len=args.min_line_len,
    )


if __name__ == "__main__":
    main()
