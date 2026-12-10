"""EDGAR full-submission .txt envelope parser.

EDGAR full-submission files are SGML-wrapped multi-document containers.
Structure:
    <SEC-DOCUMENT>
    <SEC-HEADER>...</SEC-HEADER>
    <DOCUMENT>
      <TYPE>10-K
      <SEQUENCE>1
      <FILENAME>report.htm
      <DESCRIPTION>Annual Report
      <TEXT>
        [<XBRL>]
        ...HTML content...
        [</XBRL>]
      </TEXT>
    </DOCUMENT>
    ... additional exhibits ...
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


_DOC_OPEN = re.compile(r'<DOCUMENT>', re.IGNORECASE)
_DOC_CLOSE = re.compile(r'</DOCUMENT>', re.IGNORECASE)
_TYPE_LINE = re.compile(r'<TYPE>([^\n\r]+)', re.IGNORECASE)
_SEQ_LINE = re.compile(r'<SEQUENCE>(\d+)', re.IGNORECASE)
_FILE_LINE = re.compile(r'<FILENAME>([^\n\r]+)', re.IGNORECASE)
_DESC_LINE = re.compile(r'<DESCRIPTION>([^\n\r]+)', re.IGNORECASE)
_TEXT_BLOCK = re.compile(r'<TEXT>(.*?)</TEXT>', re.DOTALL | re.IGNORECASE)
_XBRL_WRAP = re.compile(r'^\s*<XBRL>\s*(.*?)\s*</XBRL>\s*$', re.DOTALL | re.IGNORECASE)

TARGET_TYPES = frozenset({"10-K", "10-K/A"})


@dataclass
class EdgarDocument:
    doc_type: str
    sequence: int
    filename: str
    description: str
    text: str           # HTML/text content (XBRL wrapper stripped)


def parse_submission(path: Path) -> list[EdgarDocument]:
    """Parse all embedded documents from an EDGAR full-submission file."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    documents: list[EdgarDocument] = []

    pos = 0
    for open_m in _DOC_OPEN.finditer(raw):
        start = open_m.start()
        close_m = _DOC_CLOSE.search(raw, start)
        if not close_m:
            continue
        chunk = raw[start : close_m.end()]

        type_m = _TYPE_LINE.search(chunk)
        seq_m = _SEQ_LINE.search(chunk)
        file_m = _FILE_LINE.search(chunk)
        desc_m = _DESC_LINE.search(chunk)
        text_m = _TEXT_BLOCK.search(chunk)

        if not type_m or not text_m:
            continue

        doc_type = type_m.group(1).strip().upper()
        sequence = int(seq_m.group(1)) if seq_m else 0
        filename = file_m.group(1).strip() if file_m else ""
        description = desc_m.group(1).strip() if desc_m else ""
        text = text_m.group(1)

        # Strip optional <XBRL>...</XBRL> wrapper
        xbrl_m = _XBRL_WRAP.match(text)
        if xbrl_m:
            text = xbrl_m.group(1)

        documents.append(EdgarDocument(
            doc_type=doc_type,
            sequence=sequence,
            filename=filename,
            description=description,
            text=text.strip(),
        ))

    return documents


def extract_10k(path: Path) -> Optional[tuple[str, str]]:
    """Return (accession, html) for the primary 10-K document in a submission file.

    Accession number is derived from the filename stem (standard EDGAR naming).
    Returns None if no 10-K document is found.
    """
    accession = path.stem  # e.g. "0000004281-20-000038"
    docs = parse_submission(path)
    # Prefer lowest sequence number among 10-K / 10-K/A documents
    tenk_docs = [d for d in docs if d.doc_type in TARGET_TYPES]
    if not tenk_docs:
        return None
    primary = min(tenk_docs, key=lambda d: d.sequence)
    return accession, primary.text
