from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from app.config import (
    CHUNK_MIN_CHARS,
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP,
    CHUNK_MIN_FRAGMENT,
)

@dataclass
class Paragraph:
    text: str
    page: int


@dataclass
class Section:
    title: str
    level: int = 0
    paragraphs: List[Paragraph] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    page_start: int
    page_end: int
    section: str
    text: str

_HEADING_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十百零]+[章节课]\s*\S*"),
    re.compile(r"^\d+(\.\d+)*\s+\S+"),
    re.compile(r"^(Chapter|Section|Part)\s+\d+", re.IGNORECASE),
]


def is_heading(line:str) ->bool:
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if line.endswith(("。", "！", "？", ".", "!", "?")):
        return False
    return any(p.match(line) for p in _HEADING_PATTERNS)

def _heading_level(line:str) ->int:
    m = re.match(r"^(\d+(?:\.\d+)*)", line.strip())
    if m:
        return m.group(1).count(".") + 1
    return 1

def split_into_sections(paragraphs:List[Paragraph]) ->List[Section]:
    sections:List[Section] =[]
    current =Section(title="前沿"，level=0)
    for p in paragraphs:
        if is_heading(p.text):
            if current.paragraphs:
                sections.append(current)
                current =Section(title=p.text.strip(), level=_heading_level(p.text))
        else:
            current.paragraphs.append(p)
    if current.paragraphs:
        sections.append(current)
    return sections