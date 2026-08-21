from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """
    A single piece of a document after splitting.
    This is the core unit that flows through the whole pipeline:
    chunk -> embedding -> vector store -> retrieval -> citation.
    """
    text: str
    page_number: int
    chunk_id: str
    source_file: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Document:
    """
    Represents one uploaded PDF after loading.
    Holds raw per-page text before chunking happens.
    """
    filename: str
    pages: list[str]  # pages[0] = text of page 1, pages[1] = text of page 2, etc.

    @property
    def total_pages(self) -> int:
        return len(self.pages)