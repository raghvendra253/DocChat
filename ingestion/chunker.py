from models.document import Document, Chunk
import uuid


class TextChunker:
    """
    Splits a Document's pages into overlapping chunks.

    Why overlap? If a sentence/idea is split exactly at a chunk boundary,
    neither chunk alone has the full context. Overlap (e.g. last 50 words
    of chunk N also appear at the start of chunk N+1) reduces the chance
    that meaning gets cut in half.

    Why per-page instead of joining the whole doc into one string first?
    Because joining everything loses page boundaries - we'd have no way
    to know "this chunk came from page 3" afterward. So we chunk EACH
    page separately and tag every chunk with that page's number.
    """

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        # chunk_size and overlap are in characters (simple + good enough for a baseline).
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, document: Document) -> list[Chunk]:
        all_chunks = []

        for page_index, page_text in enumerate(document.pages):
            page_number = page_index + 1  # humans count pages from 1, not 0
            if not page_text.strip():
                continue  # skip blank/image-only pages

            page_chunks = self._chunk_text(page_text)

            for text in page_chunks:
                chunk = Chunk(
                    text=text,
                    page_number=page_number,
                    chunk_id=str(uuid.uuid4()),
                    source_file=document.filename,
                )
                all_chunks.append(chunk)

        return all_chunks

    def _chunk_text(self, text: str) -> list[str]:
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.overlap  # step back by `overlap` so chunks share some text

            if start >= text_length:
                break

        return chunks