from pypdf import PdfReader
from models.document import Document


class DocumentLoader:
    """
    Responsible for ONE thing: turning a PDF file into a Document object
    with text separated by page.

    Why a class and not a function? Because later we'll want to support
    other file types (e.g. .docx, .txt) - we can create a TxtLoader or
    DocxLoader with the same interface (a `load` method), and the rest
    of the pipeline won't need to change at all. That's the point of
    designing to an interface rather than a concrete implementation.
    """

    def load(self, file_path: str) -> Document:
        reader = PdfReader(file_path)
        pages = []

        for page in reader.pages:
            text = page.extract_text() or ""  # extract_text() can return None for image-only pages
            pages.append(text)

        filename = file_path.split("/")[-1].split("\\")[-1]  # works cross-platform
        return Document(filename=filename, pages=pages)