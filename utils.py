"""PDF text extraction with an OCR fallback for scanned resumes."""

import unicodedata
from functools import lru_cache

import fitz

from config import MAX_FILE_MB, MAX_PAGES


class PDFError(Exception):
    """A PDF problem with a message that is safe to show to the user."""


@lru_cache(maxsize=1)
def _get_ocr_reader():
    # Imported and created lazily: EasyOCR pulls in PyTorch and downloads
    # models, which is only worth paying for when a PDF has no text layer.
    import easyocr

    return easyocr.Reader(["en"], verbose=False)


def _open_pdf(pdf_bytes):
    if not pdf_bytes:
        raise PDFError("The uploaded file is empty.")

    size_mb = len(pdf_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise PDFError(f"The file is {size_mb:.1f} MB. The limit is {MAX_FILE_MB} MB.")

    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFError("This file could not be opened as a PDF. It may be corrupt.") from exc

    if pdf.needs_pass:
        pdf.close()
        raise PDFError("This PDF is password-protected. Please upload an unlocked copy.")

    if pdf.page_count == 0:
        pdf.close()
        raise PDFError("This PDF has no pages.")

    if pdf.page_count > MAX_PAGES:
        pages = pdf.page_count
        pdf.close()
        raise PDFError(f"This PDF has {pages} pages. Resumes up to {MAX_PAGES} pages are supported.")

    return pdf


def extract_text_pymupdf(pdf):
    return "".join(page.get_text() for page in pdf)


def extract_text_ocr(pdf):
    reader = _get_ocr_reader()
    pages = []

    for page in pdf:
        pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
        # Pass the PNG bytes straight to EasyOCR: no temp files to clean
        # up or to collide between concurrent sessions.
        result = reader.readtext(pix.tobytes("png"), detail=0)
        pages.append("\n".join(result))

    return "\n".join(pages)


def extract_text_from_pdf(pdf_bytes):
    """Return (text, used_ocr). Raises PDFError for files we cannot handle."""
    with _open_pdf(pdf_bytes) as pdf:
        text = normalize_text(extract_text_pymupdf(pdf))
        if text.strip():
            return text, False

        text = normalize_text(extract_text_ocr(pdf))

    if not text.strip():
        raise PDFError("No readable text was found in this PDF, even with OCR.")

    return text, True


def normalize_text(text):
    """Expand ligatures (ﬁ, ﬀ, ﬃ ...) and other compatibility characters.

    PDFs made by Word or LaTeX often store "ffi" in "Office" as one glyph,
    which would otherwise reach the parser as "Oﬃce".
    """
    return unicodedata.normalize("NFKC", text)
