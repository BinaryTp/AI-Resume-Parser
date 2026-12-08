from functools import lru_cache

import fitz


@lru_cache(maxsize=1)
def _get_ocr_reader():
    # Imported and created lazily: EasyOCR pulls in PyTorch and downloads
    # models, which is only worth paying for when a PDF has no text layer.
    import easyocr

    return easyocr.Reader(["en"])


def extract_text_pymupdf(pdf_bytes):
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        return "".join(page.get_text() for page in pdf)


def extract_text_ocr(pdf_bytes):
    reader = _get_ocr_reader()
    pages = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page in pdf:
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
            # Pass the PNG bytes straight to EasyOCR: no temp files to clean
            # up or to collide between concurrent sessions.
            result = reader.readtext(pix.tobytes("png"), detail=0)
            pages.append("\n".join(result))

    return "\n".join(pages)


def extract_text_from_pdf(pdf_bytes):
    text = extract_text_pymupdf(pdf_bytes)

    if text.strip():
        return text

    return extract_text_ocr(pdf_bytes)
