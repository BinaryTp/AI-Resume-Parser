import unittest
from unittest import mock

import fitz

import utils
from utils import PDFError, extract_text_from_pdf


def make_pdf(text="Jane Roe\njane@example.com", pages=1, password=None):
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page().insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    if password:
        data = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    else:
        data = doc.tobytes()
    doc.close()
    return data


class ExtractTextTests(unittest.TestCase):
    def test_text_pdf(self):
        text, used_ocr = extract_text_from_pdf(make_pdf())
        self.assertIn("jane@example.com", text)
        self.assertFalse(used_ocr)

    def test_ligatures_are_expanded(self):
        self.assertEqual(utils.normalize_text("MS Oﬃce, Proﬁle, Workﬂow"), "MS Office, Profile, Workflow")

    def test_empty_file(self):
        with self.assertRaisesRegex(PDFError, "empty"):
            extract_text_from_pdf(b"")

    def test_corrupt_file(self):
        with self.assertRaisesRegex(PDFError, "could not be opened"):
            extract_text_from_pdf(b"this is not a pdf")

    def test_password_protected(self):
        with self.assertRaisesRegex(PDFError, "password"):
            extract_text_from_pdf(make_pdf(password="secret"))

    def test_too_many_pages(self):
        with mock.patch.object(utils, "MAX_PAGES", 2):
            with self.assertRaisesRegex(PDFError, "3 pages"):
                extract_text_from_pdf(make_pdf(pages=3))

    def test_too_large(self):
        with mock.patch.object(utils, "MAX_FILE_MB", 0):
            with self.assertRaisesRegex(PDFError, "limit"):
                extract_text_from_pdf(make_pdf())

    def test_scanned_pdf_uses_ocr(self):
        blank = fitz.open()
        blank.new_page()
        data = blank.tobytes()
        fake_reader = mock.Mock()
        fake_reader.readtext.return_value = ["Alex Kim", "alex@example.com"]
        with mock.patch.object(utils, "_get_ocr_reader", return_value=fake_reader):
            text, used_ocr = extract_text_from_pdf(data)
        self.assertTrue(used_ocr)
        self.assertIn("alex@example.com", text)

    def test_scanned_pdf_with_no_text_at_all(self):
        blank = fitz.open()
        blank.new_page()
        fake_reader = mock.Mock()
        fake_reader.readtext.return_value = []
        with mock.patch.object(utils, "_get_ocr_reader", return_value=fake_reader):
            with self.assertRaisesRegex(PDFError, "No readable text"):
                extract_text_from_pdf(blank.tobytes())


if __name__ == "__main__":
    unittest.main()
