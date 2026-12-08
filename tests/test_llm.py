import unittest
from unittest import mock

import llm
from llm import analyze_resume, normalize_result


SAMPLE_RESUME = """
John Doe
Software Engineer
john.doe@example.com
+1 555 123 4567
Skills: Python, JavaScript, SQL, Docker
Education: B.Tech in Computer Science, ABC University, 2020-2024
Projects: Built a chatbot using Python and FastAPI
"""


class FallbackParserTests(unittest.TestCase):
    def setUp(self):
        # Never hit the real Gemini API from tests, even if .env has a key.
        patcher = mock.patch.object(llm, "model", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_analyze_resume_falls_back_without_model(self):
        result = analyze_resume(SAMPLE_RESUME)

        self.assertEqual(result["name"], "John Doe")
        self.assertEqual(result["email"], "john.doe@example.com")
        self.assertEqual(result["phone"], "+1 555 123 4567")
        self.assertIn("Python", result["skills"])
        self.assertTrue(0 <= result["ats_score"] <= 100)
        self.assertEqual(result["_source"], "fallback")

    def test_phone_skips_date_ranges(self):
        text = "Jane Roe\nEducation: BSc, 2019-2023\nPhone: 98765 43210\n"
        self.assertEqual(analyze_resume(text)["phone"], "98765 43210")

    def test_name_skips_resume_heading(self):
        text = "Resume\nJane Roe\njane@example.com\n"
        self.assertEqual(analyze_resume(text)["name"], "Jane Roe")

    def test_empty_text(self):
        result = analyze_resume("   ")
        self.assertEqual(result["_source"], "fallback")
        self.assertEqual(result["skills"], [])


class GeminiPathTests(unittest.TestCase):
    def _fake_model(self, response_text):
        model = mock.Mock()
        model.generate_content.return_value = mock.Mock(text=response_text)
        return model

    def test_gemini_response_is_normalized(self):
        fake = self._fake_model('{"name": "A", "skills": "Python, SQL", "ats_score": "85"}')
        with mock.patch.object(llm, "model", fake):
            result = analyze_resume(SAMPLE_RESUME)
        self.assertEqual(result["_source"], "gemini")
        self.assertEqual(result["skills"], ["Python", "SQL"])
        self.assertEqual(result["ats_score"], 85)

    def test_bad_gemini_response_falls_back_with_reason(self):
        fake = self._fake_model("not json")
        with mock.patch.object(llm, "model", fake), self.assertLogs(llm.logger, "ERROR"):
            result = analyze_resume(SAMPLE_RESUME)
        self.assertEqual(result["_source"], "fallback")
        self.assertIn("JSONDecodeError", result["_error"])


class NormalizeResultTests(unittest.TestCase):
    def test_score_is_coerced_and_clamped(self):
        self.assertEqual(normalize_result({"ats_score": "78/100"})["ats_score"], 78)
        self.assertEqual(normalize_result({"ats_score": 150})["ats_score"], 100)
        self.assertEqual(normalize_result({"ats_score": -5})["ats_score"], 0)
        self.assertEqual(normalize_result({"ats_score": None})["ats_score"], 0)
        self.assertEqual(normalize_result({"ats_score": "high"})["ats_score"], 0)

    def test_missing_fields_get_defaults(self):
        result = normalize_result({})
        self.assertEqual(result["name"], "")
        self.assertEqual(result["skills"], [])
        self.assertEqual(result["education"], [])

    def test_single_dict_and_bad_entries(self):
        result = normalize_result({
            "education": {"degree": "BSc", "grade": 9.1},
            "projects": [{"title": "X", "technologies": "Go, Rust"}, "junk", None],
            "certifications": None,
        })
        self.assertEqual(result["education"][0]["degree"], "BSc")
        self.assertEqual(result["education"][0]["grade"], "9.1")
        self.assertEqual(result["education"][0]["institution"], "")
        self.assertEqual(len(result["projects"]), 1)
        self.assertEqual(result["projects"][0]["technologies"], ["Go", "Rust"])
        self.assertEqual(result["certifications"], [])


if __name__ == "__main__":
    unittest.main()
