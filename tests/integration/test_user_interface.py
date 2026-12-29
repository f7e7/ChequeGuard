"""Streamlit reruns, local persistence, and input handling with no model weights."""

from io import BytesIO
from unittest.mock import patch

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from chequeguard.core.analysis import analyze_document
from chequeguard.decision import Classification, Submission
from chequeguard.extraction import FieldName
from chequeguard.storage.analyses import AnalysisHistory
from chequeguard.ui import app
from tests.support import InfrastructureTestCase


def test_image() -> bytes:
    picture = Image.new("RGB", (640, 280), "white")
    ImageDraw.Draw(picture).rectangle((20, 20, 610, 245), outline="black", width=5)
    buffer = BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


class UserInterfaceTests(InfrastructureTestCase):
    def setUp(self):
        super().setUp()
        from chequeguard.core.startup import initialize_application
        self.application = initialize_application(self.settings)
        self.history = AnalysisHistory(self.application.database)
        self.ui = AppTest.from_string("from chequeguard.ui.app import main\nmain()", default_timeout=15)
        patcher = patch.object(app, "get_application", return_value=self.application)
        patcher.start()
        self.addCleanup(patcher.stop)

    def go(self, page: str):
        self.ui.run()
        self.ui.radio[0].set_value(page).run()
        self.assertFalse(self.ui.exception)

    def test_empty_history_and_results(self):
        self.go("تاریخچه")
        self.assertEqual(len(self.ui.selectbox), 0)
        self.assertIn("هنوز تحلیلی", self.ui.info[0].value)
        self.go("نتایج")
        self.assertIn("هنوز در این نشست", self.ui.info[0].value)

    def test_invalid_upload_creates_no_analysis(self):
        with patch("chequeguard.ui.views.st.file_uploader", return_value=BytesIO(b"invalid")):
            self.go("تحلیل سند")
        self.assertIn("فایل قابل خواندن نیست", self.ui.error[0].value)
        self.assertFalse(self.history.list())

    def test_upload_preview_analysis_result_and_history(self):
        image = test_image()
        with (patch("chequeguard.ui.views.st.file_uploader", return_value=BytesIO(image)),
              patch("chequeguard.core.analysis._run_model", return_value={"status": "unavailable"}) as model):
            self.go("تحلیل سند")
            self.assertEqual(len(self.ui.get("image")), 2)
            self.ui.text_area[0].set_value("چک تمرینی برای خرید تجهیزات")
            self.ui.button[0].click().run()
            self.assertFalse(self.ui.exception)
            self.assertTrue(any("نامطمئن" in warning.value for warning in self.ui.warning))
            self.assertEqual(model.call_args_list[1].args[1], b"{}\n" + image)
            self.assertEqual([call.args[0] for call in model.call_args_list], ["clip", "blip"])
        self.assertEqual(len(self.history.list()), 1)
        saved = self.history.get(self.history.list()[0].id)
        self.assertEqual(saved.summary.classification, Classification.UNCERTAIN)
        self.assertEqual(saved.evidence["stages"]["ocr"], "unavailable")
        self.assertFalse(list(self.application.settings.paths.cache.glob("analysis-*")))
        self.go("نتایج")
        self.assertTrue(any("نامطمئن" in warning.value for warning in self.ui.warning))
        self.go("تاریخچه")
        self.assertEqual(self.ui.selectbox[0].value, saved.summary.id)
        self.assertTrue(any("نامطمئن" in warning.value for warning in self.ui.warning))
        self.assertEqual(len(self.history.list()), 1)

    def test_optional_caption_skip_and_blank_description_launch_no_workers(self):
        with (patch("chequeguard.ui.views.st.file_uploader", return_value=BytesIO(test_image())),
              patch("chequeguard.core.analysis._run_model") as model):
            self.go("تحلیل سند")
            self.ui.checkbox[0].uncheck()
            self.ui.button[0].click().run()
            self.assertFalse(self.ui.exception)
            model.assert_not_called()
        saved = self.history.get(self.history.list()[0].id)
        self.assertEqual(saved.evidence["stages"]["blip"], "skipped")
        self.assertEqual(saved.summary.classification, Classification.UNCERTAIN)
        self.assertIn("blip", saved.evidence["decision"]["missing_evidence"])

    def test_broken_worker_report_does_not_abort_analysis(self):
        with patch("chequeguard.core.analysis.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b'{"status":"complete","report":{}}'
            saved = analyze_document(self.application, test_image(), Submission({}, "سند"), lambda _: None)
        self.assertEqual(saved.evidence["stages"], {"ocr": "unavailable", "blip": "failed", "clip": "failed"})
        self.assertEqual(saved.summary.classification, Classification.UNCERTAIN)

    def test_quality_and_invalid_field_warnings_are_visible(self):
        buffer = BytesIO()
        Image.new("RGB", (72, 72), "white").save(buffer, format="PNG")
        with (patch("chequeguard.ui.views.st.file_uploader", return_value=buffer),
              patch("chequeguard.core.analysis._run_model", return_value={"status": "timeout"})):
            self.go("تحلیل سند")
            self.assertTrue(any("تقریباً یکنواخت" in w.value and "وضوح پایین" in w.value for w in self.ui.warning))
            date = next(item for item in self.ui.text_input if "تاریخ" in item.label)
            date.set_value("۱۴۰۴/۱۳/۲۰")
            self.ui.button[0].click().run()
            self.assertFalse(self.ui.exception)
            self.assertTrue(any("تاریخ" in w.value for w in self.ui.warning))
            self.assertTrue(any("مهلت" in item.value for item in self.ui.caption))

    def test_missing_ocr_does_not_hide_confirmed_submission_conflict(self):
        fields = {FieldName.AMOUNT_NUMERIC: "۱۰۰ ریال", FieldName.AMOUNT_IN_WORDS: "دویست ریال"}
        progress = []
        with patch("chequeguard.core.analysis._run_model", return_value={"status": "unavailable"}):
            saved = analyze_document(self.application, test_image(), Submission(fields), progress.append)
        self.assertEqual(saved.summary.classification, Classification.INCONSISTENT)
        self.assertIn("amount_in_words_mismatch", saved.evidence["decision"]["conflict_categories"])
        self.assertEqual(progress, ["preprocess", "ocr", "clip", "blip", "decision", "save"])
        self.go("تاریخچه")
        self.assertTrue(any("در خود ثبت" in item.value for item in self.ui.markdown))
        self.assertTrue(any("ناسازگار" in error.value for error in self.ui.error))

    def test_upload_uses_bytes_and_keeps_filename_description_and_pixels_out_of_storage(self):
        data = test_image()
        upload = BytesIO(data)
        upload.name = "../../synthetic-filename.png"
        description = "synthetic-private-marker"
        with (patch("chequeguard.ui.views.st.file_uploader", return_value=upload),
              patch("chequeguard.core.analysis._run_model", return_value={"status": "unavailable"})):
            self.go("تحلیل سند")
            self.ui.text_area[0].set_value(description)
            self.ui.button[0].click().run()
            self.assertFalse(self.ui.exception)
        with self.application.database.connection(readonly=True) as db:
            row = db.execute("SELECT evidence_json FROM analysis_results").fetchone()[0]
        self.assertNotIn(description, row)
        self.assertNotIn(upload.name, row)
        self.assertNotIn(data.hex(), row)
        self.assertFalse(self.history.get("synthetic'unknown"))
        logs = (self.application.settings.paths.logs / "chequeguard.log").read_text()
        self.assertNotIn(description, logs)
        self.assertNotIn(upload.name, logs)
