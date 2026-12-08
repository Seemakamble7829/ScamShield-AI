import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.history import InvestigationHistoryStore


class InvestigationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "history.sqlite3"

    def tearDown(self):
        self.temp_dir.cleanup()

    def save(self, store, investigation_id="investigation-1", content="private text"):
        return store.save_completed(
            investigation_id=investigation_id,
            timestamp="2026-01-01T00:00:00+00:00",
            investigation_type="message",
            investigation_mode="live_ai",
            submitted_content=content,
            risk_category="High",
            risk_score=None,
            scam_category="phishing",
            report_data={
                "risk_level": "High",
                "category": "phishing",
                "summary": "Mocked report.",
            },
        )

    def test_completed_report_is_persisted_without_input_by_default(self):
        store = InvestigationHistoryStore(self.database_path)
        saved = self.save(store)
        retrieved = store.get_completed(saved.investigation_id)

        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.status, "completed")
        self.assertIsNone(retrieved.submitted_content)
        self.assertEqual(retrieved.risk_score, None)
        self.assertEqual(retrieved.report_data["summary"], "Mocked report.")

    def test_input_storage_is_opt_in(self):
        store = InvestigationHistoryStore(
            self.database_path,
            store_submitted_content=True,
        )
        saved = self.save(store)
        self.assertEqual(saved.submitted_content, "private text")

    def test_repeated_id_does_not_duplicate_a_record(self):
        store = InvestigationHistoryStore(self.database_path)
        first = self.save(store)
        second = self.save(store)
        self.assertEqual(first.investigation_id, second.investigation_id)
        self.assertEqual(len(store.list_completed()), 1)

    def test_delete_and_list_pagination(self):
        store = InvestigationHistoryStore(self.database_path)
        self.save(store, "first")
        self.save(store, "second")
        self.assertEqual(len(store.list_completed(limit=1)), 1)
        self.assertTrue(store.delete_completed("first"))
        self.assertFalse(store.delete_completed("first"))
        self.assertEqual(
            store.delete_all_completed(),
            1,
        )
        self.assertEqual(store.list_completed(), [])

    def test_failures_are_kept_separately_and_do_not_create_reports(self):
        store = InvestigationHistoryStore(self.database_path)
        store.record_failure(
            investigation_id="failed-1",
            investigation_type="message",
            request_id="request-1",
            error_type="GeminiAPIError",
        )
        self.assertEqual(store.list_completed(), [])
        connection = sqlite3.connect(self.database_path)
        try:
            row = connection.execute(
                "SELECT investigation_id, error_type FROM investigation_failures"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(row, ("failed-1", "GeminiAPIError"))

    def test_invalid_pagination_is_rejected(self):
        store = InvestigationHistoryStore(self.database_path)
        with self.assertRaisesRegex(ValueError, "pagination"):
            store.list_completed(limit=0)


if __name__ == "__main__":
    unittest.main()
