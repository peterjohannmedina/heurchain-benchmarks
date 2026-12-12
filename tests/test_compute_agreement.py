import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AgreementReportTest(unittest.TestCase):
    def test_no_shared_questions_is_distinct_from_disagreement(self):
        script = Path(__file__).resolve().parents[1] / "compute_agreement.py"
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for label, qid, correct in [("A", "q1", True), ("B", "q2", True), ("C", "q1", False)]:
                path = Path(directory) / f"{label}.json"
                path.write_text(json.dumps({
                    "question_type": "multi-session",
                    "cloud_judge": {"model": label},
                    "overall_qa_acc": float(correct),
                    "records": [{"question_id": qid, "correct": correct}],
                }), encoding="utf-8")
                paths.append(str(path))

            report = subprocess.check_output(
                [sys.executable, str(script), "--runs", *paths], text=True
            )

        self.assertIn("| `A` | `B` | N/A | 0 |", report)
        self.assertIn("| `A` | `C` | 0.00% | 1 |", report)
