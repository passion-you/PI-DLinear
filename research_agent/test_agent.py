"""Offline tests for the search policy, source traceability and report generation."""

import io
import json
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import agent
    from .screening import analyze
else:
    import agent
    from screening import analyze


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((agent.HERE / "topic.json").read_text(encoding="utf-8"))
        self.snapshot = json.loads(agent.SOURCE.read_text(encoding="utf-8"))

    def test_journal_and_evidence_spans(self):
        raw = self.snapshot["candidates"]
        result = analyze(raw, self.snapshot["events"], self.config["reviewed"])
        self.assertEqual(result["counts"], {"forecast": 3, "adjacent": 3, "excluded": 3})
        self.assertEqual(result["received"], 51)
        self.assertEqual(sum(r["reviewed"] for r in result["candidates"]), 3)
        self.assertEqual(result["decisions"][0]["sources"], ["R01", "R03"])
        self.assertEqual(result["decisions"][1]["sources"], ["R03"])
        for article, row in zip(raw, result["candidates"], strict=True):
            self.assertIsNotNone(row["step"])
            for hit in row["hits"].values():
                self.assertEqual(article[hit["field"]][hit["start"]:hit["end"]], hit["term"])
        # The seed paper has no stored abstract. Do not infer nodes from human notes.
        seed = result["candidates"][4]
        self.assertFalse(seed["has_abstract"])
        self.assertFalse(seed["hits"])

    def test_unrelated_and_separate_evidence_cannot_trigger_joint_warning(self):
        one = agent.entry("GPU power prediction", "https://example.org/a", "2026",
                          "We use prediction intervals.", "fixture")
        two = agent.entry("Thermal-guided GPU power forecasting", "https://example.org/b",
                          "2026", "", "fixture")
        other = agent.entry("Wind power forecasting", "https://example.org/c", "2026",
                            "GPU memory use is low. Thermal-guided prediction intervals.", "fixture")
        split = analyze([one, two, other], [], [])
        self.assertEqual(split["decisions"][1]["sources"], [])
        self.assertEqual(split["counts"]["excluded"], 1)
        two["abstract"] = "We use prediction intervals and a power budget."
        joint = analyze([one, two, other], [], [])
        self.assertEqual(joint["decisions"][1]["sources"], ["R02"])
        self.assertNotIn("budget", [q["feature"] for q in joint["next_queries"]])
        empty = analyze([], [], self.config["reviewed"])
        self.assertTrue(all(not d["sources"] for d in empty["decisions"]))

    @patch.dict(agent.os.environ, {"AGENT_PLAN_URL": ""})
    @patch.object(agent.time, "sleep")
    def test_query_budget_retries_and_deduplication(self, sleep):
        seed = self.snapshot["candidates"][0]
        with patch.object(agent, "crossref", side_effect=[TimeoutError(), [seed], [seed]]), \
             patch.object(agent, "arxiv", return_value=[seed]):
            records, events = agent.search([self.config["focuses"][0]], 16)
        self.assertEqual(len(records), 1)
        self.assertEqual(events[0]["action"], "debug")
        successful = [e for e in events if "received" in e]
        self.assertEqual(len(successful), 4)
        self.assertEqual(len({e["query"] for e in successful}), 4)
        self.assertEqual(sum(e["direct"] for e in successful), 1)
        sleep.assert_called()

    @patch.object(agent, "fetch", side_effect=AssertionError("unexpected network access"))
    def test_replay_is_deterministic_and_does_not_overwrite_input(self, fetch):
        with TemporaryDirectory() as d:
            raw = agent.SOURCE.read_bytes()
            source = Path(d) / "input.json"
            source.write_bytes(raw)
            report, output = Path(d) / "review.md", Path(d) / "analysis.json"
            cmd = ["agent.py", "--offline", "--snapshot", str(source), "--as-of", "2026-12-26",
                   "--report", str(report), "--analysis", str(output)]
            with patch.object(agent.sys, "argv", cmd):
                self.assertEqual(agent.main(), 0)
                first = (report.read_bytes(), output.read_bytes())
                self.assertEqual(agent.main(), 0)
                self.assertEqual(first, (report.read_bytes(), output.read_bytes()))
            with patch.object(agent.sys, "argv", cmd + ["--journal", str(source)]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                agent.main()
            self.assertEqual(source.read_bytes(), raw)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
