"""Offline regression tests: no real model/server calls."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from dataset_adapter import adapt_dataset
from evaluation import evaluate_dataset, filter_v2_recall_papers, normalize_arxiv_id
from paper_agent import PaperSearchAgent, gather_checked
from runtime_io import PROJECT_ROOT, atomic_write_json, load_dataset, validate_result
from utils import Paper, PaperSearchV2Client, httpx_request_with_retry


def tool(name="search", arguments=None):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(arguments or {"query": "test search"})))


class TestDatasetAndMetrics(unittest.TestCase):
    def test_adapter_preserves_fields_text_and_gold_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.jsonl", Path(directory) / "adapted.jsonl"
            original = {"query_id": "q1", "final_query": "  Unchanged Query?  ",
                        "answer_arxiv_ids": ["2401.00002v2", "2401.00001"], "answer_count": 2, "domain": "CS"}
            source.write_text("\n" + json.dumps(original) + "\n\n", encoding="utf-8")
            rows = adapt_dataset(source, output)
            self.assertEqual(rows[0]["question"], original["final_query"])
            self.assertEqual(rows[0]["answer_arxiv_id"], original["answer_arxiv_ids"])
            self.assertTrue(all(rows[0][key] == value for key, value in original.items()))
            self.assertEqual(rows[0]["source_dataset_index"], 0)
            self.assertEqual(load_dataset(output), rows)
            with self.assertRaises(FileExistsError):
                adapt_dataset(source, output)
            with self.assertRaises(ValueError):
                adapt_dataset(source, source)

    def test_conflicting_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            source.write_text(json.dumps({"question": "A", "final_query": "B", "answer_arxiv_id": ["2401.00001"]}))
            with self.assertRaisesRegex(ValueError, "conflicting Query"):
                load_dataset(source)

    def test_missing_and_failed_queries_count_as_zero(self):
        rows = [{"query_id": f"q{i}", "question": f"query{i}", "answer_arxiv_id": ["2401.00001"]} for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            details_dir = Path(directory)
            atomic_write_json(details_dir / "Falcon_0.json", {**rows[0], "status": "completed", "details": {"2401.00001": {"score": 0.9}}})
            atomic_write_json(details_dir / "Falcon_2.json", {**rows[2], "status": "failed", "details": {"2401.00001": {"score": 0.9}}})
            report = evaluate_dataset(rows, details_dir)
            self.assertEqual(report["metric_denominator"], 3)
            self.assertEqual(report["completed_queries"], 1)
            self.assertEqual(report["missing_queries"], 1)
            self.assertEqual(report["invalid_or_failed_queries"], 1)
            self.assertAlmostEqual(report["top_k"]["25"]["f1"], 1 / 3)
            self.assertFalse(report["complete"])

    def test_wrong_query_and_fingerprint_not_reused(self):
        row = {"query_id": "q1", "question": "query"}
        valid = {**row, "status": "completed", "run_fingerprint": "a", "details": {}}
        validate_result(valid, row, run_fingerprint="a")
        for data in [{**valid, "query_id": "q2"}, {**valid, "question": "other"}, {**valid, "status": "failed"}, {**valid, "run_fingerprint": "b"}]:
            with self.assertRaises(ValueError):
                validate_result(data, row, run_fingerprint="a")

    def test_legacy_requires_explicit_opt_in(self):
        row = {"query_id": "q1", "question": "query"}
        with self.assertRaises(ValueError):
            validate_result({"details": {}}, row)
        validate_result({"details": {}}, row, allow_legacy=True)

    def test_id_version_and_raw_id_fallback(self):
        self.assertEqual(normalize_arxiv_id("2401.00001v12"), "2401.00001")
        self.assertEqual(normalize_arxiv_id("non-arxiv-paper"), "non-arxiv-paper")
        predictions = filter_v2_recall_papers({"raw-a": {"arxiv_id": "2401.00001v2", "score": 0.8},
                                              "2401.00001": {"score": 0.7}}, 0.0)
        self.assertEqual(predictions, ["2401.00001"])

    def test_malformed_paper_api_not_misread_as_empty(self):
        self.assertEqual(PaperSearchV2Client._extract_items({"data": []}), [])
        for payload in [{"code": 0, "data": {}}, {}, [], {"data": [None]}]:
            with self.assertRaises(ValueError):
                PaperSearchV2Client._extract_items(payload)

    def test_runner_isolates_failure_and_preserves_resume_attempts(self):
        calls = []
        class FakeAgent:
            def __init__(self, *args, **kwargs):
                pass
            async def close(self):
                pass
            async def run(self, question, save_path, **metadata):
                calls.append(metadata["query_id"])
                data = {**metadata, "question": question, "status": "completed", "details": {}}
                if metadata["query_id"] == "q0":
                    atomic_write_json(save_path, {**data, "status": "failed"})
                    raise RuntimeError("offline intentional first-row failure")
                atomic_write_json(save_path, data)
        with tempfile.TemporaryDirectory() as directory:
            dataset, output = Path(directory) / "dataset.jsonl", Path(directory) / "results"
            dataset.write_text("\n".join(json.dumps({"query_id": f"q{i}", "question": f"query{i}",
                                                     "answer_arxiv_id": ["2401.00001"]}) for i in range(2)))
            argv = ["run_paper_agent.py", "--dataset", str(dataset), "--save-dir", str(output),
                    "--retry-rounds", "1", "--max-steps", "1", "--max-parallel-calls", "1"]
            for invocation in range(2):
                with patch.object(sys, "argv", argv), patch("paper_agent.PaperSearchAgent", FakeAgent), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        runpy.run_path(str(PROJECT_ROOT / "run_paper_agent.py"), run_name="__main__")
                self.assertEqual(raised.exception.code, 1)
                manifest = json.loads((output / "run_manifest.json").read_text())
                self.assertEqual(manifest["completed_queries"], 1)
                self.assertEqual(manifest["failed_queries"], 1)
                self.assertEqual(manifest["queries"][0]["attempts"], invocation + 1)
                self.assertEqual(manifest["queries"][1]["attempts"], 1)
            self.assertEqual(calls, ["q0", "q1", "q0"])
            self.assertEqual(len(list((output / "details" / "archive").glob("*.json"))), 1)


class TestAgentFailureSafety(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.result = Path(self.directory.name) / "result.json"
        self.agent = PaperSearchAgent(logging.getLogger("offline-tests"), max_steps=2,
                                      thought_log_path=str(Path(self.directory.name) / "thought.log"))

    async def asyncTearDown(self):
        await self.agent.close()
        self.directory.cleanup()

    async def test_none_message_content_does_not_crash(self):
        self.agent._get_next_turn_message = lambda query, **kwargs: (SimpleNamespace(content=None), [tool()])
        self.agent.search = AsyncMock(return_value=0.0)
        await self.agent.run("query", str(self.result), query_id="q1")
        data = json.loads(self.result.read_text())
        self.assertEqual(data["status"], "completed")
        self.assertEqual(len(data["steps"]), 2)
        self.assertIn("None", Path(self.agent.thought_log_path).read_text())

    async def test_planner_failure_saved_as_failed(self):
        def fail(query, **kwargs):
            raise RuntimeError("offline planner failure")
        self.agent._get_next_turn_message = fail
        with self.assertRaisesRegex(RuntimeError, "planner failure"):
            await self.agent.run("query", str(self.result), query_id="q1")
        self.assertEqual(json.loads(self.result.read_text())["status"], "failed")

    async def test_search_failure_not_poisoned_as_zero_results(self):
        self.agent.client.search = AsyncMock(side_effect=RuntimeError("offline search failure"))
        with self.assertRaisesRegex(RuntimeError, "Search request failed"):
            await self.agent.search("query")
        self.assertNotIn("query", self.agent.history_search_queries)

    async def test_no_required_tool_call_is_failure(self):
        self.agent._get_next_turn_message = lambda query, **kwargs: (SimpleNamespace(content="reply"), None)
        with self.assertRaisesRegex(ValueError, "no tool calls"):
            await self.agent.run("query", str(self.result))
        self.assertEqual(json.loads(self.result.read_text())["status"], "failed")

    async def test_malformed_tool_arguments_are_rejected(self):
        for bad_tool in [tool("unknown"), tool(arguments=[1]), tool(arguments={"irrelevant": "x"})]:
            with self.assertRaises(ValueError):
                await self.agent._execute_tool_calls([bad_tool])

    async def test_timeout_keeps_failed_status(self):
        self.agent._get_next_turn_message = lambda query, **kwargs: (SimpleNamespace(content=""), [tool()])
        async def slow(*args, **kwargs):
            await asyncio.sleep(0.2)
            return 0
        self.agent.search = slow
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(self.agent.run("query", str(self.result)), timeout=0.02)
        self.assertEqual(json.loads(self.result.read_text())["status"], "failed")

    async def test_selector_class_zero_is_unchanged(self):
        response = httpx.Response(200, json={"data": [{"probs": [0.23, 0.77]}]}, request=httpx.Request("POST", "http://test/classify"))
        with patch("paper_agent.httpx_request_with_retry", new=AsyncMock(return_value=response)):
            score = await self.agent.get_relevance_score("query", Paper(paper_id="2401.00001", title="Title", abstract="Abstract"))
        self.assertEqual(score, 0.23)

    async def test_selector_repairs_only_explicit_token_overflow(self):
        request = httpx.Request("POST", "http://test/classify")
        overflow = httpx.Response(400, json={"error": {"message":
            "This model's maximum context length is 2048 tokens. However, your request has 2597 input tokens. "
            "Please reduce the length of the input messages."}}, request=request)
        success = httpx.Response(200, json={"data": [{"probs": [0.23, 0.77]}]}, request=request)
        paper = Paper(paper_id="1812.01238", title="Unchanged Paper Title", abstract=" ".join(f"word{i}" for i in range(400)))
        query = "Keep this query exactly unchanged"
        mocked = AsyncMock(side_effect=[overflow, success])
        with patch("paper_agent.httpx_request_with_retry", new=mocked):
            score = await self.agent.get_relevance_score(query, paper)
        self.assertEqual(score, 0.23)
        self.assertEqual(mocked.await_count, 2)
        first = mocked.await_args_list[0].kwargs["json"]["input"][0]
        repaired = mocked.await_args_list[1].kwargs["json"]["input"][0]
        expected_first = self.agent.prompts["get_selected"].format(title=paper.title, abstract=paper.abstract, user_query=query)
        self.assertEqual(first, expected_first)
        self.assertIn(paper.title, repaired)
        self.assertIn(query, repaired)
        self.assertLess(len(repaired), len(first))
        self.assertEqual(paper.abstract, " ".join(f"word{i}" for i in range(400)))

    async def test_selector_unrelated_bad_request_is_not_hidden(self):
        request = httpx.Request("POST", "http://test/classify")
        response = httpx.Response(400, json={"error": {"message": "Unknown model"}}, request=request)
        mocked = AsyncMock(return_value=response)
        with patch("paper_agent.httpx_request_with_retry", new=mocked):
            with self.assertRaises(httpx.HTTPStatusError):
                await self.agent.get_relevance_score("query", Paper(paper_id="2401.00001", title="Title", abstract="Abstract"))
        self.assertEqual(mocked.await_count, 1)

    async def test_selector_requires_binary_normalized_probability_vector(self):
        request = httpx.Request("POST", "http://test/classify")
        for probs in ([0.2], [0.2, 0.2], [0.2, 0.3, 0.5], [True, 0.0]):
            with self.subTest(probs=probs):
                response = httpx.Response(
                    200, json={"data": [{"probs": probs}]}, request=request,
                )
                with patch(
                    "paper_agent.httpx_request_with_retry",
                    new=AsyncMock(return_value=response),
                ):
                    with self.assertRaisesRegex(ValueError, "malformed classification"):
                        await self.agent.get_relevance_score(
                            "query",
                            Paper(paper_id="2401.00001", title="Title", abstract="Abstract"),
                        )

    async def test_selector_cannot_shorten_query_to_hide_overflow(self):
        request = httpx.Request("POST", "http://test/classify")
        response = httpx.Response(400, json={"error": {"message":
            "maximum context length is 2048 tokens. request has 3000 input tokens"}}, request=request)
        mocked = AsyncMock(return_value=response)
        with patch("paper_agent.httpx_request_with_retry", new=mocked):
            with self.assertRaises(httpx.HTTPStatusError):
                await self.agent.get_relevance_score("query", Paper(paper_id="2401.00001", title="Title", abstract=""))
        self.assertEqual(mocked.await_count, 1)

    async def test_checked_gather_awaits_sibling_before_failure(self):
        completed = []
        async def fail():
            raise RuntimeError("failed")
        async def sibling():
            await asyncio.sleep(0.01)
            completed.append(True)
        with self.assertRaises(RuntimeError):
            await gather_checked(fail(), sibling())
        self.assertEqual(completed, [True])

    async def test_http_retry_callback_records_cancelled_semaphore_wait(self):
        attempts = []
        semaphore = asyncio.Semaphore(0)
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: self.fail("request must not start while semaphore is blocked")
            ),
        )
        try:
            task = asyncio.create_task(httpx_request_with_retry(
                client, "GET", "http://offline.test/blocked",
                semaphore=semaphore, attempt_callback=attempts.append,
            ))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            await client.aclose()
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["outcome"], "cancelled")
        self.assertEqual(attempts[0]["cancelled_phase"], "semaphore_wait")
        self.assertFalse(attempts[0]["retry_scheduled"])
        self.assertGreaterEqual(attempts[0]["semaphore_wait_seconds"], 0)
        self.assertEqual(attempts[0]["request_duration_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
