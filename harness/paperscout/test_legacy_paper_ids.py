"""Regression tests for the deployed API's old-arXiv-ID path incompatibility."""
import logging
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from paper_agent import PaperSearchAgent
from utils import Paper, PaperSearchV2Client


LEGACY_IDS = [
    "quant-ph/9601029", "cs/0701184", "cs/0612109", "gr-qc/0602067",
    "cs/0408016", "quant-ph/9605043", "cs/0701193", "quant-ph/0412143",
]


def response(url, payload, status=200):
    return httpx.Response(status, json=payload, request=httpx.Request("GET", "http://testserver" + url))


class TestLegacyClient(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = PaperSearchV2Client(base_url="http://testserver")

    async def asyncTearDown(self):
        await self.client.close()

    async def test_all_eight_failed_ids_resolve_for_all_three_endpoints(self):
        for index, old_id in enumerate(LEGACY_IDS):
            with self.subTest(old_id=old_id):
                raw_id = f"{index + 1:040x}"
                record = {"paperId": raw_id, "externalIds": {"ArXiv": old_id},
                          "title": "Legacy paper", "abstract": "Abstract", "year": 1996}
                replies = [response("/paper/search", {"data": [record]}),
                           response("/paper/" + raw_id, record),
                           response("/paper/" + raw_id + "/citations", {"data": []}),
                           response("/paper/" + raw_id + "/references", {"data": []})]
                with patch("utils.utils.httpx_request_with_retry", new=AsyncMock(side_effect=replies)) as request:
                    papers = await self.client.search("test", limit=1)
                    detail = await self.client.get_paper(old_id + "v2")
                    self.assertEqual(await self.client.get_citations(old_id, limit=30), [])
                    self.assertEqual(await self.client.get_references(old_id, limit=-1), [])
                self.assertEqual(papers[0].paper_id, old_id)
                self.assertEqual(detail.arxiv_id, old_id)
                self.assertEqual(papers[0].api_request_id, raw_id)
                urls = [call.args[2] for call in request.await_args_list]
                self.assertEqual(urls, ["/paper/search", "/paper/" + raw_id,
                                        "/paper/" + raw_id + "/citations", "/paper/" + raw_id + "/references"])
                self.assertEqual(request.await_args_list[2].kwargs["params"]["limit"], 30)
                self.assertEqual(request.await_args_list[3].kwargs["params"]["limit"], 99)

    async def test_new_style_routes_remain_unchanged_even_with_internal_id(self):
        paper = self.client._record_to_paper({"paperId": "raw-id", "externalIds": {"ArXiv": "2401.00001"}, "title": "Modern"})
        self.assertEqual(paper.api_request_id, "2401.00001")
        self.assertEqual(self.client._paper_endpoint(paper.paper_id), "/paper/2401.00001")

    async def test_unknown_legacy_id_fails_clearly_without_network_or_false_not_found(self):
        with patch("utils.utils.httpx_request_with_retry", new=AsyncMock()) as request:
            for method in [self.client.get_paper, self.client.get_citations, self.client.get_references]:
                with self.assertRaisesRegex(ValueError, "requires a raw_paper_id"):
                    await method("quant-ph/9601029")
        request.assert_not_awaited()

    async def test_internal_id_is_encoded_as_single_path_segment(self):
        self.assertEqual(self.client._paper_endpoint("internal?x#y"), "/paper/internal%3Fx%23y")

    async def test_http_failures_are_not_masked_by_alias_resolution(self):
        paper = self.client._record_to_paper({"paperId": "raw-id", "externalIds": {"ArXiv": "quant-ph/9601029"}, "title": "Legacy"})
        for status in [404, 503]:
            with self.subTest(status=status), patch("utils.utils.httpx_request_with_retry", new=AsyncMock(
                return_value=response("/paper/raw-id/citations", {"detail": "failure"}, status))):
                with self.assertRaises(httpx.HTTPStatusError):
                    await self.client.get_citations(paper.paper_id)


class TestLegacyAgent(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.agent = PaperSearchAgent(logging.getLogger("test-legacy-agent"), paper_from_month=None, paper_to_month="2026-04")
        self.agent.user_query = "quantum error correction"
        self.root = Paper(paper_id="quant-ph/9601029", arxiv_id="quant-ph/9601029", raw_paper_id="root-internal",
                          title="Legacy root", abstract="Abstract", year=1996)
        self.agent.paper_pool.add_paper(self.root, "search", "test", 0.99)
        self.agent.ordered_paper_ids.append(self.root.paper_id)

    async def asyncTearDown(self):
        await self.agent.close()

    async def test_expansion_and_abstract_hydration_use_internal_ids_without_changing_gold_ids(self):
        child = Paper(paper_id="quant-ph/9605043", arxiv_id="quant-ph/9605043", raw_paper_id="child-internal",
                      title="Legacy child", abstract="", year=1996)
        hydrated = child.model_copy(update={"abstract": "Hydrated abstract"})
        self.agent.client.get_citations = AsyncMock(return_value=[child])
        self.agent.client.get_references = AsyncMock(return_value=[])
        self.agent.client.get_paper = AsyncMock(return_value=hydrated)
        self.agent.get_relevance_score = AsyncMock(return_value=0.9)
        await self.agent.expand(self.root.paper_id)
        self.agent.client.get_citations.assert_awaited_once_with("root-internal", limit=30)
        self.agent.client.get_references.assert_awaited_once_with("root-internal", limit=-1)
        self.agent.client.get_paper.assert_awaited_once_with("child-internal")
        saved = self.agent._build_save_items()
        self.assertEqual(set(saved["details"]), {self.root.paper_id, child.paper_id})
        self.assertEqual(saved["details"][child.paper_id]["arxiv_id"], child.arxiv_id)
        self.assertEqual(saved["details"][child.paper_id]["raw_paper_id"], "child-internal")
        self.assertEqual(self.agent.ordered_paper_ids, [self.root.paper_id, child.paper_id])
        self.assertIn(self.root.paper_id, saved["details"][child.paper_id]["origin"])

    async def test_expansion_failure_still_raises_and_resets_flag(self):
        self.agent.client.get_citations = AsyncMock(side_effect=RuntimeError("offline failure"))
        self.agent.client.get_references = AsyncMock(return_value=[])
        with self.assertRaisesRegex(RuntimeError, "Expansion request failed"):
            await self.agent.expand(self.root.paper_id)
        self.assertFalse(self.agent.paper_pool.get_paper(self.root.paper_id).expand)

    async def test_detail_without_external_ids_retains_known_arxiv_identity(self):
        child = Paper(paper_id="quant-ph/9605043", arxiv_id="quant-ph/9605043", raw_paper_id="child-internal",
                      title="Legacy child", abstract="", year=1996)
        detail = Paper(paper_id="child-internal", raw_paper_id="child-internal",
                       title=child.title, abstract="Hydrated abstract", year=1996)
        self.agent.client.get_citations = AsyncMock(return_value=[child])
        self.agent.client.get_references = AsyncMock(return_value=[])
        self.agent.client.get_paper = AsyncMock(return_value=detail)
        self.agent.get_relevance_score = AsyncMock(return_value=0.9)
        await self.agent.expand(self.root.paper_id)
        self.assertTrue(self.agent.paper_pool.has_paper(child.arxiv_id))
        self.assertFalse(self.agent.paper_pool.has_paper("child-internal"))
        saved = self.agent._build_save_items()["details"][child.arxiv_id]
        self.assertEqual(saved["arxiv_id"], child.arxiv_id)
        self.assertEqual(saved["raw_paper_id"], "child-internal")


if __name__ == "__main__":
    unittest.main()
