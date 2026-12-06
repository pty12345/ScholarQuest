"""GPT-only prompt isolation and evidence-rendering regression checks."""
import asyncio
from copy import deepcopy
import logging
import os
import unittest
from unittest.mock import patch

import paper_agent
import run_eval_100
from gpt_prompt_agent import GPTPromptAgent, load_prompt, prompt_identity, tool_schemas


class TestGPTPromptAgent(unittest.IsolatedAsyncioTestCase):
    def agent(self):
        return GPTPromptAgent(logging.getLogger("offline-gpt-test"), model_name="gpt-5.6-sol",
                              api_key="offline", paper_search_api_key="offline",
                              api_base="http://127.0.0.1:8998/v1", paper_search_base_url="http://127.0.0.1:4000")

    def test_other_models_rejected_before_clients_created(self):
        for model in ("gemini-3.1-pro-preview", "qwen3.8-max", "Qwen3-4b-instruct", "deepseek-v4-pro"):
            with self.subTest(model=model), patch("paper_agent.PaperSearchV2Client") as client:
                with self.assertRaisesRegex(ValueError, "restricted"):
                    GPTPromptAgent(logging.getLogger("test"), model_name=model)
                client.assert_not_called()

    def test_prompt_content_identity_is_required(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_PROMPT_FORMAT": "gpt_keyword_v1:wrong"}):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.agent()

    def test_shared_tools_are_not_mutated(self):
        original = deepcopy(paper_agent.PAPERSEARCH_V2_TOOL_SCHEMAS)
        tools = tool_schemas(load_prompt("gpt_keyword_v1")[0])
        self.assertNotEqual(tools, original)
        tools[0]["function"]["parameters"]["properties"]["query"]["description"] = "changed"
        self.assertEqual(paper_agent.PAPERSEARCH_V2_TOOL_SCHEMAS, original)

    def test_retrieval_selector_and_generic_entrypoint_unchanged(self):
        for method in ("search", "expand", "get_relevance_score", "run", "_execute_tool_calls"):
            self.assertIs(getattr(GPTPromptAgent, method), getattr(paper_agent.PaperSearchV2Agent, method))
        self.assertIs(paper_agent.PaperSearchAgent, paper_agent.PaperSearchV2Agent)
        from pathlib import Path
        commands = run_eval_100.build_commands(Path("input"), Path("output"))
        self.assertTrue(commands["agent"][1].endswith("/run_paper_agent.py"))

    async def test_prompt_preserves_question_and_reports_new_not_raw_counts(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_PROMPT_FORMAT": prompt_identity("gpt_keyword_v1"),
                                    "PAPER_AGENT_V2_TOOL_PARSER": "native", "PAPER_AGENT_V2_TOOL_PARSE_RETRIES": "0"}):
            agent = self.agent()
            try:
                question = "Find topic X papers excluding method Y."
                agent.history_actions = [("search", "topic X"), ("search", "X variant")]
                agent.history_search_queries = {"topic X": 4, "X variant": 0}
                with patch("gpt_prompt_agent.request_planner_turn", return_value=(object(), [], 0, "native")) as call:
                    agent._get_next_turn_message(question)
                    payload = call.call_args.kwargs
                self.assertIn(question, payload["user_prompt"])
                self.assertIn("topic X -> new_candidates=4", payload["user_prompt"])
                self.assertIn("X variant -> new_candidates=0", payload["user_prompt"])
                self.assertNotIn("raw_hits=", payload["user_prompt"])
                self.assertNotIn("<tool_call>", payload["user_prompt"])
                self.assertEqual(payload["model_name"], "gpt-5.6-sol")
                self.assertEqual(agent.history_search_queries["topic X"], 4)
            finally:
                await agent.close()

    async def test_shared_runner_keywords_are_forwarded(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_PROMPT_FORMAT": prompt_identity("gpt_keyword_v1"),
                                    "PAPER_AGENT_V2_TOOL_PARSER": "native", "PAPER_AGENT_V2_TOOL_PARSE_RETRIES": "0"}):
            agent = self.agent()
            try:
                selected_tools = agent.tool_schemas[:1]
                retry_policy = {"max_retries": 0, "retryable_reasons": [], "backoff_seconds": []}
                with patch("gpt_prompt_agent.request_planner_turn", return_value=(object(), [object()], 0, "native")) as call:
                    agent._get_next_turn_message(
                        "Find relevant papers", paper_context=None, planner_state=None,
                        tool_schemas=selected_tools, tool_choice="required",
                        required_tool_name="search", no_tool_contract_retries=0,
                        provider_retry_policy=retry_policy,
                    )
                self.assertIs(call.call_args.kwargs["tools"], selected_tools)
                self.assertEqual(call.call_args.kwargs["tool_choice"], "required")
                self.assertIs(call.call_args.kwargs["provider_retry_policy"], retry_policy)
            finally:
                await agent.close()


if __name__ == "__main__":
    unittest.main()
