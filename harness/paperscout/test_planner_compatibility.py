"""Offline tests for opt-in third-party model compatibility."""
import os
import unittest
from unittest.mock import patch

from paper_agent import call_openai_chat


class TestThinkingCompatibility(unittest.TestCase):
    def invoke(self):
        return call_openai_chat("example", "system", "user", "offline-key", "http://127.0.0.1:8998/v1", tool_choice="required")

    def test_default_request_unchanged(self):
        environment = {k: v for k, v in os.environ.items() if k != "PAPER_AGENT_V2_ENABLE_THINKING"}
        with patch.dict(os.environ, environment, clear=True), patch("paper_agent.OpenAI") as factory:
            self.invoke()
            request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
            self.assertNotIn("extra_body", request)
            self.assertEqual(request["tool_choice"], "required")
            self.assertEqual(request["temperature"], 0.1)

    def test_explicit_thinking_boolean(self):
        for text, expected in (("false", False), ("true", True)):
            with self.subTest(text=text), patch.dict(os.environ, {"PAPER_AGENT_V2_ENABLE_THINKING": text}), patch("paper_agent.OpenAI") as factory:
                self.invoke()
                request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(request["extra_body"], {"enable_thinking": expected})
                self.assertEqual(request["tool_choice"], "required")

    def test_invalid_setting_rejected_before_request(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_ENABLE_THINKING": "invalid"}), patch("paper_agent.OpenAI") as factory:
            with self.assertRaises(ValueError):
                self.invoke()
            factory.assert_not_called()

    def test_mimo_documented_thinking_switch(self):
        for text, expected in (("false", "disabled"), ("true", "enabled")):
            with self.subTest(text=text), patch.dict(os.environ, {
                "PAPER_AGENT_V2_ENABLE_THINKING": text, "PAPER_AGENT_V2_THINKING_FORMAT": "mimo",
            }), patch("paper_agent.OpenAI") as factory:
                self.invoke()
                request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(request["extra_body"], {"thinking": {"type": expected}})
                self.assertEqual(request["tool_choice"], "required")

    def test_mimo_provider_default_still_omits_thinking(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_ENABLE_THINKING": "provider-default",
                                    "PAPER_AGENT_V2_THINKING_FORMAT": "mimo"}), patch("paper_agent.OpenAI") as factory:
            self.invoke()
            request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
            self.assertNotIn("extra_body", request)

    def test_deepseek_documented_thinking_switch(self):
        for text, expected in (("false", "disabled"), ("true", "enabled")):
            with self.subTest(text=text), patch.dict(os.environ, {
                "PAPER_AGENT_V2_ENABLE_THINKING": text, "PAPER_AGENT_V2_THINKING_FORMAT": "deepseek",
            }), patch("paper_agent.OpenAI") as factory:
                self.invoke()
                request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(request["extra_body"], {"thinking": {"type": expected}})
                self.assertEqual(request["tool_choice"], "required")

    def test_self_hosted_thinking_switch(self):
        for text, expected in (("false", False), ("true", True)):
            with self.subTest(text=text), patch.dict(os.environ, {
                "PAPER_AGENT_V2_ENABLE_THINKING": text,
                "PAPER_AGENT_V2_THINKING_FORMAT": "chat_template_kwargs",
            }), patch("paper_agent.OpenAI") as factory:
                self.invoke()
                request = factory.return_value.__enter__.return_value.chat.completions.create.call_args.kwargs
                self.assertEqual(request["extra_body"], {"chat_template_kwargs": {"enable_thinking": expected}})

    def test_invalid_thinking_format_rejected_before_request(self):
        with patch.dict(os.environ, {"PAPER_AGENT_V2_ENABLE_THINKING": "false",
                                    "PAPER_AGENT_V2_THINKING_FORMAT": "invalid"}), patch("paper_agent.OpenAI") as factory:
            with self.assertRaises(ValueError):
                self.invoke()
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
