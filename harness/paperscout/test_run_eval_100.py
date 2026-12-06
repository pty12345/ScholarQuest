"""Offline wrapper tests; never start real SSH, models, or a full evaluation."""
import json
import logging
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import run_eval_100

from run_eval_100 import RunMonitor, build_commands, execute_pipeline, output_lock, start_tunnel, validate_input


class TestFull100Launcher(unittest.TestCase):
    def test_verified_subset_uses_its_own_denominator_and_monitor_total(self):
        rows = [{"question": "query", "answer_arxiv_id": ["2401.00001"], "query_id": f"q{i}"} for i in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, output = root / "remainder.jsonl", root / "results"

            def runner(command, logger):
                if Path(command[1]).name == "evaluation.py":
                    (output / "metrics.json").write_text(json.dumps({
                        "complete": True, "metric_denominator": 2, "completed_queries": 2, "top_k": {}}))
                return 0

            with patch.object(run_eval_100, "stream_command", side_effect=runner), patch.object(
                    run_eval_100, "RunMonitor") as monitor:
                code = run_eval_100.main(["--output", str(output), "--no-tunnel"],
                    dataset_override=dataset, input_validator=lambda dataset, output: rows)
            self.assertEqual(code, 0)
            self.assertEqual(monitor.call_args.kwargs["expected_queries"], 2)
            self.assertEqual(json.loads((output / "run_summary.json").read_text())["query_count"], 2)

    def test_tunnel_background_output_does_not_block_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "fake_tunnel.sh"
            script.write_text("#!/usr/bin/env bash\nsleep 1 &\necho tunnel-ready\n")
            tunnel_log = Path(directory) / "runtime" / "ssh.log"
            real_run = subprocess.run
            def bounded_run(*args, **kwargs):
                self.assertNotIn("capture_output", kwargs)
                self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
                self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                # If someone restores PIPE capture, the inherited background
                # descriptors will make this short launcher test time out.
                kwargs["timeout"] = 0.5
                return real_run(*args, **kwargs)
            with patch("run_eval_100.TUNNEL_SCRIPT", script), \
                 patch("run_eval_100.TUNNEL_LOG", tunnel_log), \
                 patch("run_eval_100.subprocess.run", side_effect=bounded_run):
                start_tunnel(logging.getLogger("test-full100"))
            self.assertIn("tunnel-ready", tunnel_log.read_text())

    def test_tunnel_failure_preserves_ssh_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "fake_tunnel.sh"
            script.write_text("#!/usr/bin/env bash\necho 'SSH authentication failed' >&2\nexit 255\n")
            tunnel_log = Path(directory) / "ssh.log"
            with patch("run_eval_100.TUNNEL_SCRIPT", script), patch("run_eval_100.TUNNEL_LOG", tunnel_log):
                with self.assertRaisesRegex(RuntimeError, "SSH authentication failed"):
                    start_tunnel(logging.getLogger("test-full100"))
            self.assertIn("SSH authentication failed", tunnel_log.read_text())

    def test_tunnel_timeout_preserves_partial_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            tunnel_log = Path(directory) / "ssh.log"
            def timed_out(*args, **kwargs):
                kwargs["stdout"].write("Jump host did not respond\n")
                kwargs["stdout"].flush()
                raise subprocess.TimeoutExpired(args[0], 35)
            with patch("run_eval_100.TUNNEL_LOG", tunnel_log), \
                 patch("run_eval_100.subprocess.run", side_effect=timed_out):
                with self.assertRaisesRegex(RuntimeError, "Jump host did not respond"):
                    start_tunnel(logging.getLogger("test-full100"))

    def test_commands_bind_same_dataset_and_full_limits(self):
        dataset, output = Path("/tmp/中文 path/data.jsonl"), Path("/tmp/中文 path/results")
        commands = build_commands(dataset, output, python="python")
        for command in commands.values():
            self.assertEqual(command[command.index("--dataset") + 1], str(dataset))
            self.assertNotIn("--limit", command)
        agent = commands["agent"]
        for option, expected in [("--max-steps", "15"), ("--max-parallel-calls", "5"),
                                 ("--query-timeout", "900"), ("--retry-rounds", "2")]:
            self.assertEqual(agent[agent.index(option) + 1], expected)
        evaluation = commands["evaluation"]
        self.assertEqual(evaluation[evaluation.index("--save-dir") + 1], str(output / "details"))

    def test_failed_agent_still_evaluates_all_results(self):
        runner = Mock(side_effect=[0, 1, 1])
        codes = execute_pipeline({"preflight": ["check"], "agent": ["run"], "evaluation": ["eval"]},
                                 runner, logging.getLogger("test-full100"))
        self.assertEqual(runner.call_count, 3)
        self.assertEqual(codes, {"preflight": 0, "agent": 1, "evaluation": 1})

    def test_failed_preflight_never_launches_agent(self):
        runner = Mock(return_value=1)
        codes = execute_pipeline({"preflight": ["check"], "agent": ["run"], "evaluation": ["eval"]},
                                 runner, logging.getLogger("test-full100"))
        self.assertEqual(runner.call_count, 1)
        self.assertIsNone(codes["agent"])

    def test_only_exactly_100_queries_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.jsonl"
            output = Path(directory) / "results"
            for count in [1, 100, 1111]:
                dataset.write_text("\n".join(json.dumps({"query_id": f"q{i}", "question": "query",
                                                         "answer_arxiv_id": ["2401.00001"]}) for i in range(count)))
                if count == 100:
                    self.assertEqual(len(validate_input(dataset, output)), 100)
                else:
                    with self.assertRaises(ValueError):
                        validate_input(dataset, output)
            self.assertFalse(output.exists())

    def test_lock_prevents_parallel_run_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            with output_lock(output):
                with self.assertRaises(RuntimeError):
                    with output_lock(output):
                        pass
            with output_lock(output):
                pass

    def test_monitor_can_close_before_start_or_while_waiting(self):
        monitor = RunMonitor(Path("/tmp/unused"), logging.getLogger("test-full100"), manage_tunnel=False)
        monitor.close()
        monitor = RunMonitor(Path("/tmp/unused"), logging.getLogger("test-full100"), manage_tunnel=False)
        monitor.start()
        monitor.close()
        self.assertFalse(monitor.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
