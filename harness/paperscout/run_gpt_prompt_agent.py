"""Run the existing evaluation CLI with a process-local, GPT-only prompt adapter."""
import os
import runpy


if __name__ == "__main__":
    if os.getenv("PAPER_AGENT_V2_MODEL_NAME") != "gpt-5.6-sol":
        raise SystemExit("This entry point only supports gpt-5.6-sol")
    import paper_agent
    from gpt_prompt_agent import GPTPromptAgent
    original = paper_agent.PaperSearchAgent
    try:
        paper_agent.PaperSearchAgent = GPTPromptAgent
        runpy.run_module("run_paper_agent", run_name="__main__")
    finally:
        paper_agent.PaperSearchAgent = original
