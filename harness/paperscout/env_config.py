import os
from pathlib import Path


def load_project_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("Missing python-dotenv; install paperscout/requirements.txt into the active environment") from exc

    project_root = Path(__file__).resolve().parent
    explicit = os.getenv("PAPER_AGENT_V2_ENV_FILE")
    if explicit:
        env_path = Path(explicit).expanduser()
        if not env_path.is_absolute():
            env_path = project_root / env_path
        if not env_path.is_file():
            raise FileNotFoundError(f"Evaluation config does not exist: {env_path}")
        # Explicit process environment wins, then experiment config, then legacy defaults.
        load_dotenv(env_path, override=False)
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


load_project_env()
