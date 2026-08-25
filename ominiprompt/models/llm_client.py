import os
from openai import OpenAI


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
    kwargs = {"api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def require_path(env_name: str) -> str:
    path = os.getenv(env_name)
    if not path:
        raise ValueError(
            f"{env_name} is not set. Point it to the local model weights in .env."
        )
    return path


get_openai_client = get_openai_client
require_path = require_path
