from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_client: OpenAI | None = None

def _get_client() -> OpenAI:
    global _client 
    if _client is not None:
        return _client
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    missing = [
        name
        for name, val in (
            ("LLM_API_KEY", api_key),
            ("LLM_BASE_URL", base_url),
            ("LLM_MODEL", model),
        )
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"缺少 LLM 配置: {', '.join(missing)}。请检查 .env 文件。"
        )

    _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client

def chat(
        messages: list[dict[str,str]],
        temperature:float = 0.2,
        max_tokens:  int =1024,
        timeout: float=60,
) ->str:
    client =_get_client()
    model = os.getenv("LLM_MODEL", "").strip()
    resp: Any = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    if not resp.choices:
        raise RuntimeError("LLM 返回了空的 choices")
    content =resp.choices[0].message.content
    return (content or "").strip()