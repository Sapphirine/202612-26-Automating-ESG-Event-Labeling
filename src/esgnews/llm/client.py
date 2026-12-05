"""Client for the running LLM service (llama-server, OpenAI-compatible chat API)."""
import json
import urllib.request

from .config import MODEL, REQUEST, SERVER

URL = f"http://{SERVER.host}:{SERVER.port}"


def health() -> bool:
    """True if the service is up and the model is loaded."""
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def chat_raw(messages: list[dict], **options) -> dict:
    """The service's full answer (OpenAI chat completion, with the token counts and timings) to a chat, a list of {"role", "content"};
    options override the sampling settings of [request] and may add others, such as cache_prompt."""
    rq = REQUEST
    body = {"model": MODEL.alias, "messages": messages, "stream": False,
            **rq.model_dump(include={"temperature", "top_p", "top_k", "presence_penalty", "max_tokens"}), **options}
    req = urllib.request.Request(f"{URL}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=rq.timeout) as r:
        return json.load(r)


def chat(messages: list[dict], **options) -> str:
    """The model's answer to a chat; options as in chat_raw."""
    return chat_raw(messages, **options)["choices"][0]["message"]["content"]
