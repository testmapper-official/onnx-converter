import json, os, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "nvidia/nemotron-nano-9b-v2:free")

LOG_DIR = Path("logs"); LOG_DIR.mkdir(exist_ok=True)
TRACE_PATH = LOG_DIR / "agent_trace.jsonl"
TRANSCRIPT_PATH = LOG_DIR / "agent_transcript.md"

_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def chat(messages, model=None, temperature=0.2, max_tokens=2048):
    model = model or DEFAULT_MODEL
    t0 = time.time()
    resp = _client.chat.completions.create(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    msg = resp.choices[0].message
    extras = msg.model_extra or {}
    reasoning = (
        getattr(msg, "reasoning_content", None)
        or getattr(msg, "reasoning", None)
        or extras.get("reasoning_content")
        or extras.get("reasoning")
        or ""
    )
    usage = resp.usage.model_dump() if resp.usage else {}
    meta = {"model": model,
            "latency_s": round(time.time() - t0, 2),
            "usage": usage}
    return (msg.content or ""), reasoning, meta


def log_step(step: int, kind: str, payload: dict):
    with TRACE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(
            {"ts": time.time(), "step": step, "kind": kind, **payload},
            ensure_ascii=False,
        ) + "\n")


def append_transcript(md: str):
    with TRANSCRIPT_PATH.open("a", encoding="utf-8") as f:
        f.write(md + "\n")