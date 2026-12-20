"""
claude_api_helper.py
=====================
Shared Anthropic-API call wrapper for the Claude-based re-run of the three LLM experiments
(plan_step54/55/56). Mirrors the calling conventions already used for the Ollama-based scripts
(plan_step41/47/48): temperature 0, per-call timeout, retries, and a single place to change the
model-name mapping.

Model name mapping (per Anthropic's current public model strings):
  haiku     -> claude-haiku-5-5
  sonnet5   -> claude-sonnet-5
You can always override with the literal API model string via --model.

Requires ANTHROPIC_API_KEY to be set in the environment (the anthropic SDK reads it automatically).
"""
import os
import sys
import time

try:
    import anthropic
except ImportError:
    print("ABORT: `anthropic` package not installed. Run: pip install --break-system-packages anthropic")
    sys.exit(1)

MODEL_ALIASES = {
    "haiku": "claude-haiku-5-5",
    "sonnet5": "claude-sonnet-5",
    "sonnet": "claude-sonnet-5",
}

_client = None


def resolve_model(name):
    return MODEL_ALIASES.get(name, name)


_KEY_FILE = os.path.expanduser("~/.anthropic_api_key")


def _load_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    if os.path.exists(_KEY_FILE):
        with open(_KEY_FILE) as f:
            return f.read().strip()
    return None


# Does this SDK build's Messages.create() accept `temperature`? Consumer (sk-ant-usr-...) tokens are
# served by a build whose signature has no `temperature` param (checked once via inspect, not by a
# brittle key-prefix guess) -- passing it raises TypeError before any request is sent.
import inspect as _inspect
_CREATE_PARAMS = set(_inspect.signature(anthropic.resources.messages.Messages.create).parameters)
_SUPPORTS_TEMPERATURE = "temperature" in _CREATE_PARAMS


def get_client():
    global _client
    if _client is None:
        api_key = _load_api_key()
        if not api_key:
            print(f"ABORT: ANTHROPIC_API_KEY is not set and no key file found at {_KEY_FILE}.")
            sys.exit(2)
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


_SUPPORTS_THINKING = "thinking" in _CREATE_PARAMS


def call_claude(model, prompt, max_tokens=2048, temperature=0.0, timeout=120, retries=3,
                 system=None, disable_thinking=True):
    """Single-turn text completion. Returns the text of the first text block, or 'ERROR:<msg>'.

    disable_thinking=True (default) is important for this SDK build: by default it runs extended
    thinking, and a ThinkingBlock consumes the whole `max_tokens` budget before any TextBlock is
    emitted, which for short answers (a score 0-100, 'A'/'B') silently returns an EMPTY response
    (stop_reason='max_tokens', no text content at all) -- confirmed directly against this endpoint.
    """
    client = get_client()
    model = resolve_model(model)
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if _SUPPORTS_TEMPERATURE:
        kwargs["temperature"] = temperature
    if _SUPPORTS_THINKING and disable_thinking:
        kwargs["thinking"] = {"type": "disabled"}
    if system:
        kwargs["system"] = system
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = client.messages.create(timeout=timeout, **kwargs)
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            return text
        except anthropic.RateLimitError as e:
            last_err = e
            time.sleep(min(30, 2 ** attempt * 5))
        except anthropic.APIStatusError as e:
            last_err = e
            # 5xx is worth retrying; 4xx (bad request) is not
            if 500 <= getattr(e, "status_code", 0) < 600:
                time.sleep(2 ** attempt)
                continue
            return f"ERROR:{e}"
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    return f"ERROR:{last_err}"


def warmup_check(model):
    resp = call_claude(model, "Say OK.", max_tokens=8)
    return resp
