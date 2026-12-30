"""The user's API key, model and spending limit. The key never leaves this module except to the SDK."""
import os

from copycat import runtime

FILE = "assistant.json"
# USD per million tokens: input, output, cache read. Cache writes cost 1.25x input.
MODELS = {
    "claude-opus-5-6": dict(label="Claude Opus 5.6", price=(4., 20., .2)),
    "claude-sonnet-5-6": dict(label="Claude Sonnet 5.6", price=(2., 10., .1)),
}
DEFAULT_MODEL = "claude-opus-5-6"
DEFAULT_BUDGET = 5.
BUDGET_RANGE = (.5, 100.)


def load():
    saved = runtime.read(FILE)
    key = saved.get("key") or os.environ.get("ANTHROPIC_API_KEY", "")
    model = saved.get("model")
    return dict(key=key, source="saved" if saved.get("key") else "environment" if key else None,
                model=model if model in MODELS else DEFAULT_MODEL,
                budget=saved.get("budget", DEFAULT_BUDGET))


def public():
    """What the browser may see. The key itself is reduced to its last four characters."""
    cfg = load()
    key = cfg.pop("key")
    return dict(cfg, configured=bool(key), hint=key[-4:] if len(key) > 12 else "",
                models={k: v["label"] for k, v in MODELS.items()}, budgetRange=BUDGET_RANGE)


def save(**changes):
    data = {**runtime.read(FILE), **{k: v for k, v in changes.items() if v is not None}}
    runtime.store(FILE, data)


def forget():
    data = runtime.read(FILE)
    data.pop("key", None)
    runtime.store(FILE, data)


def cost(usage, model):
    """Estimated USD for one response. A fallback model bills at its own rate, so assume the dearest."""
    spec = MODELS.get(model)
    price, output, cached = spec["price"] if spec else (5., 25., .5)
    return ((usage.input_tokens or 0)*price + (usage.output_tokens or 0)*output
            + (usage.cache_creation_input_tokens or 0)*price*1.25
            + (usage.cache_read_input_tokens or 0)*cached)/1e6
