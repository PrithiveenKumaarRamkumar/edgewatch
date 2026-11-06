"""Common VLM result type."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class VLMResult:
    text: str
    model: str
    total_ms: float
    ttft_ms: float | None = None          # client-side time to first token (streaming backends)
    prompt_tokens: int | None = None      # includes image tokens
    prompt_ms: float | None = None        # server-side prefill (image encoding + prompt)
    completion_tokens: int | None = None
    gen_ms: float | None = None
    gen_tok_s: float | None = None
    n_images: int = 0
    error: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    def to_dict(self, keep_raw: bool = False) -> dict:
        d = asdict(self)
        if not keep_raw:
            d.pop("raw", None)
        return d
