"""v0.2.0 Extensions: Multimodal vision token-savings estimator and editorial pacing classifier."""

from __future__ import annotations


def estimate_token_savings(duration_sec: float, sample_fps: float = 1.0, tokens_per_frame: int = 258) -> dict[str, float | int]:
    raw_frames = max(1, int(round(duration_sec * sample_fps)))
    raw_tokens = raw_frames * tokens_per_frame
    digest_tokens = tokens_per_frame + int(round(max(120, duration_sec * 4.5)))
    saved_pct = round(100.0 * max(0, raw_tokens - digest_tokens) / max(1, raw_tokens), 2)
    return {
        "raw_frame_count": raw_frames,
        "raw_vision_tokens": raw_tokens,
        "contact_sheet_digest_tokens": digest_tokens,
        "savings_percent": saved_pct,
    }


def classify_cut_pacing(cuts_per_minute: float) -> str:
    if cuts_per_minute >= 35.0:
        return "hyper-kinetic"
    if cuts_per_minute >= 18.0:
        return "fast-editorial"
    if cuts_per_minute >= 8.0:
        return "conversational"
    return "long-take"
