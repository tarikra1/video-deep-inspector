from video_deep_inspector.v2_extensions import classify_cut_pacing, estimate_token_savings


def test_token_savings_and_pacing():
    est = estimate_token_savings(duration_sec=120.0, sample_fps=1.0)
    assert est["savings_percent"] > 95.0
    assert classify_cut_pacing(42.0) == "hyper-kinetic"
    assert classify_cut_pacing(12.0) == "conversational"
