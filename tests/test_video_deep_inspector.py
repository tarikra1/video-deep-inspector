import json
from video_deep_inspector import __version__
from video_deep_inspector.cli import main as cli_main


def test_cli_info_json(capsys):
    rc = cli_main(["--info-json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "video-deep-inspector"
    assert payload["version"] == __version__

from video_deep_inspector.inspector import fmt_short_ts, fmt_ts, is_url


def test_timestamp_formatting_and_url_detection():
    assert fmt_ts(65.25) == "01:05.250"
    assert fmt_short_ts(3661.0) == "01:01:01"
    assert is_url("https://www.youtube.com/watch?v=abc") is True
    assert is_url("./local_edit.mp4") is False
