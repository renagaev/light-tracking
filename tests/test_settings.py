import json

from core.settings import Settings, load_settings, save_settings


def test_missing_file_gives_defaults(tmp_path):
    assert load_settings(tmp_path / "nope.json") == Settings()


def test_round_trip(tmp_path):
    path = tmp_path / "sub" / "settings.json"
    save_settings(Settings(beam_speed=1.75), path)
    assert load_settings(path).beam_speed == 1.75


def test_broken_or_foreign_content_is_ignored(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_settings(path) == Settings()

    path.write_text(json.dumps({"beam_speed": "fast", "unknown": 1}), encoding="utf-8")
    assert load_settings(path) == Settings()


def test_env_override(tmp_path, monkeypatch):
    path = tmp_path / "custom.json"
    monkeypatch.setenv("LIGHT_TRACKING_SETTINGS", str(path))
    save_settings(Settings(beam_speed=0.5))
    assert json.loads(path.read_text(encoding="utf-8"))["beam_speed"] == 0.5
    assert load_settings().beam_speed == 0.5
