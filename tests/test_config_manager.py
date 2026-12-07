import json

import pytest

from config_manager import DEFAULT_VOICE_ID, ConfigManager


@pytest.fixture
def cfg_path(tmp_path):
    return tmp_path / "config.json"


def test_creates_default_file(cfg_path):
    cm = ConfigManager(cfg_path)
    assert cfg_path.exists()
    assert cm.config.max_chars == 180
    assert cm.config.cache_max_chars == 50
    assert cm.config.allow_tag_only is False
    assert cm.config.coalesce_delay == 1.2
    assert cm.config.model_id == "eleven_v4_turbo"
    assert cm.list_targets() == []


def test_targets_persist_as_strings(cfg_path):
    cm = ConfigManager(cfg_path)
    assert cm.add_target(1234567890123456789, voice_id="v1", voice_name="Anna")
    assert not cm.add_target("1234567890123456789")  # duplicate

    reloaded = ConfigManager(cfg_path)
    assert reloaded.is_target(1234567890123456789)
    assert reloaded.is_target("1234567890123456789")
    assert reloaded.voice_for("1234567890123456789") == "v1"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["targets"] == ["1234567890123456789"]


def test_remove_target_keeps_preferences(cfg_path):
    cm = ConfigManager(cfg_path)
    cm.add_target("1", voice_id="v1")
    assert cm.remove_target("1")
    assert not cm.remove_target("1")
    assert not cm.is_target("1")
    assert cm.voice_for("1") == "v1"


def test_voice_for_falls_back_to_default(cfg_path):
    cm = ConfigManager(cfg_path)
    assert cm.voice_for("42") == DEFAULT_VOICE_ID


def test_set_emotion_normalizes_and_clears(cfg_path):
    cm = ConfigManager(cfg_path)
    assert cm.set_emotion("1", "Cheerful") == "[cheerful]"
    assert ConfigManager(cfg_path).get_user("1").emotion == "[cheerful]"

    assert cm.set_emotion("1", "none") is None
    # Empty settings entries are pruned from the file.
    assert "1" not in json.loads(cfg_path.read_text(encoding="utf-8"))["users"]


def test_set_emotion_rejects_invalid(cfg_path):
    cm = ConfigManager(cfg_path)
    with pytest.raises(ValueError):
        cm.set_emotion("1", "<script>")


def test_get_user_returns_copy(cfg_path):
    cm = ConfigManager(cfg_path)
    cm.set_voice("1", "v1", "Anna")
    cm.get_user("1").voice_id = "mutated"
    assert cm.voice_for("1") == "v1"


def test_unknown_keys_ignored_and_missing_keys_defaulted(cfg_path):
    cfg_path.write_text(
        json.dumps({"targets": [5], "future_option": True, "users": {"5": {"emotion": "[sad]"}}}),
        encoding="utf-8",
    )
    cm = ConfigManager(cfg_path)
    assert cm.is_target("5")
    assert cm.get_user("5").emotion == "[sad]"
    assert cm.config.bridge_port == 8765


def test_corrupt_file_raises_clear_error(cfg_path):
    cfg_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Could not read config"):
        ConfigManager(cfg_path)


def test_no_temp_file_left_behind(cfg_path):
    cm = ConfigManager(cfg_path)
    cm.add_target("1")
    assert [p.name for p in cfg_path.parent.iterdir()] == ["config.json"]
