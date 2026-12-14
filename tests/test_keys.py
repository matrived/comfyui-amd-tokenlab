from amd_tokenlab import keys
from conftest import FAKE_KEY


def test_env_var_wins_over_file(tmp_path):
    path = tmp_path / keys.KEY_FILE_NAME
    path.write_text("file-key\n")
    resolved = keys.resolve_api_key({"AMD_TOKENLAB_API_KEY": f"  {FAKE_KEY} "}, key_file=str(path))
    assert resolved.key == FAKE_KEY
    assert "environment" in resolved.source
    assert FAKE_KEY not in resolved.source


def test_key_file_used_when_env_missing(tmp_path):
    path = tmp_path / keys.KEY_FILE_NAME
    path.write_text("# AMD Token Lab key\n\n  file-key-123  \nsecond-line\n", encoding="utf-8")
    resolved = keys.resolve_api_key({}, key_file=str(path))
    assert resolved.key == "file-key-123"
    assert str(path) in resolved.source
    assert "file-key-123" not in resolved.source


def test_key_file_with_bom_quotes_and_bearer(tmp_path):
    path = tmp_path / "k.txt"
    path.write_bytes('﻿"Bearer abc123"\n'.encode("utf-8"))
    assert keys.resolve_api_key({}, key_file=str(path)).key == "abc123"


def test_blank_env_falls_through(tmp_path):
    path = tmp_path / "k.txt"
    path.write_text("from-file")
    assert keys.resolve_api_key({"AMD_TOKENLAB_API_KEY": "   "}, key_file=str(path)).key == "from-file"


def test_missing_everything(tmp_path):
    resolved = keys.resolve_api_key({}, key_file=str(tmp_path / "absent.txt"))
    assert not resolved
    assert resolved.key is None


def test_directory_instead_of_file(tmp_path):
    assert keys.resolve_api_key({}, key_file=str(tmp_path)).key is None


def test_missing_key_message_is_helpful():
    msg = keys.missing_key_message()
    assert "AMD_TOKENLAB_API_KEY" in msg
    assert "https://notebooks.amd.com/tokenlab" in msg
    assert keys.KEY_FILE_NAME in msg
    assert "workflow" in msg


def test_default_key_file_uses_comfy_user_directory(comfy_user_dir):
    assert keys.default_key_file() == str(comfy_user_dir / keys.KEY_FILE_NAME)
    assert keys.resolve_api_key({}).key is None
    (comfy_user_dir / keys.KEY_FILE_NAME).write_text("k-from-user-dir\n")
    resolved = keys.resolve_api_key({})
    assert resolved.key == "k-from-user-dir"
    assert "key file" in resolved.source


def test_key_file_not_inside_served_user_folder(comfy_user_dir):
    # ComfyUI serves user/<user-id>/... over /userdata; the key file sits directly in user/.
    import os

    assert os.path.dirname(keys.default_key_file()) == str(comfy_user_dir)


def test_plausible_key():
    assert keys.is_plausible_key("abc-123_XYZ")
    assert not keys.is_plausible_key("has space")
    assert not keys.is_plausible_key("")
