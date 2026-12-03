"""YANTRIKDB_API_KEY vs YANTRIKDB_API_KEY_FILE precedence (auth.resolve_api_key)."""
from __future__ import annotations

import pytest

from yantrikdb_mcp.auth import ApiKeyConfigError, resolve_api_key


def test_neither_set_means_no_auth():
    assert resolve_api_key({}) is None
    assert resolve_api_key({"YANTRIKDB_API_KEY": "  "}) is None


def test_env_key_alone():
    assert resolve_api_key({"YANTRIKDB_API_KEY": "abc"}) == "abc"


def test_key_file_alone_is_stripped(tmp_path):
    f = tmp_path / "api-key"
    f.write_text("  secret-value \n")
    assert resolve_api_key({"YANTRIKDB_API_KEY_FILE": str(f)}) == "secret-value"


def test_both_equal_is_fine(tmp_path):
    f = tmp_path / "api-key"
    f.write_text("same\n")
    env = {"YANTRIKDB_API_KEY": "same", "YANTRIKDB_API_KEY_FILE": str(f)}
    assert resolve_api_key(env) == "same"


def test_both_different_refuses_without_echoing_either(tmp_path):
    f = tmp_path / "api-key"
    f.write_text("file-secret\n")
    env = {"YANTRIKDB_API_KEY": "env-secret", "YANTRIKDB_API_KEY_FILE": str(f)}
    with pytest.raises(ApiKeyConfigError) as exc:
        resolve_api_key(env)
    assert "differ" in str(exc.value)
    assert "file-secret" not in str(exc.value) and "env-secret" not in str(exc.value)


@pytest.mark.parametrize("content", [None, "", "  \n"])
def test_missing_or_empty_key_file_refuses(tmp_path, content):
    f = tmp_path / "api-key"
    if content is not None:
        f.write_text(content)
    with pytest.raises(ApiKeyConfigError):
        resolve_api_key({"YANTRIKDB_API_KEY_FILE": str(f)})
