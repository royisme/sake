"""Tests for leaf secret redaction in ``sake.redact``."""

from __future__ import annotations

from pathlib import Path

import sake.redact as redact_mod
from sake.redact import REDACTED, redact_secrets, redact_text


def test_redact_text_covers_cloud_and_api_tokens() -> None:
    aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
    gh_classic = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    gh_pat = "github_pat_" + "11ABCDEFG0123456789xyz"
    slack_tok = "xoxb-" + "1234567890-abcdef"
    google_key = "AIza" + "SyDaB1c2D3e4F5g6H7i8J9k0L1m2N3o4P5q"
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123_def-456"
    sk_key = "sk-" + "proj1234567890abcdef"
    pem_block = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAnFakeKeyBody12345\n"
        "-----END RSA PRIVATE KEY-----"
    )

    samples = [
        ("aws", f"aws={aws_key}", aws_key),
        ("gh", f"tok={gh_classic}", gh_classic),
        ("gh_pat", f"pat={gh_pat}", gh_pat),
        ("slack", f"slack={slack_tok}", slack_tok),
        ("google", f"g={google_key}", google_key),
        ("jwt", f"auth={jwt}", jwt),
        ("sk", f"openai={sk_key}", sk_key),
        ("pem", f"key:\n{pem_block}\nend", "MIIEowIBAAKCAQEAnFakeKeyBody12345"),
        ("bearer", "Authorization: Bearer my-secret-bearer-99", "my-secret-bearer-99"),
        ("x_api_key", "x-api-key: secret-header-val", "secret-header-val"),
        ("kv_api_key", "api_key=raw_val_123 model=gpt-4o", "raw_val_123"),
        ("kv_password", 'password="my-pass-word"', "my-pass-word"),
    ]
    for label, text, secret in samples:
        out = redact_text(text)
        assert secret not in out, f"{label} leaked secret"
        assert REDACTED in out, f"{label} missing replacement"


def test_redact_text_preserves_safe_identifiers() -> None:
    safe = "Run uv run pytest with model=claude-sonnet-4 and status=ok"
    assert redact_text(safe) == safe


def test_redact_secrets_handles_nested_structures() -> None:
    payload = {
        "Authorization": "Bearer abc123",
        "safe": "normal value",
        "nested": [
            {"password": "pw-value", "empty": ""},
            ("token=inline-tok", 42),
        ],
    }
    redacted = redact_secrets(payload)
    assert redacted["Authorization"] == REDACTED
    assert redacted["safe"] == "normal value"
    assert redacted["nested"][0]["password"] == REDACTED
    assert redacted["nested"][0]["empty"] == ""
    assert redacted["nested"][1][0] == f"token={REDACTED}"
    assert redacted["nested"][1][1] == 42


def test_redact_module_is_leaf_without_runtime_imports() -> None:
    source = Path(redact_mod.__file__).read_text(encoding="utf-8")
    assert "agent.runtime" not in source
    assert "agent.harness" not in source
    assert "sake." not in source
