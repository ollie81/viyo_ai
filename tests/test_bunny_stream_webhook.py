"""Security tests for Bunny Stream webhook signature verification."""

import hashlib
import hmac

import bunny_stream


def test_accepts_valid_v1_signature_over_exact_raw_body(monkeypatch):
    key = "test-read-only-library-key"
    body = b'{"VideoLibraryId":123,"VideoGuid":"abc","Status":3}'
    monkeypatch.setattr(bunny_stream, "BUNNY_STREAM_READ_ONLY_API_KEY", key)
    signature = hmac.new(key.encode(), body, hashlib.sha256).hexdigest()

    assert bunny_stream._verify_stream_webhook_signature(body, signature, "v1")


def test_rejects_wrong_signature(monkeypatch):
    monkeypatch.setattr(bunny_stream, "BUNNY_STREAM_READ_ONLY_API_KEY", "test-key")

    assert not bunny_stream._verify_stream_webhook_signature(b'{"Status":3}', "0" * 64, "v1")


def test_rejects_unknown_signature_version(monkeypatch):
    key = "test-key"
    body = b'{"Status":3}'
    monkeypatch.setattr(bunny_stream, "BUNNY_STREAM_READ_ONLY_API_KEY", key)
    signature = hmac.new(key.encode(), body, hashlib.sha256).hexdigest()

    assert not bunny_stream._verify_stream_webhook_signature(body, signature, "v2")


def test_webhook_persistence_failure_is_retryable(monkeypatch):
    monkeypatch.setattr(bunny_stream, "supabase_admin", None)

    try:
        bunny_stream._self_heal_post_media_url(
            "video-id", 4, "https://cdn.example/video.mp4", raise_on_error=True
        )
    except bunny_stream.BunnyError as exc:
        assert "service-role client" in str(exc)
    else:
        raise AssertionError("Webhook must not acknowledge an event without database persistence")


def test_polling_self_heal_remains_best_effort(monkeypatch):
    monkeypatch.setattr(bunny_stream, "supabase_admin", None)

    # Existing polling behaviour must remain non-fatal when Supabase is unavailable.
    bunny_stream._self_heal_post_media_url(
        "video-id", 4, "https://cdn.example/video.mp4"
    )
