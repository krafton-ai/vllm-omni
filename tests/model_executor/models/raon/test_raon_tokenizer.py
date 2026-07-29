"""Tests for Raon tokenizer alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vllm_omni.tokenizers.raon_tokenizer import ALL_SPECIAL_TOKENS, AUDIO_START, align_tokenizer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _PatchPathEnteredError(RuntimeError):
    pass


class _RecordingTokenizer:
    from_pretrained_calls = 0

    def __init__(
        self,
        mapping: dict[str, int],
        *,
        encode_overrides: dict[str, Any] | None = None,
        convert_overrides: dict[str, Any] | None = None,
        unk_token_id: int | None = 0,
    ) -> None:
        self.mapping = mapping
        self.encode_overrides = encode_overrides or {}
        self.convert_overrides = convert_overrides or {}
        self.unk_token_id = unk_token_id
        self.save_pretrained_calls = 0

    def encode(self, text: str, *, add_special_tokens: bool = False) -> Any:
        assert add_special_tokens is False
        if text in self.encode_overrides:
            return self.encode_overrides[text]
        return [self.mapping[text]]

    def convert_tokens_to_ids(self, text: str) -> Any:
        if text in self.convert_overrides:
            return self.convert_overrides[text]
        return self.mapping.get(text, self.unk_token_id)

    def save_pretrained(self, path: Path) -> None:
        self.save_pretrained_calls += 1
        raise _PatchPathEnteredError(path)

    @classmethod
    def from_pretrained(cls, path: Path) -> Any:
        cls.from_pretrained_calls += 1
        raise AssertionError(f"unexpected reload from {path}")


def _mapping(ids: tuple[int, ...]) -> dict[str, int]:
    return {token.text: token_id for token, token_id in zip(ALL_SPECIAL_TOKENS, ids, strict=True)}


def test_align_tokenizer_accepts_complete_live_mapping_without_save_or_reload() -> None:
    live_ids = (163691, 163702, 163704, *range(163840, 163847))
    tokenizer = _RecordingTokenizer(_mapping(live_ids))
    _RecordingTokenizer.from_pretrained_calls = 0

    aligned = align_tokenizer(tokenizer)

    assert aligned is tokenizer
    assert tokenizer.save_pretrained_calls == 0
    assert _RecordingTokenizer.from_pretrained_calls == 0
    for token, token_id in zip(ALL_SPECIAL_TOKENS, live_ids, strict=True):
        assert tokenizer.encode(token.text, add_special_tokens=False) == [token_id]
        assert tokenizer.convert_tokens_to_ids(token.text) == token_id


def test_align_tokenizer_accepts_legacy_exact_mapping_without_save_or_reload() -> None:
    legacy_ids = tuple(token.id for token in ALL_SPECIAL_TOKENS)
    tokenizer = _RecordingTokenizer(_mapping(legacy_ids))
    _RecordingTokenizer.from_pretrained_calls = 0

    aligned = align_tokenizer(tokenizer)

    assert aligned is tokenizer
    assert tokenizer.save_pretrained_calls == 0
    assert _RecordingTokenizer.from_pretrained_calls == 0


def test_align_tokenizer_accepts_unique_integer_encodes_without_converter() -> None:
    live_ids = (163691, 163702, 163704, *range(163840, 163847))
    tokenizer = _RecordingTokenizer(_mapping(live_ids))
    tokenizer.convert_tokens_to_ids = None
    _RecordingTokenizer.from_pretrained_calls = 0

    aligned = align_tokenizer(tokenizer)

    assert aligned is tokenizer
    assert tokenizer.save_pretrained_calls == 0
    assert _RecordingTokenizer.from_pretrained_calls == 0


@pytest.mark.parametrize(
    ("encode_overrides", "convert_overrides"),
    [
        ({AUDIO_START.text: [163840, 163841]}, {}),
        ({}, {AUDIO_START.text: 163841}),
        ({}, {AUDIO_START.text: 0}),
        ({}, {AUDIO_START.text: None}),
        ({AUDIO_START.text: [163841]}, {AUDIO_START.text: 163841}),
    ],
    ids=["multi-token", "lookup-disagrees", "lookup-is-unk", "lookup-is-missing", "duplicate-id"],
)
def test_align_tokenizer_keeps_patch_fallback_for_incoherent_mapping(
    encode_overrides: dict[str, list[int]],
    convert_overrides: dict[str, int | None],
) -> None:
    live_ids = (163691, 163702, 163704, *range(163840, 163847))
    tokenizer = _RecordingTokenizer(
        _mapping(live_ids),
        encode_overrides=encode_overrides,
        convert_overrides=convert_overrides,
    )

    with pytest.raises(_PatchPathEnteredError):
        align_tokenizer(tokenizer)

    assert tokenizer.save_pretrained_calls == 1


@pytest.mark.parametrize(
    ("encoded_value", "converted_value"),
    [
        (None, 163840),
        (163840, 163840),
        ("x", "x"),
        (b"x", 120),
        ({0: 163840}, 163840),
        (["163840"], "163840"),
        ([True], True),
        ([[163840]], [163840]),
    ],
    ids=[
        "none-result",
        "non-sized-result",
        "string-result",
        "bytes-result",
        "mapping-result",
        "string-singleton-id",
        "boolean-singleton-id",
        "list-singleton-id",
    ],
)
def test_align_tokenizer_uses_patch_fallback_for_malformed_encodes(
    encoded_value: Any,
    converted_value: Any,
) -> None:
    live_ids = (163691, 163702, 163704, *range(163840, 163847))
    tokenizer = _RecordingTokenizer(
        _mapping(live_ids),
        encode_overrides={AUDIO_START.text: encoded_value},
        convert_overrides={AUDIO_START.text: converted_value},
    )

    with pytest.raises(_PatchPathEnteredError):
        align_tokenizer(tokenizer)

    assert tokenizer.save_pretrained_calls == 1


@pytest.mark.parametrize(
    "converted_value",
    [True, "163840", [163840]],
    ids=["boolean", "string", "list"],
)
def test_align_tokenizer_uses_patch_fallback_for_malformed_converted_ids(converted_value: Any) -> None:
    live_ids = (163691, 163702, 163704, *range(163840, 163847))
    if converted_value is True:
        live_ids = (*live_ids[:3], 1, *live_ids[4:])
    tokenizer = _RecordingTokenizer(
        _mapping(live_ids),
        convert_overrides={AUDIO_START.text: converted_value},
    )

    with pytest.raises(_PatchPathEnteredError):
        align_tokenizer(tokenizer)

    assert tokenizer.save_pretrained_calls == 1
