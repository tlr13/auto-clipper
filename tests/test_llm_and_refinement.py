"""Unit tests for Multi-Provider LLM client and 2-Pass AI Refinement (Rank + Boundary Polish)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from auto_clipper.analyze import global_rank_clips, polish_clip_boundaries
from auto_clipper.config import Settings
from auto_clipper.llm import generate_structured_json, strip_json_fences
from auto_clipper.models import ClipCandidate, Transcript, TranscriptSegment


def test_strip_json_fences_extracts_wrapped_json() -> None:
    assert strip_json_fences('```json\n{"ok": true}\n```') == '{"ok": true}'
    assert strip_json_fences('Sure! Here is JSON:\n{"clips": []}\nThanks!') == '{"clips": []}'


def test_generate_structured_json_openai_compatible_and_400_fallback(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        calls.append({"url": url, "headers": headers, "payload": dict(json)})
        if len(calls) == 1:
            return SimpleNamespace(
                status_code=400,
                text="Unsupported parameter: response_format",
                json=lambda: {},
            )
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": '{"clips": []}'}}]},
        )

    monkeypatch.setattr("auto_clipper.llm.requests.post", fake_post)
    base = Settings.load(env_file=Path("nonexistent.env"))
    settings = replace(
        base,
        llm_provider="ollama",
        openai_base_url="http://localhost:11434/v1",
        openai_model="llama3.1",
    )

    text, used_model = generate_structured_json(
        settings=settings,
        prompt="Find clips",
        schema={"type": "object"},
        system_instruction="Be concise",
    )
    assert text == '{"clips": []}'
    assert used_model == "llama3.1"
    assert len(calls) == 2
    assert "response_format" in calls[0]["payload"]
    assert "response_format" not in calls[1]["payload"]


def test_global_rank_clips_reorders_and_falls_back_safely() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    c1 = ClipCandidate(
        title="Clip Weak", start_seconds=0.0, end_seconds=20.0, reason="Weak", hook_score=6
    )
    c2 = ClipCandidate(
        title="Clip Best", start_seconds=30.0, end_seconds=55.0, reason="Best", hook_score=9
    )
    c3 = ClipCandidate(
        title="Clip Mid", start_seconds=60.0, end_seconds=80.0, reason="Mid", hook_score=7
    )

    rank_payload = json.dumps(
        {"selected": [{"id": 2, "score": 96}, {"id": 3, "score": 82}, {"id": 99, "score": 100}]}
    )
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(output_text=rank_payload)
        )
    )
    ranked = global_rank_clips([c1, c2, c3], settings, max_clips=2, client=fake_client)
    assert [c.title for c in ranked] == ["Clip Best", "Clip Mid"]

    # Broken client falls back safely without losing candidates
    broken_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: (_ for _ in ()).throw(RuntimeError("network down"))
        )
    )
    fallback = global_rank_clips([c1, c2], settings, max_clips=2, client=broken_client)
    assert [c.title for c in fallback] == ["Clip Weak", "Clip Best"]


def test_polish_clip_boundaries_refines_cleanly_and_guards_invalid_ranges() -> None:
    settings = Settings.load(env_file=Path("nonexistent.env"))
    transcript = Transcript(
        language="id",
        segments=[
            TranscriptSegment(start=0.0, end=5.0, text="Halo semua."),
            TranscriptSegment(start=5.0, end=12.0, text="Kalian tahu rahasia ini?"),
            TranscriptSegment(start=12.0, end=22.0, text="Jadi ternyata cara kerjanya begini."),
            TranscriptSegment(start=22.0, end=32.0, text="Dan hasilnya langsung naik 3x lipat!"),
            TranscriptSegment(start=32.0, end=38.0, text="Gila banget kan!"),
        ],
    )
    # Initial clip starts at seg 2 ("Jadi...") and ends at seg 3 before punchline seg 4
    clip = ClipCandidate(
        title="Rahasia 3x Lipat",
        start_seconds=12.0,
        end_seconds=32.0,
        reason="Strong tip",
        hook_score=8,
    )

    polish_payload = json.dumps({"polished": [{"id": 1, "first_line": 1, "last_line": 4}]})
    fake_client = SimpleNamespace(
        interactions=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(output_text=polish_payload)
        )
    )

    polished = polish_clip_boundaries(
        [clip],
        transcript,
        settings,
        min_duration_seconds=10.0,
        max_duration_seconds=60.0,
        client=fake_client,
    )
    assert polished[0].start_seconds == 5.0
    assert polished[0].end_seconds == 38.0

    # Duration violation (max 20s -> 33s rejected) keeps original clip untouched
    unchanged = polish_clip_boundaries(
        [clip],
        transcript,
        settings,
        min_duration_seconds=10.0,
        max_duration_seconds=20.0,
        client=fake_client,
    )
    assert unchanged[0].start_seconds == 12.0
    assert unchanged[0].end_seconds == 32.0
