"""Tests for YouTube word-timed json3 caption parsing."""

from auto_clipper.captions_yt import parse_json3_captions


def test_parse_json3_captions_with_word_offsets() -> None:
    payload = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 2500,
                "segs": [
                    {"utf8": "OH", "tOffsetMs": 0},
                    {"utf8": " MY", "tOffsetMs": 300},
                    {"utf8": " GOD!", "tOffsetMs": 700},
                ],
            },
            {
                "tStartMs": 5500,
                "dDurationMs": 2000,
                "segs": [
                    {"utf8": "No", "tOffsetMs": 0},
                    {"utf8": " way!", "tOffsetMs": 400},
                ],
            },
        ]
    }
    transcript = parse_json3_captions(payload, language="en")
    assert transcript.language == "en"
    assert len(transcript.segments) == 2
    assert transcript.segments[0].text == "OH MY GOD!"
    assert len(transcript.segments[0].words) == 3
    assert transcript.segments[0].words[0].start == 1.0
    assert transcript.segments[0].words[1].start == 1.3
    assert transcript.segments[1].text == "No way!"


def test_parse_json3_captions_without_word_offsets_estimates_words() -> None:
    payload = {
        "events": [
            {
                "tStartMs": 0,
                "dDurationMs": 3000,
                "segs": [{"utf8": "Ini kalimat tes"}],
            }
        ]
    }
    transcript = parse_json3_captions(payload, language="id")
    assert len(transcript.segments) == 1
    assert [w.word for w in transcript.segments[0].words] == ["Ini", "kalimat", "tes"]
    assert transcript.segments[0].words[0].start == 0.0
    assert transcript.segments[0].words[-1].end == 3.0
