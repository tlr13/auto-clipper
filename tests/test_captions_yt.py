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


def test_parse_json3_merges_subword_typewriter_chunks_and_caps_linger() -> None:
    payload = {
        "events": [
            {
                "tStartMs": 789421,
                "dDurationMs": 6006,
                "segs": [
                    {"utf8": "Wa"},
                    {"utf8": "it", "tOffsetMs": 33},
                    {"utf8": ",", "tOffsetMs": 67},
                    {"utf8": " c", "tOffsetMs": 133},
                    {"utf8": "ha", "tOffsetMs": 200},
                    {"utf8": "t,", "tOffsetMs": 234},
                    {"utf8": " r", "tOffsetMs": 300},
                    {"utf8": "ob", "tOffsetMs": 367},
                    {"utf8": "ot", "tOffsetMs": 400},
                    {"utf8": "?", "tOffsetMs": 433},
                ],
            },
            {
                "tStartMs": 796000,
                "dDurationMs": 1500,
                "segs": [{"utf8": ">>"}, {"utf8": " Yes!", "tOffsetMs": 200}],
            },
        ]
    }
    transcript = parse_json3_captions(payload, language="en")
    assert len(transcript.segments) == 2
    first = transcript.segments[0]
    assert first.text == "Wait, chat, robot?"
    assert [w.word for w in first.words] == ["Wait,", "chat,", "robot?"]
    # Trailing word must NOT freeze for 6 seconds of YouTube dDurationMs linger
    assert (first.words[-1].end - first.words[-1].start) <= 1.25
    # Speaker marker `>>` stripped cleanly
    assert transcript.segments[1].text == "Yes!"
