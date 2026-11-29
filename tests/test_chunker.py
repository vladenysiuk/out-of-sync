from voice_llm.chunker import Chunker
from voice_llm.markup import parse_rap, parse_sing


def feed(text: str, pieces: list[str] | None = None) -> list:
    chunker = Chunker()
    segments = []
    for piece in pieces if pieces is not None else [text]:
        segments.extend(chunker.push(piece))
    segments.extend(chunker.finish())
    return segments


def test_first_segment_flushes_on_comma():
    segments = feed("Hello, this is a longer reply.")
    assert segments[0].text == "Hello,"
    assert segments[0].kind == "speech"
    assert segments[0].index == 0
    assert segments[-1].text.endswith(".")


def test_first_segment_flushes_by_length_before_a_late_comma():
    text = ("a" * 30) + ", tail."
    segments = feed(text)
    assert len(segments[0].text) <= 25
    assert "," not in segments[0].text


def test_soft_comma_waits_until_about_forty_characters():
    chunker = Chunker()
    first = chunker.push("Hi.")
    assert [segment.text for segment in first] == ["Hi."]
    body = ("a" * 39) + ", and the rest."
    segments = chunker.push(body)
    assert segments[0].text == ("a" * 39) + ","
    assert segments[-1].text.endswith(".")
    assert chunker.finish() == []


def test_short_comma_after_the_first_segment_stays_buffered():
    chunker = Chunker()
    assert [segment.text for segment in chunker.push("Hi.")] == ["Hi."]
    assert chunker.push("Yes, still talking") == []
    assert chunker.finish()[0].text == "Yes, still talking"


def test_hard_cap_flushes_without_punctuation():
    segments = feed("a" * 200)
    assert [len(segment.text) for segment in segments] == [25, 120, 55]


def test_decimal_and_abbreviations_stay_intact():
    decimal = feed("The precise value is 3.14 today.")
    assert any("3.14" in segment.text for segment in decimal)

    mister = feed("Mr. Smith went to the market and bought apples.")
    assert all(not segment.text.endswith("Mr") for segment in mister)
    assert "Mr. Smith" in " ".join(segment.text for segment in mister)

    example = feed("See e.g. the note in the margin.")
    assert all(segment.text not in {"See e", "See e.g"} for segment in example)
    assert "e.g." in " ".join(segment.text for segment in example)


def test_emotion_tag_is_stripped_and_applied():
    segments = feed("[emotion=happy]Hello, friend.")
    assert segments[0].emotion == "happy"
    assert "[" not in segments[0].text
    assert all(segment.emotion == "happy" for segment in segments)


def test_emotion_tag_split_across_tokens():
    segments = feed("", ["[emo", "tion=sad]Hi, there."])
    assert segments[0].emotion == "sad"
    assert segments[0].text == "Hi,"
    assert "[" not in "".join(segment.text for segment in segments)


def test_note_flush_emits_a_syllable_before_the_close_tag():
    chunker = Chunker(sing_flush="note")
    first = chunker.push("[sing]hel(C4,1) lo(E4,")
    assert [segment.text for segment in first] == ["hel(C4,1)"]
    rest = chunker.push("1)[/sing]")
    assert [segment.text for segment in rest] == ["lo(E4,1)"]
    assert [segment.text for segment in chunker.push(" Bye.")] == ["Bye."]
    assert chunker.finish() == []


def test_sing_block_is_one_segment_even_when_long():
    body = "la(C4,1) " * 30
    segments = feed(f"Hello. [sing]{body}[/sing] Bye.")
    kinds = [segment.kind for segment in segments]
    assert kinds[0] == "speech"
    assert "sing" in kinds
    sung = next(segment for segment in segments if segment.kind == "sing")
    assert len(sung.text) > 120
    assert "[sing]" not in sung.text
    assert "[/sing]" not in sung.text
    assert segments[-1].text == "Bye."


def test_parse_sing_notes():
    assert parse_sing("hel(C4,1) lo(E4,1)") == [
        ("hel", "C4", 1.0),
        ("lo", "E4", 1.0),
    ]


def test_rap_block_flushes_bar_by_bar_as_tokens_stream():
    chunker = Chunker(sing_flush="note")
    first = chunker.push("[rap]Check the group chat / Party in ")
    assert [(s.kind, s.text) for s in first] == [("rap", "Check the group chat")]
    rest = chunker.push("June[/rap] Deal.")
    assert [(s.kind, s.text) for s in rest] == [
        ("rap", "Party in June"),
        ("speech", "Deal."),
    ]
    assert chunker.finish() == []
    assert parse_rap("one two / three four") == [("one two", None), ("three four", None)]


def test_parse_sing_supports_rest_tokens_and_bar_attributes():
    parsed = parse_sing("_(R,2) hel(C4,0.5) -(0.5) rest(R,1) lo(E4,1)")
    assert parsed == [
        ("_", "R", 2.0),
        ("hel", "C4", 0.5),
        ("_", "R", 0.5),
        ("_", "R", 1.0),
        ("lo", "E4", 1.0),
    ]

    chunker = Chunker(sing_flush="note")
    out = []
    for ch in "[sing bar=2]_(R,1) go(G4,1)[/sing]":
        out.extend(chunker.push(ch))
    out.extend(chunker.finish())
    assert [(s.kind, s.text, s.bar) for s in out] == [
        ("sing", "_(R,1)", 2),
        ("sing", "go(G4,1)", 2),
    ]


def test_note_flushes_immediately_on_close_and_parses_recipients():
    chunker = Chunker(sing_flush="note")
    assert chunker.push("[note to=Bea,Cal]Stall him ") == []
    emitted = chunker.push("now![/note] Hello, this is a longer reply")
    # Note flushes immediately and does not delay first-comma speech flush!
    assert emitted[0].kind == "note"
    assert emitted[0].text == "Stall him now!"
    assert emitted[0].target == ("Bea", "Cal")
    assert emitted[1].kind == "speech"
    assert emitted[1].text == "Hello,"
    tail = chunker.finish()
    assert tail[-1].text == "this is a longer reply"

    # Broadcast note + [idle] split character-by-character
    char_chunker = Chunker()
    char_out = []
    for ch in "[emotion=excited][note to=all]4 bars C maj[/note] [idle]":
        char_out.extend(char_chunker.push(ch))
    char_out.extend(char_chunker.finish())
    assert [(s.kind, s.text, s.target, s.emotion) for s in char_out] == [
        ("note", "4 bars C maj", None, "excited"),
        ("control", "idle", None, "excited"),
    ]


def test_control_tags_hold_drop_and_trail_off_speech():
    segments = feed("[drop] —oh, never mind.")
    assert [(s.kind, s.text) for s in segments] == [
        ("control", "drop"),
        ("speech", "—oh,"),
        ("speech", "never mind."),
    ]
    assert [(s.kind, s.text) for s in feed("[hold]")] == [("control", "hold")]
    assert [(s.kind, s.text) for s in feed("[listen]")] == [("control", "idle")]


def test_broken_and_naked_notes_are_repaired_and_never_spoken_as_code():
    # Uppercase flat BB3, spaces before '(', missing comma C41, Note placeholder, enharmonic Cb4, unclosed tail
    repaired = parse_sing(
        "this(BB3,1) tune (C4, 2), Hum(D41) it(Note,1) till(Cb4,1/2). noon(A3"
    )
    assert repaired == [
        ("this", "Bb3", 1.0),
        ("tune", "C4", 2.0),
        ("Hum", "D4", 1.0),
        ("it", "D4", 1.0),
        ("till", "B3", 0.5),
        ("noon", "A3", 1.0),
    ]

    # Streaming char-by-char with sing_flush="note" repairs BB3 -> Bb3 without jamming on commas
    note_chunker = Chunker(sing_flush="note")
    streamed = []
    for ch in "[sing]Catch(A3,1), this(BB3,1) tune(C4,2)![/sing]":
        streamed.extend(note_chunker.push(ch))
    streamed.extend(note_chunker.finish())
    assert [(s.kind, s.text) for s in streamed] == [
        ("sing", "Catch(A3,1)"),
        ("sing", "this(Bb3,1)"),
        ("sing", "tune(C4,2)"),
    ]

    # Naked note hook emitted without [sing]...[/sing] is promoted to sing instead of spoken aloud
    naked_chunker = Chunker(sing_flush="note")
    naked_out = []
    for ch in "No rap, but this hook’s got teeth. Bet(C4,1) it(D4,1) bites(BB3,2)":
        naked_out.extend(naked_chunker.push(ch))
    naked_out.extend(naked_chunker.finish())
    speech_texts = [s.text for s in naked_out if s.kind == "speech"]
    sing_texts = [s.text for s in naked_out if s.kind == "sing"]
    assert all("(" not in txt for txt in speech_texts)
    assert sing_texts == ["Bet(C4,1)", "it(D4,1)", "bites(Bb3,2)"]

