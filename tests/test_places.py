from voice_llm.chunker import Chunker
from voice_llm.faces import FaceStage
from voice_llm.places import (
    available_place_ids,
    place_prompt,
    place_tags_from_tool_calls,
    travel_tag_at,
)
from voice_llm.stage_log import performer_identity_prompt


def _feed(text: str) -> list:
    chunker = Chunker()
    out = []
    for char in text:
        out.extend(chunker.push(char))
    out.extend(chunker.finish())
    return out


def test_available_places_are_the_photos_on_disk() -> None:
    assert available_place_ids() == (
        "tokyo",
        "seoul",
        "taipei",
        "singapore",
        "hong_kong",
        "cambridge_river",
        "cambridge_kings",
        "guangzhou",
    )
    prompt = place_prompt()
    assert "tokyo, seoul, taipei, singapore, hong_kong, cambridge_river, cambridge_kings, guangzhou" in prompt
    assert "kyoto" not in prompt
    assert "[travel place=tokyo]" in performer_identity_prompt("Base.", "Ada", ["Ada", "Bea", "Cal"])


def test_travel_tag_streams_inside_a_spoken_line() -> None:
    segments = _feed("Look. [travel place=seoul] The river.")
    assert [(segment.kind, segment.text) for segment in segments] == [
        ("speech", "Look."),
        ("place", "travel to Seoul"),
        ("speech", "The river."),
    ]
    assert segments[1].place is not None
    assert segments[1].place.place == "seoul"

    home = _feed("[travel place=studio]")
    assert home[0].place is not None
    assert home[0].place.place == "studio"
    assert home[0].text == "back to the studio"


def test_missing_place_is_not_spoken() -> None:
    segments = _feed("Watch. [travel place=paris] Okay.")
    assert [(segment.kind, segment.text) for segment in segments] == [
        ("speech", "Watch."),
        ("speech", "Okay."),
    ]
    assert travel_tag_at("[travesty]") is None


def test_travel_tool_becomes_the_same_tag() -> None:
    tags = place_tags_from_tool_calls(
        [{"name": "travel_stage", "arguments": '{"place": "taipei"}'}]
    )
    assert tags == "[travel place=taipei]"


def test_stage_changes_the_shared_backdrop() -> None:
    stage = FaceStage(["Ada", "Bea"])
    assert stage.snapshot()["place"] == {"id": "studio", "label": "Studio", "url": None}

    stage.schedule_place("tokyo", delay=0)
    snap = stage.snapshot()
    assert snap["place"]["id"] == "tokyo"
    assert snap["place"]["url"] == "/places/tokyo.jpg"
    assert snap["heads"][0]["props"] == snap["heads"][1]["props"]

    status, content_type, body = stage.handle("/places/tokyo.jpg")
    assert status == 200
    assert content_type == "image/jpeg"
    assert body[:2] == b"\xff\xd8"

    stage.schedule_place("studio", delay=0)
    assert stage.snapshot()["place"]["url"] is None

    status, _kind, payload = stage.handle_post("/place", b'{"place":"hong_kong"}')
    assert status == 200
    assert b'"hong_kong"' in payload

    tools = stage.prop_tool_definitions()
    travel = next(item["function"] for item in tools if item["function"]["name"] == "travel_stage")
    assert travel["parameters"]["properties"]["place"]["enum"] == [
        "tokyo",
        "seoul",
        "taipei",
        "singapore",
        "hong_kong",
        "cambridge_river",
        "cambridge_kings",
        "guangzhou",
        "studio",
    ]
