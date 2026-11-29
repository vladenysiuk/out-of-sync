import json

import pytest

from voice_llm.chunker import Chunker
from voice_llm.channels import segments_to_markup
from voice_llm.faces import FaceStage
from voice_llm.props import (
    PropMove,
    Wardrobe,
    apply_prop,
    craft_from_arguments,
    empty_wardrobe,
    format_wardrobe,
    prop_tag_at,
    tags_from_tool_calls,
    tool_call_to_tag,
)


def _feed(text: str) -> list:
    chunker = Chunker()
    out = []
    for char in text:
        out.extend(chunker.push(char))
    out.extend(chunker.finish())
    return out


def test_storage_spawns_catalog_props_and_hat_means_the_hat_they_wear() -> None:
    wardrobe = empty_wardrobe(["Ada", "Bea"])
    spawned = apply_prop(
        wardrobe,
        PropMove("move", "beret", "storage", "You", summary=""),
        ["Ada", "Bea"],
    )
    assert spawned.worn["You"] == ["beret"]
    stolen = apply_prop(
        spawned,
        PropMove("move", "hat", "You", "Ada", summary=""),
        ["Ada", "Bea"],
    )
    assert stolen.worn["You"] == []
    assert stolen.worn["Ada"] == ["beret"]
    parked = apply_prop(
        stolen,
        PropMove("move", "beret", "Ada", "storage", summary=""),
        ["Ada", "Bea"],
    )
    assert parked.worn["Ada"] == []
    assert parked.storage == []


def test_craft_is_unique_and_returns_to_storage_when_replaced() -> None:
    wardrobe = empty_wardrobe(["Ada", "Bea"])
    crafted = apply_prop(
        wardrobe,
        craft_from_arguments(
            {
                "name": "gold_crown",
                "category": "hat",
                "to_target": "You",
                "parts": [
                    {"shape": "cone", "color": "#e2c56a", "pos": [0, 0.34, 0], "scale": [0.24, 0.42, 0.24]}
                ],
            }
        ),
        ["Ada", "Bea"],
    )
    assert crafted.worn["You"] == ["gold_crown"]
    assert crafted.custom["gold_crown"].label == "Gold Crown"
    assert crafted.custom["gold_crown"].parts[0].shape == "cone"

    given = apply_prop(
        crafted,
        PropMove("move", "gold_crown", "You", "Bea", summary=""),
        ["Ada", "Bea"],
    )
    assert given.worn["Bea"] == ["gold_crown"]
    with pytest.raises(ValueError, match="wearing gold_crown"):
        apply_prop(given, PropMove("move", "gold_crown", "storage", "Ada", summary=""), ["Ada", "Bea"])

    replaced = apply_prop(
        given,
        PropMove("move", "beanie", "storage", "Bea", summary=""),
        ["Ada", "Bea"],
    )
    assert replaced.worn["Bea"] == ["beanie"]
    assert replaced.storage == ["gold_crown"]
    assert "gold_crown" in format_wardrobe(replaced, ["Ada", "Bea"])


def test_prop_tags_stream_inside_a_spoken_line() -> None:
    segments = _feed(
        'Hold still. [move prop=beret from=storage to=You] '
        '[craft name=gold_crown category=hat to=Ada parts=cone:#e2c56a:0,0.34,0:0.24,0.42,0.24]'
    )
    assert [(segment.kind, segment.text) for segment in segments] == [
        ("speech", "Hold still."),
        ("prop", "move beret from storage to You"),
        ("prop", "craft gold_crown onto Ada"),
    ]
    assert segments[1].prop is not None and segments[1].prop.kind == "move"
    assert segments[2].prop is not None and segments[2].prop.parts[0].color == "#e2c56a"
    assert segments_to_markup(segments) == (
        "Hold still. (move beret from storage to You) (craft gold_crown onto Ada)"
    )
    assert prop_tag_at("[movie]") is None
    assert prop_tag_at("[move prop=hat") == ("wait", 0, None)


def test_tool_call_becomes_the_same_tag() -> None:
    tag = tool_call_to_tag(
        "move_stage_prop",
        {"prop": "glasses", "from_target": "Bea", "to_target": "You"},
    )
    assert tag == "[move prop=glasses from=Bea to=You]"
    crafted = tags_from_tool_calls(
        [
            {
                "name": "craft_stage_prop",
                "arguments": json.dumps(
                    {"name": "clown_nose", "category": "face", "to_target": "storage"}
                ),
            }
        ]
    )
    assert crafted == "[craft name=clown_nose category=face to=storage]"
    move = prop_tag_at(crafted)
    assert move is not None and move[2] is not None
    assert move[2].category == "face"


def test_stage_schedules_a_move_and_keeps_custom_props_in_the_snapshot() -> None:
    stage = FaceStage(["Ada", "Bea"], {"Ada": ["hat"], "Bea": ["glasses"]})
    stage.call_craft_tool({"name": "gold_crown", "category": "hat", "to_target": "storage"})
    assert stage.snapshot()["storage"] == ["gold_crown"]
    assert stage.snapshot()["custom_props"]["gold_crown"]["category"] == "hat"

    moved = stage.call_move_tool({"prop": "hat", "from_target": "Ada", "to_target": "You"})
    assert moved["Ada"] == []
    assert moved["You"] == ["hat"]

    stage.schedule_prop(PropMove("move", "gold_crown", "storage", "Bea"), delay=0)
    assert stage.snapshot()["heads"][1]["props"] == ["glasses", "gold_crown"]
    assert "Gold Crown" in stage.snapshot()["custom_props"]["gold_crown"]["label"]

    names = [item["function"]["name"] for item in stage.prop_tool_definitions()]
    assert names == ["move_stage_prop", "craft_stage_prop", "play_stage_motion", "travel_stage"]
    assert stage.prop_tool_definitions()[0]["function"]["parameters"]["properties"]["from_target"]["enum"][0] == "storage"


def test_bad_move_does_not_change_the_wardrobe() -> None:
    wardrobe = Wardrobe({"You": [], "Ada": ["sunglasses"]}, [], {})
    with pytest.raises(ValueError, match="unknown stage prop"):
        apply_prop(wardrobe, PropMove("move", "crown", "storage", "Ada"), ["Ada"])
    with pytest.raises(ValueError, match="not wearing"):
        apply_prop(wardrobe, PropMove("move", "beret", "Ada", "You"), ["Ada"])
