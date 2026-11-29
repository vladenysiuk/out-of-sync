from voice_llm.chunker import Chunker
from voice_llm.faces import FaceStage
from voice_llm.motions import (
    available_motion_ids,
    motion_prompt,
    motion_tag_at,
    motion_tags_from_tool_calls,
)
from voice_llm.stage_log import performer_identity_prompt


def _feed(text: str) -> list:
    chunker = Chunker()
    out = []
    for char in text:
        out.extend(chunker.push(char))
    out.extend(chunker.finish())
    return out


def test_available_motions_are_the_clips_on_disk() -> None:
    assert available_motion_ids() == ("idle", "walk", "dance")
    prompt = motion_prompt()
    assert "idle, walk, dance" in prompt
    assert "wave" not in prompt
    assert "[idle]" not in prompt
    assert "[idle]" not in performer_identity_prompt("Base.", "Ada", ["Ada", "Bea", "Cal"])


def test_motion_tag_streams_inside_a_spoken_line() -> None:
    segments = _feed("Hold still. [motion name=dance] Thanks.")
    assert [(segment.kind, segment.text) for segment in segments] == [
        ("speech", "Hold still."),
        ("motion", "dance"),
        ("speech", "Thanks."),
    ]
    assert segments[1].motion is not None
    assert segments[1].motion.motion == "dance"
    assert segments[1].motion.target == ""

    aimed = _feed("[motion name=walk to=Bea]")
    assert aimed[0].motion is not None
    assert aimed[0].motion.motion == "walk"
    assert aimed[0].motion.target == "Bea"
    assert aimed[0].text == "walk on Bea"


def test_missing_motion_is_not_spoken() -> None:
    segments = _feed("Watch. [motion name=wave] Okay.")
    assert [(segment.kind, segment.text) for segment in segments] == [
        ("speech", "Watch."),
        ("speech", "Okay."),
    ]
    assert motion_tag_at("[movie]") is None


def test_motion_tool_becomes_the_same_tag() -> None:
    tags = motion_tags_from_tool_calls(
        [
            {
                "name": "play_stage_motion",
                "arguments": '{"motion": "dance", "to_target": "all"}',
            }
        ]
    )
    assert tags == "[motion name=dance to=all]"


def test_stage_plays_a_motion_on_the_named_singer() -> None:
    stage = FaceStage(["Ada", "Bea"])
    stage.schedule_motion("Bea", "dance", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"] is None
    assert heads["Bea"]["motion"]["id"] == "dance"
    assert heads["Bea"]["motion"]["token"] == 1

    stage.schedule_motion("all", "rest", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "rest"
    assert heads["Bea"]["motion"]["id"] == "rest"
    assert heads["Ada"]["motion"]["token"] == heads["Bea"]["motion"]["token"] == 2

    stage.schedule_motion("You", "walk", delay=0)
    stage.schedule_motion("Ada", "wave", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "rest"
    tools = stage.prop_tool_definitions()
    motion_tool = tools[-1]["function"]
    assert motion_tool["name"] == "play_stage_motion"
    assert motion_tool["parameters"]["properties"]["motion"]["enum"] == ["idle", "walk", "dance", "rest"]
