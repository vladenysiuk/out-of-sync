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
    assert available_motion_ids() == (
        "idle", "walk", "dance", "show", "peace", "shoot", "spin", "pose", "squat", "nyancat",
    )
    prompt = motion_prompt()
    assert "idle, walk, dance, show, peace, shoot, spin, pose, squat, nyancat" in prompt
    assert "wave" not in prompt
    assert "nyancat sends a cat flying across the screen" in prompt
    assert "Use a motion often whenever the moment fits" in prompt
    assert "moonwalk" not in prompt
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

    nyan = _feed("[motion name=nyancat]")
    assert nyan[0].motion is not None
    assert nyan[0].motion.motion == "nyancat"
    assert nyan[0].text == "nyancat"

    aimed = _feed("[motion name=walk to=Bea]")
    assert aimed[0].motion is not None
    assert aimed[0].motion.motion == "walk"
    assert aimed[0].motion.target == "Bea"
    assert aimed[0].motion.speed == 1.0
    assert aimed[0].text == "walk on Bea"


def test_motion_speed_and_direction() -> None:
    fast = _feed("[motion name=walk to=Bea speed=2]")
    assert fast[0].motion is not None
    assert fast[0].motion.speed == 2.0
    assert fast[0].text == "walk x2 on Bea"

    reverse = _feed("[motion name=dance speed=-1]")
    assert reverse[0].motion is not None
    assert reverse[0].motion.speed == -1.0
    assert reverse[0].text == "dance backward"

    backed = _feed("[motion name=dance dir=back speed=2]")
    assert backed[0].motion is not None
    assert backed[0].motion.speed == -2.0
    assert backed[0].text == "dance backward x2"

    resting = _feed("[motion name=rest speed=-2]")
    assert resting[0].motion is not None
    assert resting[0].motion.motion == "rest"
    assert resting[0].motion.speed == 1.0

    dropped = _feed("Watch. [motion name=walk speed=0] Okay.")
    assert [(segment.kind, segment.text) for segment in dropped] == [
        ("speech", "Watch."),
        ("speech", "Okay."),
    ]


def test_missing_motion_is_not_spoken() -> None:
    segments = _feed("Watch. [motion name=moonwalk] Okay.")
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
    paced = motion_tags_from_tool_calls(
        [
            {
                "name": "play_stage_motion",
                "arguments": '{"motion": "walk", "to_target": "Bea", "speed": 2, "direction": "backward"}',
            }
        ]
    )
    assert paced == "[motion name=walk to=Bea speed=-2]"


def test_stage_plays_a_motion_on_the_named_singer() -> None:
    stage = FaceStage(["Ada", "Bea"])
    stage.schedule_motion("Bea", "dance", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"] is None
    assert heads["Bea"]["motion"]["id"] == "dance"
    assert heads["Bea"]["motion"]["token"] == 1
    assert heads["Bea"]["motion"]["speed"] == 1.0

    stage.schedule_motion("Ada", "walk", delay=0, speed=-2)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "walk"
    assert heads["Ada"]["motion"]["speed"] == -2.0

    stage.schedule_motion("all", "rest", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "rest"
    assert heads["Bea"]["motion"]["id"] == "rest"
    assert heads["Ada"]["motion"]["token"] == heads["Bea"]["motion"]["token"] == 3
    assert heads["Ada"]["motion"]["speed"] == heads["Bea"]["motion"]["speed"] == 1.0

    stage.schedule_motion("You", "walk", delay=0)
    stage.schedule_motion("Ada", "moonwalk", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "rest"

    stage.schedule_motion("all", "nyancat", delay=0)
    heads = {head["name"]: head for head in stage.snapshot()["heads"]}
    assert heads["Ada"]["motion"]["id"] == "nyancat"
    assert heads["Bea"]["motion"]["id"] == "nyancat"
    assert heads["Ada"]["motion"]["token"] == heads["Bea"]["motion"]["token"]

    tools = stage.prop_tool_definitions()
    motion_tool = next(
        item["function"] for item in tools if item["function"]["name"] == "play_stage_motion"
    )
    assert motion_tool["parameters"]["properties"]["motion"]["enum"] == [
        "idle", "walk", "dance", "show", "peace", "shoot", "spin", "pose", "squat",
        "nyancat", "rest",
    ]
    assert motion_tool["parameters"]["properties"]["direction"]["enum"] == ["forward", "backward"]
    assert "speed" not in motion_tool["parameters"]["required"]
