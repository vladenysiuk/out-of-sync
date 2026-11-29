import asyncio
import json
import time

import numpy as np
import pytest

from voice_llm.chorus import Utterance, _play_utterance, parse_args
from voice_llm.config import load_config
from pathlib import Path

from voice_llm.faces import (
    DEFAULT_SOCKETS,
    GESTURE_NAMES,
    PROP_MODEL_CATALOG,
    PROP_NAMES,
    FaceCue,
    FaceStage,
    canonical_gesture,
    gesture_utterance,
    prop_model_urls,
    viseme_for,
    viseme_for_phoneme,
    warmup_stage_assets,
)
from voice_llm.listen import has_speech_words, normalize_transcript
from voice_llm.sing import SAMPLE_RATE, MouthPlan, VisemeSpan, VoiceMixer, fit_viseme_spans, samples_to_wav


@pytest.mark.parametrize(
    ("text", "viseme"),
    [
        ("", "rest"),
        ("la", "aa"),
        ("see", "ee"),
        ("head", "ee"),
        ("hi", "ih"),
        ("hope", "oh"),
        ("you", "ou"),
        ("mm", "mm"),
        ("go", "oh"),
    ],
)
def test_viseme_follows_the_vowel(text: str, viseme: str) -> None:
    assert viseme_for(text) == viseme


@pytest.mark.parametrize(
    ("phoneme", "viseme"),
    [
        ("ɑ", "aa"),
        ("æ", "aa"),
        ("ʌ", "aa"),
        ("ɛ", "ee"),
        ("ə", "ee"),
        ("ɪ", "ih"),
        ("ɔ", "oh"),
        ("ʊ", "ou"),
        ("p", "mm"),
        ("b", "mm"),
        ("m", "mm"),
        ("s", "ih"),
    ],
)
def test_phoneme_maps_to_a_mouth_shape(phoneme: str, viseme: str) -> None:
    mapped = viseme_for_phoneme(phoneme)
    assert mapped is not None
    assert mapped[0] == viseme
    if phoneme == "s":
        assert mapped[1] < 1
    if viseme == "mm":
        assert mapped[1] == 1
    assert viseme_for_phoneme("^") is None
    assert viseme_for_phoneme("ˈ") is None


def test_stretch_keeps_phoneme_order_after_a_trim() -> None:
    spans = fit_viseme_spans(
        [("b", 1600), ("ɑ", 8000), ("k", 1600)],
        sample_rate=16000,
        trim_start=800,
        trim_end=11200,
        stretched_seconds=0.8,
        total_seconds=1.0,
    )
    assert [span.viseme for span in spans] == ["mm", "aa", "ih"]
    assert spans[0].start == pytest.approx(0.0)
    assert spans[0].duration == pytest.approx(0.8 * (800 / 10400))
    assert spans[1].start == pytest.approx(spans[0].duration)
    assert spans[-1].start + spans[-1].duration == pytest.approx(0.8)


def test_pause_freezes_mouths_captions_and_delayed_cues() -> None:
    stage = FaceStage(["Ada"])
    stage.schedule(
        "Ada",
        [
            (FaceCue("aa", "happy", 1.2), 0.0, 0.5, 1.0),
            (FaceCue("mm", "happy", 1.2), 0.5, 0.2, 1.0),
        ],
    )
    stage.schedule_words("Ada", [("hello", 0.0)], delay=0.0, duration=0.5)
    stage.pause_show()
    frozen = stage.snapshot()
    assert frozen["paused"] is True
    assert frozen["heads"][0]["viseme"] == "aa"
    later_t = frozen["heads"][0]["timeline"][1]["t"]
    caption_t = frozen["captions"][0]["t"]
    time.sleep(0.2)
    held = stage.snapshot()
    assert held["heads"][0]["viseme"] == "aa"
    assert held["heads"][0]["timeline"][1]["t"] == pytest.approx(later_t, abs=0.02)
    assert held["captions"][0]["t"] == pytest.approx(caption_t, abs=0.02)
    stage.resume_show()
    resumed = stage.snapshot()
    assert resumed["paused"] is False
    assert resumed["heads"][0]["viseme"] == "aa"
    assert resumed["heads"][0]["timeline"][1]["t"] == pytest.approx(later_t, abs=0.05)

    cues = FaceStage(["Bea"])
    cues.show("Bea", FaceCue("aa", None, None), delay=0, duration=1.0)
    cues.pause_show()
    cues.show("Bea", FaceCue("oh", None, None), delay=0.05, duration=0.4)
    time.sleep(0.12)
    assert cues.snapshot()["heads"][0]["viseme"] == "aa"
    cues.resume_show()
    time.sleep(0.12)
    assert cues.snapshot()["heads"][0]["viseme"] == "oh"
    cues.reset_heads()
    assert cues.snapshot()["paused"] is False


def test_timeline_reports_the_viseme_active_now() -> None:
    stage = FaceStage(["Ada"])
    stage.schedule(
        "Ada",
        [
            (FaceCue("aa", "happy", 1.2), 0.0, 0.3, 1.0),
            (FaceCue("mm", "happy", 1.2), 0.3, 0.1, 1.0),
        ],
    )
    shown = stage.snapshot()["heads"][0]
    assert shown["viseme"] == "aa"
    assert shown["singing"] is True
    assert shown["weight"] == 1.0
    assert [event["viseme"] for event in shown["timeline"]] == ["aa", "mm"]
    assert shown["timeline"][1]["t"] == pytest.approx(0.3, abs=0.05)
    assert "now" in stage.snapshot()


def test_caption_words_track_playback_and_clear_on_reset() -> None:
    stage = FaceStage(["Ada", "Bea"])
    stage.schedule_words("Ada", [("hello", 0.0), ("there", 0.35)], delay=0.0, duration=0.7)
    stage.schedule_words("Bea", [("later", 0.0)], delay=1.2, duration=0.4)
    shown = stage.snapshot()["captions"]
    ada = [word for word in shown if word["speaker"] == "Ada"]
    bea = [word for word in shown if word["speaker"] == "Bea"]
    assert [word["text"] for word in ada] == ["hello", "there"]
    assert ada[0]["t"] == pytest.approx(0.0, abs=0.05)
    assert ada[1]["t"] == pytest.approx(0.35, abs=0.05)
    assert bea[0]["t"] == pytest.approx(1.2, abs=0.05)
    stage.reset_head("Ada")
    left = stage.snapshot()["captions"]
    assert [word["speaker"] for word in left] == ["Bea"]
    stage.reset_heads()
    assert stage.snapshot()["captions"] == []


def test_state_lists_sockets_and_props() -> None:
    stage = FaceStage(["Ada", "Bea", "Cal"], {"Ada": ["hat"], "Bea": ["glasses"]})
    status, content_type, body = stage.handle("/state")
    assert status == 200
    assert content_type.startswith("application/json")
    payload = json.loads(body)
    heads = {head["name"]: head for head in payload["heads"]}
    assert heads["Ada"]["props"] == ["hat"]
    assert heads["Bea"]["props"] == ["glasses"]
    assert heads["Cal"]["props"] == []
    assert heads["Ada"]["model"] == "/models/0.vrm"
    assert heads["Bea"]["model"] == "/models/1.vrm"
    assert heads["Cal"]["model"] == "/models/2.vrm"
    assert heads["Ada"]["model_id"] == "vita"
    assert heads["Bea"]["model_id"] == "shibu"
    assert heads["Cal"]["model_id"] == "shino"
    assert heads["Ada"]["sockets"] == DEFAULT_SOCKETS.as_dict()
    assert heads["Ada"]["sockets"]["crown"] == [0.0, 0.55, -0.32]
    assert heads["Ada"]["sockets"]["nose_bridge"] == [0.0, 0.0, 0.0]
    assert heads["Ada"]["sockets"]["left_ear"] == [-0.55, 0.05, -0.42]
    assert heads["Ada"]["sockets"]["right_ear"] == [0.55, 0.05, -0.42]
    assert heads["Ada"]["viseme"] == "rest"
    assert payload["listening"] is False
    assert payload["debug"] is False
    assert payload["user_text"] is None
    assert payload["you"]["name"] == "You"
    assert payload["you"]["props"] == []
    assert payload["camera"] is False
    assert payload["prop_catalog"]["hats"] == ["hat", "top_hat", "beanie", "wizard_hat", "beret"]
    assert payload["prop_catalog"]["eyewear"] == ["glasses", "sunglasses"]
    page_status, _, page = stage.handle("/")
    assert page_status == 200
    assert b"<canvas" in page
    assert b"three-vrm" in page
    assert b'id="wardrobe"' in page
    assert b'id="plates" hidden' in page
    assert b'id="btn-pause"' in page
    assert b'id="pip"' in page
    assert b"tasks-vision" in page
    assert stage.handle("/missing")[0] == 404
    assert stage.handle("/models/9.vrm")[0] == 404


def test_show_holds_a_syllable_then_rests() -> None:
    stage = FaceStage(["Ada"], {"Ada": ["hat"]})
    stage.show("Ada", FaceCue("aa", "happy", 1.2), delay=0, duration=0.05)
    shown = stage.snapshot()["heads"][0]
    assert shown["viseme"] == "aa"
    assert shown["emotion"] == "happy"
    assert shown["pitch"] == 1.2
    assert shown["singing"] is True
    time.sleep(0.15)
    rested = stage.snapshot()["heads"][0]
    assert rested["viseme"] == "rest"
    assert rested["singing"] is False
    assert rested["emotion"] == "happy"
    stage.set_listening(True, user_text="hello")
    listening = stage.snapshot()
    assert listening["listening"] is True
    assert listening["user_text"] == "hello"
    stage.show("Ada", FaceCue("ee", "sad", 0.8), delay=10, duration=10)
    stage.reset_heads()
    reset = stage.snapshot()["heads"][0]
    assert reset["viseme"] == "rest"
    assert reset["singing"] is False
    assert reset["pitch"] is None
    stage.close()


def test_debug_flag_is_off_unless_requested() -> None:
    plain, _, _ = parse_args(["--no-faces"])
    assert plain.debug is False
    flagged, _, _ = parse_args(["--no-faces", "--debug"])
    assert flagged.debug is True


def test_reset_head_and_backstage_notes_respect_show_notes() -> None:
    stage = FaceStage(["Ada", "Bea"], show_notes=True)
    stage.show("Ada", FaceCue("aa", "happy", 1.1), delay=0, duration=5.0)
    stage.show("Bea", FaceCue("oh", "calm", 1.0), delay=0, duration=5.0)
    stage.reset_head("Ada")
    snap = stage.snapshot()
    heads = {h["name"]: h for h in snap["heads"]}
    assert heads["Ada"]["viseme"] == "rest"
    assert heads["Ada"]["singing"] is False
    assert heads["Bea"]["viseme"] == "oh"
    assert heads["Bea"]["singing"] is True

    stage.set_huddling(True)
    stage.add_note("Ada", "Bea", "Stall him for two bars!")
    snap2 = stage.snapshot()
    assert snap2["huddling"] is True
    assert snap2["notes"] == [{"sender": "Ada", "target": "Bea", "text": "Stall him for two bars!"}]

    hidden = FaceStage(["Ada", "Bea"], show_notes=False)
    hidden.add_note("Ada", "Bea", "Secret")
    assert hidden.snapshot()["notes"] == []

    shown = FaceStage(["Ada"], debug=True)
    assert shown.snapshot()["debug"] is True


def test_stage_serves_a_local_vrm(tmp_path) -> None:
    model = tmp_path / "ada.vrm"
    model.write_bytes(b"glTF-vrm")
    stage = FaceStage(["Ada"], models=["ada.vrm"], root=tmp_path, vrm_dir=tmp_path / "cache")
    status, content_type, body = stage.handle("/models/0.vrm")
    assert status == 200
    assert content_type == "model/gltf-binary"
    assert body == b"glTF-vrm"
    assert stage.snapshot()["heads"][0]["model_id"] == "ada.vrm"
    missing = FaceStage(["Ada"], models=["missing.vrm"], root=tmp_path, vrm_dir=tmp_path / "cache")
    assert missing.handle("/models/0.vrm")[0] == 404


def test_warmup_stage_assets_loads_every_prop_model(monkeypatch) -> None:
    seen: list[tuple[str, Path | None]] = []

    def fake(prop: str, *, cache_dir: Path | None = None) -> bytes:
        seen.append((prop, cache_dir))
        if prop == "glasses":
            raise FileNotFoundError(prop)
        return b"glb"

    monkeypatch.setattr("voice_llm.faces.load_prop_bytes", fake)
    cache = Path("stage-props")
    warmup_stage_assets(cache_dir=cache)
    assert {(prop, folder) for prop, folder in seen} == {
        (name, cache) for name in prop_model_urls()
    }


def test_stage_serves_prop_models_from_cache_or_bundle(tmp_path, monkeypatch) -> None:
    glasses = b"glTF" + b"glasses-bytes"
    (tmp_path / "glasses.glb").write_bytes(glasses)
    stage = FaceStage(["Ada"], prop_dir=tmp_path)
    status, content_type, body = stage.handle("/prop-models/glasses.glb")
    assert status == 200
    assert content_type == "model/gltf-binary"
    assert body == glasses

    unknown = stage.handle("/prop-models/unknown.glb")
    assert unknown[0] == 404
    assert unknown[1].startswith("text/plain")
    assert unknown[2] == b"prop model not found"

    monkeypatch.setitem(PROP_MODEL_CATALOG, "hat", "")
    missing = stage.handle("/prop-models/hat.glb")
    assert missing[0] == 404
    assert missing[2] == b"prop model not found"

    bundled = stage.handle("/prop-models/top_hat.glb")
    assert bundled[0] == 200
    assert bundled[1] == "model/gltf-binary"
    assert bundled[2][:4] == b"glTF"
    assert len(bundled[2]) < 30000

    models = stage.snapshot()["prop_models"]
    assert set(models) == set(PROP_NAMES)
    assert models["glasses"] == "/prop-models/glasses.glb"
    assert models["top_hat"] == "/prop-models/top_hat.glb"
    assert models["beret"] == "/prop-models/beret.glb"
    assert "crown" not in models


def test_stage_serves_motion_clips() -> None:
    stage = FaceStage(["Ada", "Bea", "Cal"])
    status, content_type, body = stage.handle("/motions/dance.vrma")
    assert status == 200
    assert content_type == "model/gltf-binary"
    assert body[:4] == b"glTF"
    assert stage.handle("/motions/idle.vrma")[0] == 200
    assert stage.handle("/motions/walk.vrma")[0] == 200
    show = stage.handle("/motions/VRMA_01.vrma")
    assert show[0] == 200
    assert show[2][:4] == b"glTF"
    assert stage.handle("/motions/VRMA_07.vrma")[0] == 200
    assert stage.handle("/motions/not_a_motion.vrma")[0] == 404
    motions = {item["id"]: item for item in stage.snapshot()["motions"]}
    assert list(motions) == [
        "idle", "walk", "dance", "show", "peace", "shoot", "spin", "pose", "squat",
        "nyancat",
    ]
    assert motions["dance"]["url"] == "/motions/dance.vrma"
    assert motions["dance"]["kind"] == "clip"
    assert "wave" not in motions
    assert motions["squat"]["url"] == "/motions/VRMA_07.vrma"
    assert motions["nyancat"]["kind"] == "effect"
    assert motions["nyancat"]["url"] is None


def test_prepare_motion_clip_keeps_rotations_and_unwraps_vrm0() -> None:
    import re
    import subprocess
    from pathlib import Path

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if not jsc.is_file():
        pytest.skip("macOS JavaScriptCore CLI not available")
    html = (Path(__file__).resolve().parents[1] / "voice_llm" / "stage.html").read_text()
    module_match = re.search(r'<script type="module">(.*)</script>', html, re.S)
    assert module_match is not None
    module_body = re.sub(r"^\s*import\s+.*?;\s*$", "", module_match.group(1), flags=re.M)
    fn_match = re.search(
        r"(function\s+prepareMotionClip\s*\([^)]*\)\s*\{.*?\n    \})",
        module_body,
        re.S,
    )
    assert fn_match is not None
    script = fn_match.group(1) + """
    const clip = { tracks: [
      { name: "hips.quaternion", values: [1, 2, 3, 4] },
      { name: "Normalized_J_Bip_L_UpperArm.quaternion", values: [0, 0, 0, 1] },
      { name: "Normalized_J_Bip_L_Hand.quaternion", values: [0, 1, 0, 0] },
      { name: "Normalized_J_Bip_L_Thumb1.quaternion", values: [1, 0, 0, 0] },
      { name: "happy.weight", values: [1] },
      { name: "VRMLookAtQuaternionProxy.quaternion", values: [0, 0, 0, 1] },
      { name: "hips.position", values: [1, 2, 3, 4, 5, 6] },
    ]};
    prepareMotionClip(clip);
    const names = clip.tracks.map(function (track) { return track.name; });
    if (names.join(",") !== "hips.quaternion,Normalized_J_Bip_L_UpperArm.quaternion") throw new Error(names.join(","));
    if (clip.tracks[0].values.join(",") !== "1,2,3,4") throw new Error(clip.tracks[0].values.join(","));
    const vrm0 = { tracks: [{ name: "hips.quaternion", values: [1, 2, 3, 4] }] };
    prepareMotionClip(vrm0, "0");
    if (vrm0.tracks[0].values.join(",") !== "-1,2,-3,4") throw new Error(vrm0.tracks[0].values.join(","));
    const upperArm = { name: "Normalized_J_Bip_L_UpperArm" };
    const lowerArm = { name: "Normalized_J_Bip_L_LowerArm", position: { x: 1, y: 0, z: 0 } };
    const hand = { name: "Normalized_J_Bip_L_Hand", position: { x: 1, y: 0, z: 0 } };
    const fake = { humanoid: { getNormalizedBoneNode: function (name) {
      if (name === "leftUpperArm") return upperArm;
      if (name === "leftLowerArm") return lowerArm;
      if (name === "leftHand") return hand;
      return null;
    } } };
    const twist = { tracks: [{ name: "Normalized_J_Bip_L_LowerArm.quaternion", values: [0.70710678118, 0, 0, 0.70710678118] }] };
    prepareMotionClip(twist, "1", fake);
    const swung = twist.tracks[0].values;
    if (Math.abs(swung[0]) > 1e-6 || Math.abs(swung[1]) > 1e-6 || Math.abs(swung[2]) > 1e-6 || Math.abs(swung[3] - 1) > 1e-6) {
      throw new Error(swung.join(","));
    }
    const hinge = { tracks: [{ name: "Normalized_J_Bip_L_UpperArm.quaternion", values: [0.70710678118, 0, 0, 0.70710678118] }] };
    prepareMotionClip(hinge, "1", fake);
    const kept = hinge.tracks[0].values;
    if (Math.abs(kept[0] - 0.70710678118) > 1e-6 || Math.abs(kept[1]) > 1e-6 || Math.abs(kept[2]) > 1e-6 || Math.abs(kept[3] - 0.70710678118) > 1e-6) {
      throw new Error(kept.join(","));
    }
    """
    completed = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_stage_settings_round_trip(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[stage]\nenabled = false\n\n[[stage.props]]\nname = "Cal"\nprop = "hat"\n'
    )
    config = load_config(path, tmp_path)
    assert config.stage_enabled is False
    assert config.stage_props == [("Cal", "hat")]
    assert config.stage_models is None

    wardrobe = tmp_path / "wardrobe.toml"
    wardrobe.write_text(
        "\n".join(
            [
                "[stage]",
                'models = ["beanie-singer.vrm", "shino"]',
                "[[stage.props]]",
                'name = "Ada"',
                'prop = "top_hat"',
                "[[stage.props]]",
                'name = "Bea"',
                'prop = "beanie"',
                "[[stage.props]]",
                'name = "Cal"',
                'prop = "wizard_hat"',
                "[[stage.props]]",
                'name = "Ada"',
                'prop = "beret"',
                "[[stage.props]]",
                'name = "Bea"',
                'prop = "sunglasses"',
            ]
        )
    )
    dressed = load_config(wardrobe, tmp_path)
    assert dressed.stage_models == ["beanie-singer.vrm", "shino"]
    assert dressed.stage_props == [
        ("Ada", "top_hat"),
        ("Bea", "beanie"),
        ("Cal", "wizard_hat"),
        ("Ada", "beret"),
        ("Bea", "sunglasses"),
    ]

    broken = tmp_path / "broken.toml"
    broken.write_text('[stage]\n[[stage.props]]\nname = "Ada"\nprop = "crown"\n')
    with pytest.raises(ValueError, match="unknown stage prop"):
        load_config(broken, tmp_path)


def test_user_props_and_category_slots() -> None:
    stage = FaceStage(
        ["Ada", "Bea"],
        {"Ada": ["hat", "glasses"], "You": ["beret"], "me": ["sunglasses"]},
        camera=True,
    )
    shown = stage.snapshot()
    assert shown["camera"] is True
    assert shown["you"]["props"] == ["beret", "sunglasses"]
    assert shown["heads"][0]["props"] == ["hat", "glasses"]

    dressed = stage.set_prop("Ada", "wizard_hat", action="add")
    assert dressed["Ada"] == ["glasses", "wizard_hat"]
    assert dressed["You"] == ["beret", "sunglasses"]
    removed = stage.set_prop("ada", "wizard_hat")
    assert removed["Ada"] == ["glasses"]

    everyone = stage.set_prop("all", "beanie", action="add")
    assert everyone["You"] == ["sunglasses", "beanie"]
    assert everyone["Ada"] == ["glasses", "beanie"]
    assert everyone["Bea"] == ["beanie"]
    cleared = stage.set_prop("You", "glasses", action="clear")
    assert cleared["You"] == ["beanie"]
    assert stage.set_prop("me", action="clear")["You"] == []
    assert stage.set_prop("Ada", "hat", action="clear")["Ada"] == ["glasses"]

    with pytest.raises(ValueError, match="unknown stage target"):
        stage.set_prop("Nope", "hat")
    with pytest.raises(ValueError, match="unknown stage prop"):
        stage.set_prop("Ada", "crown")

    schema = stage.prop_tool_definition()
    assert schema["function"]["name"] == "set_stage_prop"
    targets = schema["function"]["parameters"]["properties"]["target"]["enum"]
    assert targets == ["You", "Ada", "Bea", "all"]
    assert stage.call_prop_tool({"target": "Bea", "prop": "sunglasses", "action": "add"})["Bea"] == [
        "beanie",
        "sunglasses",
    ]


def test_gesture_tokens_match_mediapipe_labels() -> None:
    assert canonical_gesture("Thumb_Up") == "thumb_up"
    assert canonical_gesture("i_love_you") == "i_love_you"
    assert gesture_utterance("ILoveYou") == "[gesture: i_love_you]"
    assert set(GESTURE_NAMES) == {
        "open_palm",
        "closed_fist",
        "thumb_up",
        "thumb_down",
        "pointing_up",
        "victory",
        "i_love_you",
    }
    token = gesture_utterance("Open_Palm")
    assert has_speech_words(token)
    assert normalize_transcript(token, ["Ada", "Bea", "Cal"]) == token
    with pytest.raises(ValueError, match="unknown gesture"):
        canonical_gesture("wave")


async def test_bound_gesture_is_a_user_utterance() -> None:
    from voice_llm.chorus import _bind_stage_gestures
    from voice_llm.listen import UserEvent

    stage = FaceStage(["Ada"])
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    _bind_stage_gestures(stage, events)
    assert stage.on_gesture is not None
    stage.on_gesture("[gesture: thumb_up]")
    event = await asyncio.wait_for(events.get(), timeout=1)
    assert event == UserEvent("utterance", text="[gesture: thumb_up]", source="gesture")


def test_gesture_post_emits_a_chat_token() -> None:
    stage = FaceStage(["Ada"])
    seen: list[str] = []
    stage.on_gesture = seen.append
    status, content_type, body = stage.handle_post("/gesture", b'{"gesture":"Thumb_Down"}')
    assert status == 200
    assert content_type.startswith("application/json")
    assert json.loads(body) == {"gesture": "thumb_down", "text": "[gesture: thumb_down]"}
    assert seen == ["[gesture: thumb_down]"]

    missing, _, error = stage.handle_post("/gesture", b'{"gesture":"clap"}')
    assert missing == 400
    assert "unknown gesture" in json.loads(error)["error"]
    assert stage.handle_post("/gesture", b"{")[0] == 400
    assert seen == ["[gesture: thumb_down]"]


def test_gesture_post_over_http() -> None:
    import urllib.error
    import urllib.request

    stage = FaceStage(["Cal"])
    seen: list[str] = []
    stage.on_gesture = seen.append
    base_url = stage.start(open_browser=False)
    try:
        request = urllib.request.Request(
            f"{base_url}gesture",
            data=b'{"gesture":"Victory"}',
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            payload = json.loads(response.read())
        assert response.status == 200
        assert payload["text"] == "[gesture: victory]"
        assert seen == ["[gesture: victory]"]

        rejected = urllib.request.Request(
            f"{base_url}gesture",
            data=b'{"gesture":"clap"}',
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(rejected)
        assert caught.value.code == 400
    finally:
        stage.close()


def test_props_post_updates_the_snapshot() -> None:
    stage = FaceStage(["Ada"], {"Ada": ["hat"]})
    status, content_type, body = stage.handle_post(
        "/props",
        b'{"target":"me","prop":"top_hat","action":"add"}',
    )
    assert status == 200
    assert content_type.startswith("application/json")
    payload = json.loads(body)
    assert payload["you"]["props"] == ["top_hat"]
    assert payload["heads"][0]["props"] == ["hat"]

    missing, _, error = stage.handle_post("/props", b'{"target":"Nope","prop":"hat"}')
    assert missing == 400
    assert "unknown stage target" in json.loads(error)["error"]
    assert stage.handle_post("/props", b"{")[0] == 400
    assert stage.handle_post("/other", b"{}")[0] == 404


def test_props_post_over_http() -> None:
    import urllib.error
    import urllib.request

    stage = FaceStage(["Cal"], camera=True)
    base_url = stage.start(open_browser=False)
    try:
        request = urllib.request.Request(
            f"{base_url}props",
            data=b'{"target":"Cal","prop":"beret"}',
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            payload = json.loads(response.read())
        assert response.status == 200
        assert payload["heads"][0]["props"] == ["beret"]
        assert payload["camera"] is True

        rejected = urllib.request.Request(
            f"{base_url}props",
            data=b'{"target":"Cal","prop":"crown"}',
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(rejected)
        assert caught.value.code == 400
    finally:
        stage.close()


def test_stage_starts_at_cambridge_river_with_camera_and_gestures_off() -> None:
    stage = FaceStage(["Ada"], camera=True, gestures=False, place="cambridge_river")
    snap = stage.snapshot()
    assert snap["camera"] is True
    assert snap["gestures"] is False
    assert snap["place"]["id"] == "cambridge_river"
    assert snap["place"]["url"] == "/places/cambridge_river.jpg"
    assert stage.current_place() == "cambridge_river"


def test_stage_camera_config_and_flags(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        '[stage]\ncamera = true\n\n[[stage.props]]\nname = "You"\nprop = "beret"\n'
    )
    config = load_config(path, tmp_path)
    assert config.stage_camera is True
    assert ("You", "beret") in config.stage_props

    enabled, _topic, _limit = parse_args(["--camera"])
    assert enabled.stage_camera is True
    disabled, _topic, _limit = parse_args(["--camera", "--no-camera"])
    assert disabled.stage_camera is False

    opening = tmp_path / "opening.toml"
    opening.write_text(
        '[stage]\ncamera = true\ngestures = false\nplace = "cambridge_river"\n'
    )
    opened = load_config(opening, tmp_path)
    assert opened.stage_camera is True
    assert opened.stage_gestures is False
    assert opened.stage_place == "cambridge_river"

    bare = tmp_path / "bare.toml"
    bare.write_text("[stage]\nenabled = true\n")
    defaults = load_config(bare, tmp_path)
    assert defaults.stage_camera is False
    assert defaults.stage_gestures is False
    assert defaults.stage_place == "studio"

    missing = tmp_path / "missing-place.toml"
    missing.write_text('[stage]\nplace = "not_a_place"\n')
    with pytest.raises(ValueError, match="unknown stage place"):
        load_config(missing, tmp_path)


def test_no_stage_flag_disables_the_page() -> None:
    config, _topic, _limit = parse_args(["--no-stage"])
    assert config.stage_enabled is False
    enabled, _topic, _limit = parse_args([])
    assert enabled.stage_enabled is True
    assert ("Ada", "hat") in enabled.stage_props
    assert ("Bea", "glasses") in enabled.stage_props


class _RecordingStage(FaceStage):
    def __init__(self, names: list[str]) -> None:
        super().__init__(names, {"Ada": ["hat"]})
        self.events: list[tuple[float, float, str]] | None = None

    def schedule(self, name: str, events) -> None:
        self.events = [
            (item[1], item[2], item[0].viseme)
            for item in events
        ]
        super().schedule(name, events)


@pytest.mark.asyncio
async def test_cue_delay_matches_audio_already_queued() -> None:
    """The second phoneme waits out queued audio, output latency, and its own start."""
    tone = samples_to_wav(np.full(SAMPLE_RATE // 2, 0.2, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada"], open_stream=False)
    mixer.enqueue_wav("Ada", tone)
    stage = _RecordingStage(["Ada"])
    utterance = Utterance("Ada")
    utterance.clips.put_nowait(tone)
    utterance.clips.put_nowait(None)
    utterance.cues.put_nowait(
        MouthPlan(
            "calm",
            1.1,
            (
                VisemeSpan("oh", 0.0, 0.25),
                VisemeSpan("mm", 0.25, 0.25),
            ),
            (("hello", 0.0), ("there", 0.25)),
        )
    )
    utterance.cues.put_nowait(None)

    task = asyncio.create_task(
        _play_utterance(utterance, lambda _wav: None, mixer=mixer, stage=stage)
    )
    deadline = time.monotonic() + 2
    while stage.events is None and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert stage.events is not None
    latency = mixer.output_latency()
    first, second = stage.events
    assert first[0] == pytest.approx(0.5 + latency)
    assert first[2] == "oh"
    assert second[0] == pytest.approx(0.5 + latency + 0.25)
    assert second[1] == pytest.approx(0.25)
    assert second[2] == "mm"
    assert mixer.queued_seconds("Ada") == pytest.approx(1.0)
    snap = stage.snapshot()
    assert snap["heads"][0]["viseme"] == "rest"
    assert [word["text"] for word in snap["captions"]] == ["hello", "there"]
    assert snap["captions"][0]["t"] == pytest.approx(0.5 + latency, abs=0.08)
    assert snap["captions"][1]["t"] == pytest.approx(0.5 + latency + 0.25, abs=0.08)

    while not task.done():
        mixer.mix_block(16384)
        await asyncio.sleep(0)
    await task
    stage.close()


def test_stage_streams_large_vrms_without_enobufs(tmp_path) -> None:
    import errno
    import io
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from voice_llm.faces import _write_http_body

    # 1. Verify _write_http_body chunks writes and retries transient macOS ENOBUFS (Errno 55)
    sink = io.BytesIO()
    flaky_calls = 0

    class _FlakyWriter:
        def write(self, data: memoryview) -> int:
            nonlocal flaky_calls
            assert len(data) <= 65536
            flaky_calls += 1
            if flaky_calls in (2, 5):
                raise OSError(errno.ENOBUFS, "No buffer space available")
            return sink.write(data)

        def flush(self) -> None:
            sink.flush()

    payload = bytes(range(256)) * 1024  # 256 KiB
    _write_http_body(_FlakyWriter(), payload)
    assert sink.getvalue() == payload
    assert flaky_calls >= 6

    # 2. Verify concurrent multi-megabyte HTTP VRM fetches succeed end-to-end
    big_vrm = b"glTF" + (b"\x01\x02\x03\x04" * (4 * 1024 * 1024))  # ~16 MiB
    (tmp_path / "big.vrm").write_bytes(big_vrm)
    stage = FaceStage(
        ["Ada", "Bea", "Cal"],
        models=["big.vrm", "big.vrm", "big.vrm"],
        root=tmp_path,
        vrm_dir=tmp_path / "cache",
    )
    base_url = stage.start(open_browser=False)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            fetches = [
                pool.submit(lambda idx=i: urllib.request.urlopen(f"{base_url}models/{idx}.vrm").read())
                for i in range(3)
            ]
            for fut in fetches:
                assert fut.result() == big_vrm
    finally:
        stage.close()


def test_stage_ar_glasses_track_human_face_in_meters_and_3d() -> None:
    import math
    import re
    import subprocess
    from pathlib import Path

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if not jsc.is_file():
        pytest.skip("macOS JavaScriptCore CLI not available")

    html = (Path(__file__).resolve().parents[1] / "voice_llm" / "stage.html").read_text()
    module_match = re.search(r'<script type="module">(.*)</script>', html, re.S)
    assert module_match is not None
    module_body = re.sub(r"^\s*import\s+.*?;\s*$", "", module_match.group(1), flags=re.M)

    # Extract the real AR functions from stage.html so regressions in stage.html fail this test.
    extracted: list[str] = []
    for fn_name in (
        "round3",
        "landmarkToCamera",
        "toLocalArray",
        "faceDepthFrom",
        "computeHeadBasis",
        "poseFromMatrix",
    ):
        fn_match = re.search(
            rf"(function\s+{fn_name}\s*\([^)]*\)\s*\{{.*?\n    \}})",
            module_body,
            re.S,
        )
        assert fn_match is not None, f"missing {fn_name} in stage.html"
        extracted.append(fn_match.group(1))

    harness = """
    // 1. Verify full stage.html module script parses cleanly.
    new Function(__MODULE_BODY__);

    // 2. Minimal Three.js math equivalents matching THREE r180.
    const THREE = {
      MathUtils: { degToRad: (d) => d * Math.PI / 180 },
      Vector3: class Vector3 {
        constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
        set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
        copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
        clone() { return new Vector3(this.x, this.y, this.z); }
        add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
        sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
        negate() { this.x = -this.x; this.y = -this.y; this.z = -this.z; return this; }
        multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; }
        divideScalar(s) { return this.multiplyScalar(1 / s); }
        addScaledVector(v, s) { this.x += v.x * s; this.y += v.y * s; this.z += v.z * s; return this; }
        dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
        lengthSq() { return this.dot(this); }
        length() { return Math.sqrt(this.lengthSq()); }
        distanceTo(v) { return this.clone().sub(v).length(); }
        normalize() { const l = this.length(); return l > 0 ? this.divideScalar(l) : this; }
        crossVectors(a, b) {
          this.x = a.y * b.z - a.z * b.y;
          this.y = a.z * b.x - a.x * b.z;
          this.z = a.x * b.y - a.y * b.x;
          return this;
        }
        applyQuaternion(q) {
          const vx = this.x, vy = this.y, vz = this.z;
          const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
          const tx = 2 * (qy * vz - qz * vy);
          const ty = 2 * (qz * vx - qx * vz);
          const tz = 2 * (qx * vy - qy * vx);
          this.x = vx + qw * tx + qy * tz - qz * ty;
          this.y = vy + qw * ty + qz * tx - qx * tz;
          this.z = vz + qw * tz + qx * ty - qy * tx;
          return this;
        }
      },
      Matrix4: class Matrix4 {
        constructor() { this.elements = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]; }
        makeBasis(xAxis, yAxis, zAxis) {
          this.elements = [
            xAxis.x, xAxis.y, xAxis.z, 0,
            yAxis.x, yAxis.y, yAxis.z, 0,
            zAxis.x, zAxis.y, zAxis.z, 0,
            0, 0, 0, 1
          ];
          return this;
        }
        fromArray(array) {
          this.elements = Array.from(array);
          return this;
        }
        decompose(position, quaternion, scale) {
          const te = this.elements;
          const sx = Math.hypot(te[0], te[1], te[2]) || 1;
          const sy = Math.hypot(te[4], te[5], te[6]) || 1;
          const sz = Math.hypot(te[8], te[9], te[10]) || 1;
          position.set(te[12], te[13], te[14]);
          scale.set(sx, sy, sz);
          const rot = new Matrix4();
          const e = te.slice();
          e[0] /= sx; e[1] /= sx; e[2] /= sx;
          e[4] /= sy; e[5] /= sy; e[6] /= sy;
          e[8] /= sz; e[9] /= sz; e[10] /= sz;
          rot.elements = e;
          quaternion.setFromRotationMatrix(rot);
          return this;
        }
      },
      Quaternion: class Quaternion {
        constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
        copy(q) { this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w; return this; }
        invert() { this.x = -this.x; this.y = -this.y; this.z = -this.z; return this; }
        normalize() {
          const l = Math.hypot(this.x, this.y, this.z, this.w) || 1;
          this.x /= l; this.y /= l; this.z /= l; this.w /= l;
          return this;
        }
        setFromRotationMatrix(m) {
          const te = m.elements;
          const m11 = te[0], m12 = te[4], m13 = te[8];
          const m21 = te[1], m22 = te[5], m23 = te[9];
          const m31 = te[2], m32 = te[6], m33 = te[10];
          const trace = m11 + m22 + m33;
          if (trace > 0) {
            const s = 0.5 / Math.sqrt(trace + 1.0);
            this.w = 0.25 / s;
            this.x = (m32 - m23) * s;
            this.y = (m13 - m31) * s;
            this.z = (m21 - m12) * s;
          } else if (m11 > m22 && m11 > m33) {
            const s = 2.0 * Math.sqrt(1.0 + m11 - m22 - m33);
            this.w = (m32 - m23) / s;
            this.x = 0.25 * s;
            this.y = (m12 + m21) / s;
            this.z = (m13 + m31) / s;
          } else if (m22 > m33) {
            const s = 2.0 * Math.sqrt(1.0 + m22 - m11 - m33);
            this.w = (m13 - m31) / s;
            this.x = (m12 + m21) / s;
            this.y = 0.25 * s;
            this.z = (m23 + m32) / s;
          } else {
            const s = 2.0 * Math.sqrt(1.0 + m33 - m11 - m22);
            this.w = (m21 - m12) / s;
            this.x = (m13 + m31) / s;
            this.y = (m23 + m32) / s;
            this.z = 0.25 * s;
          }
          return this;
        }
      }
    };

    const arCamera = { fov: 63, aspect: 4 / 3, near: 0.01, far: 100 };
    const _nose = new THREE.Vector3();
    const _crown = new THREE.Vector3();
    const _leftEar = new THREE.Vector3();
    const _rightEar = new THREE.Vector3();
    const _eyeMid = new THREE.Vector3();
    const _eyeTmp = new THREE.Vector3();
    const _earSpan = new THREE.Vector3();
    const _upSpan = new THREE.Vector3();
    const _axisZ = new THREE.Vector3();
    const _axisY = new THREE.Vector3();
    const _axisX = new THREE.Vector3();
    const _basis = new THREE.Matrix4();
    const _mpMat = new THREE.Matrix4();
    const _matPos = new THREE.Vector3();
    const _matScale = new THREE.Vector3();
    const _targetQuat = new THREE.Quaternion();
    const _inverseQuat = new THREE.Quaternion();
    const _localPoint = new THREE.Vector3();

    __EXTRACTED__

    function runCase(yawDeg, rollDeg, tzCm) {
      const ry = yawDeg * Math.PI / 180;
      const rz = rollDeg * Math.PI / 180;
      const cy = Math.cos(ry), sy = Math.sin(ry);
      const cz = Math.cos(rz), sz = Math.sin(rz);
      // R = Rz * Ry
      const R = [
        [cz * cy, -sz, cz * sy],
        [sz * cy,  cz, sz * sy],
        [-sy,      0,  cy     ],
      ];
      const tan = Math.tan(arCamera.fov * Math.PI / 360);
      const vw = 2 * Math.abs(tzCm) * tan * arCamera.aspect;
      const canon = {
        10:  [ 0.000, 8.262,  4.482],
        168: [ 0.000, 3.271,  5.236],
        33:  [-4.446, 2.664,  3.173],
        133: [-1.856, 2.585,  3.758],
        263: [ 4.446, 2.664,  3.173],
        362: [ 1.856, 2.585,  3.758],
        127: [-7.743, 2.365, -2.005],
        356: [ 7.743, 2.365, -2.005],
      };
      const lms = new Array(363).fill({ x: 0.5, y: 0.5, z: 0 });
      Object.keys(canon).forEach((k) => {
        const v = canon[k];
        const px = R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2];
        const py = R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2];
        const pz = R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2] + tzCm;
        lms[Number(k)] = {
          x: 0.5 + px / (2 * Math.abs(pz) * tan * arCamera.aspect),
          y: 0.5 - py / (2 * Math.abs(pz) * tan),
          z: (tzCm - pz) / vw,
        };
      });
      const result = {
        faceLandmarks: [lms],
        facialTransformationMatrixes: [{
          data: [
            R[0][0], R[1][0], R[2][0], 0,
            R[0][1], R[1][1], R[2][1], 0,
            R[0][2], R[1][2], R[2][2], 0,
            0, 0, tzCm, 1,
          ]
        }],
      };
      const faceZ = faceDepthFrom(result);
      landmarkToCamera(lms[168], faceZ, _nose);
      landmarkToCamera(lms[10], faceZ, _crown);
      landmarkToCamera(lms[127], faceZ, _leftEar);
      landmarkToCamera(lms[356], faceZ, _rightEar);
      const width = _leftEar.distanceTo(_rightEar);
      _eyeMid.set(0, 0, 0);
      [33, 133, 263, 362].forEach((idx) => {
        landmarkToCamera(lms[idx], faceZ, _eyeTmp);
        _eyeMid.add(_eyeTmp);
      });
      _eyeMid.multiplyScalar(0.25);
      _earSpan.copy(_rightEar).sub(_leftEar);
      _upSpan.copy(_crown).sub(_nose);
      computeHeadBasis(result, _earSpan, _upSpan);
      const eyeLocal = toLocalArray(_eyeMid, _nose, _targetQuat, width);
      const leftEarLocal = toLocalArray(_leftEar, _nose, _targetQuat, width);
      const rightEarLocal = toLocalArray(_rightEar, _nose, _targetQuat, width);
      return {
        faceZ,
        noseZ: _nose.z,
        width,
        quat: [_targetQuat.x, _targetQuat.y, _targetQuat.z, _targetQuat.w],
        eyeLocal,
        bridgeY: round3(eyeLocal[1] - 0.1) + 0.1,
        leftEarLocal,
        rightEarLocal,
      };
    }

    function rotation(yawDeg, pitchDeg, rollDeg) {
      const ry = yawDeg * Math.PI / 180;
      const rx = pitchDeg * Math.PI / 180;
      const rz = rollDeg * Math.PI / 180;
      const cy = Math.cos(ry), sy = Math.sin(ry);
      const cx = Math.cos(rx), sx = Math.sin(rx);
      const cz = Math.cos(rz), sz = Math.sin(rz);
      const ryM = [
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy],
      ];
      const rxM = [
        [1, 0, 0],
        [0, cx, -sx],
        [0, sx, cx],
      ];
      const rzM = [
        [cz, -sz, 0],
        [sz, cz, 0],
        [0, 0, 1],
      ];
      function mul(a, b) {
        const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
          }
        }
        return out;
      }
      return mul(rzM, mul(rxM, ryM));
    }

    function poseCase(yawDeg, pitchDeg, rollDeg, tzCm) {
      poseFromMatrix.ratio = 1;
      const R = rotation(yawDeg, pitchDeg, rollDeg);
      const result = {
        facialTransformationMatrixes: [{
          data: [
            R[0][0], R[1][0], R[2][0], 0,
            R[0][1], R[1][1], R[2][1], 0,
            R[0][2], R[1][2], R[2][2], 0,
            0, 0, tzCm, 1,
          ],
        }],
      };
      const pos = new THREE.Vector3();
      const quat = new THREE.Quaternion();
      const width = poseFromMatrix(result, pos, quat);
      return {
        width,
        pos: [pos.x, pos.y, pos.z],
        quat: [quat.x, quat.y, quat.z, quat.w],
      };
    }

    print(JSON.stringify({
      frontal: runCase(0, 0, -50),
      rolled: runCase(0, 30, -50),
      yawed: runCase(34, 0, -50),
      pose: {
        frontal: poseCase(0, 0, 0, -50),
        rolled: poseCase(0, 0, 30, -50),
        yawed: poseCase(34, 0, 0, -50),
        pitched: poseCase(0, 20, 0, -50),
      },
    }));
    """
    script = harness.replace("__MODULE_BODY__", json.dumps(module_body)).replace(
        "__EXTRACTED__", "\n\n".join(extracted)
    )
    proc = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip())

    # Frontal at 50 cm: depth is in meters (-0.50 m, well inside [0.01, 100]), not -50!
    frontal = out["frontal"]
    assert frontal["faceZ"] == pytest.approx(-0.5)
    assert -1.0 < frontal["noseZ"] < -0.1
    assert frontal["width"] == pytest.approx(0.1549, abs=0.005)
    assert math.hypot(*frontal["quat"]) == pytest.approx(1.0, abs=1e-6)
    # Ears sit behind nose (-Z), so glasses temple arms go backward toward ears.
    assert frontal["leftEarLocal"][2] < -0.35
    assert frontal["rightEarLocal"][2] < -0.35
    # Glasses ring Y matches actual human eye level (~-0.042), not forehead (+0.10).
    assert frontal["bridgeY"] == pytest.approx(frontal["eyeLocal"][1], abs=1e-3)
    assert -0.08 < frontal["bridgeY"] < 0.0

    # Roll and yaw actually rotate userRig (previously qz was identically 0 and yaw ignored).
    rolled = out["rolled"]
    assert rolled["quat"][2] == pytest.approx(math.sin(math.radians(15)), abs=0.02)
    yawed = out["yawed"]
    assert yawed["quat"][1] == pytest.approx(math.sin(math.radians(17)), abs=0.02)

    pose = out["pose"]
    widths = [pose[name]["width"] for name in ("frontal", "rolled", "yawed", "pitched")]
    assert widths == pytest.approx([0.15486, 0.15486, 0.15486, 0.15486], abs=1e-6)
    for name in ("frontal", "rolled", "yawed", "pitched"):
        assert math.hypot(*pose[name]["quat"]) == pytest.approx(1.0, abs=1e-6)

    nose = (0.0, 0.03271, 0.05236)
    def expect(yaw_deg: float, pitch_deg: float, roll_deg: float) -> tuple[float, float, float]:
        ry, rx, rz = (math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg))
        cy, sy = math.cos(ry), math.sin(ry)
        cx, sx = math.cos(rx), math.sin(rx)
        cz, sz = math.cos(rz), math.sin(rz)
        # R = Rz * Rx * Ry, then column-vector, plus camera translation (0, 0, -0.5).
        x, y, z = nose
        x, z = cy * x + sy * z, -sy * x + cy * z
        y, z = cx * y - sx * z, sx * y + cx * z
        x, y = cz * x - sz * y, sz * x + cz * y
        return (x, y, z - 0.5)

    assert pose["frontal"]["pos"] == pytest.approx(expect(0, 0, 0), abs=1e-5)
    assert pose["rolled"]["pos"] == pytest.approx(expect(0, 0, 30), abs=1e-5)
    assert pose["yawed"]["pos"] == pytest.approx(expect(34, 0, 0), abs=1e-5)
    assert pose["pitched"]["pos"] == pytest.approx(expect(0, 20, 0), abs=1e-5)
    assert pose["frontal"]["quat"][3] == pytest.approx(1.0, abs=1e-6)
    assert pose["rolled"]["quat"][2] == pytest.approx(math.sin(math.radians(15)), abs=1e-5)
    assert pose["yawed"]["quat"][1] == pytest.approx(math.sin(math.radians(17)), abs=1e-5)
    assert pose["pitched"]["quat"][0] == pytest.approx(math.sin(math.radians(10)), abs=1e-5)


def test_fixed_port_reuse_and_tab_poll_skips_opening_new_browser_tab(monkeypatch) -> None:
    import socket
    import threading
    import urllib.request
    import webbrowser

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        chosen_port = probe.getsockname()[1]

    opened_urls: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened_urls.append(url) or True)

    stage1 = FaceStage(["Ada", "Bea"], port=chosen_port)
    try:
        # Simulate an already-open browser tab polling /state within reuse_wait_sec.
        def poll_soon() -> None:
            time.sleep(0.05)
            urllib.request.urlopen(f"http://127.0.0.1:{chosen_port}/state", timeout=1.0).read()

        t = threading.Thread(target=poll_soon, daemon=True)
        t.start()
        url1 = stage1.start(open_browser=True, reuse_wait_sec=0.35)
        t.join(timeout=1.0)
        assert url1 == f"http://127.0.0.1:{chosen_port}/"
        assert opened_urls == []
        boot1 = stage1.snapshot()["boot_id"]
    finally:
        stage1.close()

    # Restart on the same fixed port with no open tab polling -> opens browser once with new boot_id.
    stage2 = FaceStage(["Ada", "Bea"], port=chosen_port)
    try:
        url2 = stage2.start(open_browser=True, reuse_wait_sec=0.05)
        assert url2 == f"http://127.0.0.1:{chosen_port}/"
        assert opened_urls == [url2]
        boot2 = stage2.snapshot()["boot_id"]
        assert boot2 and boot2 != boot1
    finally:
        stage2.close()


def test_custom_vrm_upload_persists_across_restarts_and_resets(tmp_path) -> None:
    vrm_dir = tmp_path / "vrm_cache"
    default_glb = b"glTF" + (b"\x02\x00\x00\x00" + b"\x10\x00\x00\x00" + b"DEFAULT")
    custom_glb = b"glTF" + (b"\x02\x00\x00\x00" + b"\x14\x00\x00\x00" + b"CUSTOM_AVATAR")
    base_file = tmp_path / "base.vrm"
    base_file.write_bytes(default_glb)

    stage = FaceStage(["Ada", "Bea"], vrm_dir=vrm_dir)
    # Reject invalid non-GLB bytes.
    bad_status, _, _ = stage.handle_post("/models/0", b"not-a-glb")
    assert bad_status == 400

    status, _, raw = stage.handle_post("/models/0", custom_glb)
    assert status == 200
    snap = json.loads(raw)
    assert snap["heads"][0]["custom_model"] is True
    assert snap["heads"][0]["model"].startswith("/models/0.vrm?v=")
    assert (vrm_dir / "custom_0.vrm").read_bytes() == custom_glb

    get_status, ctype, served = stage.handle("/models/0.vrm")
    assert get_status == 200
    assert ctype == "model/gltf-binary"
    assert served == custom_glb

    # A brand new FaceStage pointed at the same vrm_dir restores custom_0.vrm automatically.
    restarted = FaceStage(["Ada", "Bea"], vrm_dir=vrm_dir)
    assert restarted.snapshot()["heads"][0]["custom_model"] is True
    assert restarted.handle("/models/0.vrm")[2] == custom_glb

    # Reset restores default catalog model and removes custom_0.vrm.
    rst_status, _, rst_raw = restarted.handle_post("/models/0/reset", b"{}")
    assert rst_status == 200
    assert json.loads(rst_raw)["heads"][0]["custom_model"] is False
    assert not (vrm_dir / "custom_0.vrm").exists()


def test_stage_web_chat_hush_and_mic_routes(tmp_path) -> None:
    events: list[tuple[str, str]] = []
    stage = FaceStage(["Ada", "Bea"], chat_dir=tmp_path / "chats")
    stage.chats.new_chat()
    stage.on_chat = lambda kind, text: events.append((kind, text))

    status, _, raw = stage.handle_post("/chat", json.dumps({"text": "  Hello   Chorus! "}).encode())
    assert status == 200
    assert events[-1] == ("utterance", "Hello Chorus!")
    assert json.loads(raw)["user_text"] == "Hello Chorus!"

    status, _, _ = stage.handle_post("/chat/hush", b"{}")
    assert status == 200
    assert events[-1] == ("hush", "")

    status, _, raw = stage.handle_post("/chat/pause", b"{}")
    assert status == 200
    paused = json.loads(raw)
    assert paused["paused"] is True
    assert paused["pause_gen"] == 1
    assert events[-1] == ("pause", "1:1")
    status, _, raw = stage.handle_post("/chat/pause", b"{}")
    assert status == 200
    resumed = json.loads(raw)
    assert resumed["paused"] is False
    assert resumed["pause_gen"] == 2
    assert events[-1] == ("pause", "2:0")

    status, _, raw = stage.handle_post("/chat/pause", b'{"hold": false}')
    assert status == 200
    again = json.loads(raw)
    assert again["paused"] is False
    assert again["pause_gen"] == 3
    assert events[-1] == ("pause", "3:0")
    status, _, raw = stage.handle_post("/chat/pause", b'{"hold": true}')
    assert json.loads(raw)["paused"] is True
    status, _, raw = stage.handle_post("/chat/pause", b'{"hold": false}')
    assert json.loads(raw)["paused"] is False

    status, _, raw = stage.handle_post("/mic", b'{"mode": "auto"}')
    assert status == 200
    assert json.loads(raw)["mic"]["mode"] == "auto"

    status, _, raw = stage.handle_post("/mic/ptt", b'{"active": true}')
    assert status == 200
    snap = json.loads(raw)
    assert snap["mic"]["ptt_active"] is True
    assert snap["listening"] is True

    status, _, raw = stage.handle_post("/mic/ptt", b'{"active": false}')
    assert status == 200
    snap = json.loads(raw)
    assert snap["mic"]["ptt_active"] is False
    assert snap["listening"] is False



