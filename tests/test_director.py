import asyncio
import time

import numpy as np
import pytest

from voice_llm.chorus import Agent, UserEvent, parse_args, run_chorus
from voice_llm.config import load_config
from voice_llm.director import (
    align_sung_bar_to_template,
    director_messages,
    parse_director_plan,
    parse_lead_sheet_bar,
    performer_sing_messages,
)
from voice_llm.faces import FaceStage
from voice_llm.provider import Provider
from voice_llm.session import Session
from voice_llm.sing import BEAT_SECONDS, SAMPLE_RATE, Take, VoiceMixer, samples_to_wav
from voice_llm.stage_log import PublicEntry, performer_identity_prompt


def _provider(name: str) -> Provider:
    return Provider(
        name=name,
        base_url="http://127.0.0.1",
        api_key="test",
        model="fake",
        include_stream_usage=False,
        disable_thinking=False,
    )


def _performer(name: str, voice: str, complete, tmp_path) -> Agent:
    roster = ["Ada", "Bea", "Cal"]
    system = performer_identity_prompt("Perform.", name, roster)
    session = Session(
        _provider(name),
        system_prompt=system,
        metrics_path=tmp_path / f"{name}.jsonl",
        complete=complete,
        sing_flush="note",
    )
    return Agent(name, voice, session, system)


def _director_session(complete, tmp_path) -> Session:
    return Session(
        _provider("director"),
        system_prompt="",
        metrics_path=tmp_path / "director.jsonl",
        complete=complete,
    )


def _const_wav(duration_sec: float, amp: float) -> bytes:
    n = max(1, int(round(duration_sec * SAMPLE_RATE)))
    return samples_to_wav(np.full(n, amp, dtype=np.float32), SAMPLE_RATE)


def test_parse_director_plan_and_lead_sheet_resilience():
    names = ["Ada", "Bea", "Cal"]

    # Handles markdown fences + trailing comma
    plan = parse_director_plan(
        '```json\n{"action": "interject", "speaker": "ada", "interjector": "BEA", "cue": "stop her",}\n```',
        names,
        fallback_speaker="Cal",
    )
    assert plan.action == "interject"
    assert plan.speaker == "Ada"
    assert plan.interjector == "Bea"

    # Malformed output falls back gracefully to rotation speaker
    fallback = parse_director_plan("not json at all", names, fallback_speaker="Bea")
    assert fallback.action == "speak"
    assert fallback.speaker == "Bea"

    # Yield disallowed on beat 0 or when can_yield=False
    no_yield = parse_director_plan(
        '{"action": "yield"}',
        names,
        fallback_speaker="Cal",
        can_yield=True,
        beats_since_user=0,
    )
    assert no_yield.action == "speak"
    assert no_yield.speaker == "Cal"

    # Plain words distribute cleanly across 4 beats; off-beat singer durations snap to template
    bar_tmpl = parse_lead_sheet_bar("boughs of holly")
    assert sum(b for _w, b in bar_tmpl) == pytest.approx(4.0)

    snapped = align_sung_bar_to_template(
        [("boughs", "E4", 1.0), ("of", "F4", 1.0), ("holly", "G4", 3.5)],
        [("boughs", 1.0), ("of", 1.0), ("holly", 2.0)],
    )
    assert snapped == [("boughs", "E4", 1.0), ("of", "F4", 1.0), ("holly", "G4", 2.0)]


@pytest.mark.asyncio
async def test_director_speak_wakes_only_selected_girl_and_prefetches_during_playback(tmp_path):
    """Only the chosen speaker is called, and Beat 2 is planned while Beat 1's audio is still playing."""
    called = {"Ada": 0, "Bea": 0, "Cal": 0}
    director_call_times: list[float] = []
    bea_audio_done_at: float = 0.0

    dir_step = 0

    async def director_fn(_prov, _messages, _turn):
        nonlocal dir_step
        dir_step += 1
        director_call_times.append(time.monotonic())
        if dir_step == 1:
            yield '{"action": "speak", "speaker": "Bea", "cue": "explain tuna FMV"}'
        else:
            yield '{"action": "speak", "speaker": "Cal", "cue": "joke about the empty can"}'

    async def ada(_prov, _m, _t):
        called["Ada"] += 1
        yield "Should never be called!"

    async def bea(_prov, _m, _t):
        called["Bea"] += 1
        yield "We report fair market value on payday."

    async def cal(_prov, _m, _t):
        called["Cal"] += 1
        yield "Great, because I already ate the receipt."

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", bea, tmp_path),
        _performer("Cal", "Moira", cal, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    printed: list[str] = []
    chunks = [("You", "How do taxes work on tuna?")]

    def slow_play(_wav: bytes) -> None:
        nonlocal bea_audio_done_at
        time.sleep(0.20)
        if bea_audio_done_at == 0.0:
            bea_audio_done_at = time.monotonic()

    await asyncio.wait_for(
        run_chorus(
            agents,
            chunks,
            director=director,
            synthesize=lambda _take, _v: _const_wav(0.2, 0.3),
            play=slow_play,
            mode="channels",
            show_notes=True,
            write=printed.append,
            max_utterances=2,
        ),
        timeout=5,
    )

    # Zero wasted calls to Ada!
    assert called == {"Ada": 0, "Bea": 1, "Cal": 1}
    assert [s for s, _ in chunks] == ["You", "Bea", "Cal"]
    # Beat 2 Director call started BEFORE Bea's 200ms audio playback finished!
    assert len(director_call_times) == 2
    assert director_call_times[1] < bea_audio_done_at
    assert "[director -> Bea]" in "".join(printed)


@pytest.mark.asyncio
async def test_director_interject_cuts_speaker_politely_and_truncates_transcript(tmp_path):
    """Scheduled interjection cuts off speaker mid-sentence without waking the 3rd girl."""
    cal_called = 0

    async def director_fn(_prov, _m, _t):
        yield '{"action":"interject","speaker":"Ada","interjector":"Bea","after_words":4,"cue":"stop spoiler"}'

    async def ada(_prov, _m, _t):
        yield "We bought him a giant birthday cake. It is hidden inside the garage."

    async def bea(_prov, messages, _t):
        assert "giant birthday cake" in messages[1]["content"]
        yield "Ada, stop spoiling the surprise!"

    async def cal(_prov, _m, _t):
        nonlocal cal_called
        cal_called += 1
        yield "Never called!"

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", bea, tmp_path),
        _performer("Cal", "Moira", cal, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = FaceStage(["Ada", "Bea", "Cal"])
    printed: list[str] = []
    chunks = [("You", "What are you planning?")]
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            mixer.mix_block(1024)
            await asyncio.sleep(0.015)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                director=director,
                synthesize=lambda _take, _v: _const_wav(0.75, 0.4),
                mixer=mixer,
                mode="channels",
                write=printed.append,
                max_utterances=2,
                stage=stage,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    assert cal_called == 0
    ada_line = next(text for speaker, text in chunks if speaker == "Ada")
    bea_line = next(text for speaker, text in chunks if speaker == "Bea")
    assert "garage" not in ada_line
    assert "stop spoiling" in bea_line
    assert "[Ada yielded politely]" in "".join(printed)


@pytest.mark.asyncio
async def test_director_sing_locks_all_three_voices_to_bar_1_despite_network_skew(tmp_path):
    """Bar-1 rendezvous waits for slow network singers so all 3 voices enter on the exact same frame."""

    async def director_fn(_prov, _m, _t):
        yield (
            '{"action":"sing","title":"Deck the Halls","key":"C major",'
            '"bars":["Deck(1) the(1) halls(1) with(1)","boughs(1) of(1) holly(2)"],'
            '"roles":{"Ada":"melody C4-G4","Bea":"high thirds E4-B4","Cal":"bass G3-C4"}}'
        )

    async def ada(_prov, _m, _t):
        # Fast stream (10ms)
        await asyncio.sleep(0.01)
        yield "[sing bar=1]Deck(G4,1) the(F4,1) halls(E4,1) with(D4,1)[/sing] [sing bar=2]boughs(C4,1) of(D4,1) holly(E4,2)[/sing]"

    async def bea(_prov, _m, _t):
        # Medium stream (80ms) + slight beat typo (3 instead of 2) snapped by template!
        await asyncio.sleep(0.08)
        yield "[sing bar=1]Deck(B4,1) the(A4,1) halls(G4,1) with(F4,1)[/sing] [sing bar=2]boughs(E4,1) of(F4,1) holly(G4,3)[/sing]"

    async def cal(_prov, _m, _t):
        # Slow stream (240ms — longer than old 220ms pre-roll!)
        await asyncio.sleep(0.24)
        yield "[sing bar=1]Deck(C4,1) the(B3,1) halls(C4,1) with(G3,1)[/sing] [sing bar=2]boughs(A3,1) of(G3,1) holly(C4,2)[/sing]"

    def fake_synth(take: Take, voice: str) -> bytes:
        dur = take.seconds if take.seconds is not None else 0.2
        # Distinct amplitude per channel: Ada (left=-0.45), Bea (center=0), Cal (right=+0.45)
        amp = 0.5 if voice == "Samantha" else (0.0 if voice == "Cori" else 0.5)
        return _const_wav(dur, amp)

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", bea, tmp_path),
        _performer("Cal", "Moira", cal, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    chunks = [("You", "Sing Deck the Halls!")]
    blocks: list[np.ndarray] = []
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            blocks.append(mixer.mix_block(1024))
            await asyncio.sleep(0.005)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                director=director,
                synthesize=fake_synth,
                mixer=mixer,
                mode="channels",
                write=lambda _s: None,
                max_utterances=3,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    # Bea's holly(G4,3) was snapped cleanly to holly(G4,2)!
    bea_sung = next(text for speaker, text in chunks if speaker == "Bea")
    assert "holly(G4,2)" in bea_sung

    # Verify Ada (panned left) and Cal (panned right, 240ms slower LLM!) started on the EXACT SAME SAMPLE!
    audio = np.concatenate(blocks, axis=0)
    first_left = int(np.flatnonzero(np.abs(audio[:, 0]) > 0.05)[0])
    first_right = int(np.flatnonzero(np.abs(audio[:, 1]) > 0.05)[0])
    assert first_left == first_right
    # And right at that exact start sample, left and right energy match (both Ada and Cal active together!)
    assert abs(float(audio[first_left, 0]) - float(audio[first_right, 1])) < 1e-4


@pytest.mark.asyncio
async def test_director_yield_stops_echo_loops_and_resumes_on_next_user_utterance(tmp_path):
    """Director can yield after wrapping up a thought instead of looping goodnights forever."""
    dir_calls = 0
    paused = asyncio.Event()

    async def director_fn(_prov, messages, _t):
        nonlocal dir_calls
        dir_calls += 1
        user_txt = messages[1]["content"]
        if "Encore!" in user_txt:
            yield '{"action":"speak","speaker":"Bea","cue":"accept encore"}'
            return
        if dir_calls == 1:
            yield '{"action":"speak","speaker":"Ada","cue":"say goodnight once"}'
        else:
            paused.set()
            yield '{"action":"yield","cue":"goodnight landed"}'

    async def ada(_prov, _m, _t):
        yield "Goodnight everyone!"

    async def bea(_prov, _m, _t):
        yield "One more song coming right up!"

    async def cal(_prov, _m, _t):
        yield "Unused"

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", bea, tmp_path),
        _performer("Cal", "Moira", cal, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("You", "Wrap up the show")]

    task = asyncio.create_task(
        run_chorus(
            agents,
            chunks,
            director=director,
            synthesize=lambda _take, _v: _const_wav(0.05, 0.2),
            play=lambda _w: None,
            mode="channels",
            write=lambda _s: None,
            user_events=events,
        )
    )
    await asyncio.wait_for(paused.wait(), timeout=2.0)
    await asyncio.sleep(0.08)
    # Confirm they stopped after ONE goodnight instead of looping!
    assert chunks == [("You", "Wrap up the show"), ("Ada", "Goodnight everyone!")]

    # Now user speaks again -> resumes cleanly, then EOF stops session
    await events.put(UserEvent("utterance", "Encore!"))
    for _ in range(30):
        if ("Bea", "One more song coming right up!") in chunks:
            break
        await asyncio.sleep(0.05)
    await events.put(UserEvent("eof"))
    await asyncio.wait_for(task, timeout=2.0)

    assert ("Bea", "One more song coming right up!") in chunks


@pytest.mark.asyncio
async def test_director_timeout_keeps_user_cue_and_does_not_loop(tmp_path, caplog):
    """A late director still hands the user's line to the next singer, once."""
    ada_calls = 0

    async def director_fn(_prov, _messages, _turn):
        await asyncio.sleep(1)
        yield '{"action":"sing","title":"too late"}'

    async def ada(_prov, messages, _turn):
        nonlocal ada_calls
        ada_calls += 1
        assert "move the stage to Cambridge and then continue" in messages[1]["content"]
        yield "Cambridge it is. King's College, from the top."

    async def silent(_prov, _messages, _turn):
        if False:
            yield ""

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", silent, tmp_path),
        _performer("Cal", "Moira", silent, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    director.first_token_timeout = 0.05
    printed: list[str] = []
    chunks = [("You", "move the stage to Cambridge and then continue")]

    with caplog.at_level("WARNING"):
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                director=director,
                synthesize=lambda _take, _v: _const_wav(0.05, 0.2),
                play=lambda _w: None,
                mode="channels",
                show_notes=True,
                write=printed.append,
                max_utterances=1,
            ),
            timeout=3,
        )

    assert ada_calls == 1
    notes = "".join(printed)
    assert "[director -> Ada] speak — move the stage to Cambridge and then continue" in notes
    assert "director timed out before first token; rotating" in caplog.text
    assert "Traceback" not in caplog.text
    assert ("Ada", "Cambridge it is. King's College, from the top.") in chunks


@pytest.mark.asyncio
async def test_director_timeout_with_empty_reply_yields(tmp_path):
    """When rotation also produces nothing, the show waits instead of retrying Ada."""
    calls = {"director": 0, "Ada": 0}

    async def director_fn(_prov, _messages, _turn):
        calls["director"] += 1
        await asyncio.sleep(1)
        yield "{}"

    async def ada(_prov, _messages, _turn):
        calls["Ada"] += 1
        if False:
            yield ""

    async def silent(_prov, _messages, _turn):
        if False:
            yield ""

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", silent, tmp_path),
        _performer("Cal", "Moira", silent, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    director.first_token_timeout = 0.05
    printed: list[str] = []
    chunks = [("You", "move the stage to Cambridge and then continue")]

    task = asyncio.create_task(
        run_chorus(
            agents,
            chunks,
            director=director,
            synthesize=lambda _take, _v: _const_wav(0.05, 0.2),
            play=lambda _w: None,
            mode="channels",
            show_notes=True,
            write=printed.append,
        )
    )
    for _ in range(40):
        if any("your turn" in piece for piece in printed):
            break
        await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert calls == {"director": 1, "Ada": 1}
    assert any("your turn" in piece for piece in printed)


def test_director_config_cli_and_pure_performer_prompt(tmp_path):
    sys_prompt = performer_identity_prompt("Base.", "Ada", ["Ada", "Bea", "Cal"])
    assert "[note" not in sys_prompt
    assert "[idle]" not in sys_prompt

    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cfg_default, _, _ = parse_args([])
    assert cfg_default.director_enabled is True
    assert cfg_default.director_model == load_config(None, root).director_model

    cfg_custom, _, _ = parse_args(["--director-model", "fast-conductor", "--no-director"])
    assert cfg_custom.director_enabled is False
    assert cfg_custom.director_model == "fast-conductor"

    toml_file = tmp_path / "d.toml"
    toml_file.write_text('[chorus]\ndirector = false\ndirector_model = "mini-dir"\n')
    loaded = load_config(toml_file, tmp_path)
    assert loaded.director_enabled is False
    assert loaded.director_model == "mini-dir"


def test_spaced_lead_sheet_and_continuation_cue_blocks_premature_pause():
    """Real Shchedryk edge cases: space before (beats), (1-2) range, and 'run it again' anti-hang guard."""
    bar1 = parse_lead_sheet_bar("Shchedryk (R,1)Shchedryk (R,1) Shchedryvochka (1-2)")
    bar2 = parse_lead_sheet_bar("Prilo (1) Tila (1) Lesty (1) Wojka (1)")
    assert bar1 == [("Shchedryk", 1.0), ("Shchedryk", 1.0), ("Shchedryvochka", 2.0)]
    assert bar2 == [("Prilo", 1.0), ("Tila", 1.0), ("Lesty", 1.0), ("Wojka", 1.0)]

    # Even if Director outputs yield right after "Run it again from my bar", it must NOT pause!
    recent = [
        PublicEntry("You", "Sing the full song!", 0),
        PublicEntry("Cal", "Run it again from my bar and I'll hold the low end clean.", 1),
        PublicEntry("Bea", "And hold that C sharp on Lesty!", 2),
    ]
    blocked = parse_director_plan(
        '{"action": "yield", "cue": "feedback session concluded"}',
        ["Ada", "Bea", "Cal"],
        fallback_speaker="Ada",
        can_yield=True,
        beats_since_user=2,
        recent_public=recent,
    )
    assert blocked.action == "speak"
    assert blocked.speaker == "Ada"

    # Direct clarifying question to user DOES allow yield so user can answer
    question = [
        PublicEntry("You", "Sing Shchedryk", 0),
        PublicEntry("Ada", "Do you want Ukrainian lyrics or English translation?", 1),
    ]
    allowed = parse_director_plan(
        '{"action": "yield", "cue": "waiting for user clarification"}',
        ["Ada", "Bea", "Cal"],
        fallback_speaker="Bea",
        can_yield=True,
        beats_since_user=1,
        recent_public=question,
    )
    assert allowed.action == "yield"


@pytest.mark.asyncio
async def test_five_turn_lookahead_caps_at_five_ahead_and_barge_in_discards_buffered_turns(tmp_path):
    """Producer generates up to 5 turns ahead of vocalized audio; barge-in drops unplayed turns."""
    generated_turns = 0
    seen_speculative: list[str] = []
    sixth_generated = asyncio.Event()
    order = ["Ada", "Bea", "Cal"]

    dir_step = 0

    async def director_fn(_prov, messages, _t):
        nonlocal dir_step
        pick = order[dir_step % 3]
        dir_step += 1
        if dir_step == 1 and "New topic!" in messages[1]["content"]:
            yield '{"action":"speak","speaker":"Cal","cue":"answer new topic"}'
            return
        if "New topic!" in messages[1]["content"]:
            yield '{"action":"speak","speaker":"Cal","cue":"answer new topic"}'
            return
        yield f'{{"action":"speak","speaker":"{pick}","cue":"turn {dir_step}"}}'

    async def performer_fn(_prov, messages, _t):
        nonlocal generated_turns
        user_prompt = messages[1]["content"]
        if "New topic!" in user_prompt:
            yield "Switching to the new topic right away!"
            return
        generated_turns += 1
        idx = generated_turns
        seen_speculative.append(user_prompt)
        if idx == 6:
            sixth_generated.set()
        yield f"Speculative line number {idx} spoken here."

    agents = [
        _performer("Ada", "Samantha", performer_fn, tmp_path),
        _performer("Bea", "Cori", performer_fn, tmp_path),
        _performer("Cal", "Moira", performer_fn, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    printed: list[str] = []
    chunks = [("You", "Start riffing")]

    # Pump mixer slowly so Turn 1 stays actively playing while Producer fills lookahead buffer!
    pump_fast = False
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            mixer.mix_block(512 if not pump_fast else 4096)
            await asyncio.sleep(0.04 if not pump_fast else 0.005)

    pumper = asyncio.create_task(pump())
    task = asyncio.create_task(
        run_chorus(
            agents,
            chunks,
            director=director,
            synthesize=lambda _take, _v: _const_wav(2.0, 0.3),
            mixer=mixer,
            mode="channels",
            write=printed.append,
            user_events=events,
        )
    )

    try:
        # Wait until Turn 1 (vocalizing) + 5 lookahead turns (Turns 2..6) have generated!
        await asyncio.wait_for(sixth_generated.wait(), timeout=3.0)
        await asyncio.sleep(0.08)

        # 1. Exact cap: 1 playing + 5 ahead = 6 generated; Turn 7 has NOT started!
        assert generated_turns == 6
        assert dir_step == 6

        # 2. Speculative continuity: Turn 6's prompt already saw Turn 5's speculative text!
        assert "Speculative line number 5 spoken here." in seen_speculative[5]

        # 3. Print-on-playback: Turns 2..6 have NOT been printed to terminal or added to chunks!
        terminal_now = "".join(printed)
        assert "Speculative line number 1" in terminal_now
        assert "Speculative line number 2" not in terminal_now
        assert len(chunks) == 1  # Turn 1 still playing!

        # 4. User barges in mid-Turn 1 -> Turns 2..6 are flushed and NEVER enter chunks!
        pump_fast = True
        await events.put(UserEvent("utterance", "New topic!"))
        for _ in range(40):
            if any("Switching to the new topic" in text for _s, text in chunks):
                break
            await asyncio.sleep(0.03)
        await events.put(UserEvent("eof"))
        await asyncio.wait_for(task, timeout=3.0)
    finally:
        stop_pump.set()
        await pumper

    # Unplayed buffered turns 2..6 never leaked into audible transcript!
    for forbidden in ("line number 2", "line number 3", "line number 4", "line number 5", "line number 6"):
        assert all(forbidden not in text for _s, text in chunks)
    assert ("You", "New topic!") in chunks
    assert ("Cal", "Switching to the new topic right away!") in chunks


@pytest.mark.asyncio
async def test_short_note_bars_force_solo_singer_while_long_notes_allow_choir(tmp_path):
    """Short (<1 beat) notes narrow choir roles to a single soloist; long notes keep full choir."""
    names = ["Ada", "Bea", "Cal"]

    # Director prompt explicitly teaches CHOIR (long notes) vs SOLO VERSE (short notes) and bans rap
    dir_sys = director_messages(names, [PublicEntry("You", "Roast this hackathon", 0)])[0]["content"]
    assert "CHOIR" in dir_sys
    assert "SOLO VERSE" in dir_sys
    assert "do not rap" in dir_sys.lower()

    # Short 0.5-beat notes with 3 singers -> automatically narrowed to 1 soloist!
    short_plan = parse_director_plan(
        '{"action":"sing","title":"All Hat","key":"C major",'
        '"bars":["Pass(0.5) the(0.5) slice(1) kill(0.5) the(0.5) slides(1)"],'
        '"roles":{"Ada":"lead melody C4-G4","Bea":"high thirds E4-B4","Cal":"low harmony G3-C4"}}',
        names,
        fallback_speaker="Bea",
    )
    assert list(short_plan.roles.keys()) == ["Ada"]

    # Sustained 2-beat notes -> all 3 choir singers stay active!
    long_plan = parse_director_plan(
        '{"action":"sing","title":"All Hat","key":"C major",'
        '"bars":["All(2) hat(2)","No(2) app(2)"],'
        '"roles":{"Ada":"lead melody C4-G4","Bea":"high thirds E4-B4","Cal":"low harmony G3-C4"}}',
        names,
        fallback_speaker="Bea",
    )
    assert list(long_plan.roles.keys()) == ["Ada", "Bea", "Cal"]

    # Solo vs ensemble prompt framing
    solo_msg = performer_sing_messages(
        "sys", "Bea", [], title="Roast", key="C major",
        bar_templates=[[("Built", 1.0), ("no", 1.0), ("app", 2.0)]],
        role="solo melody", ensemble=False,
    )[1]["content"]
    choir_msg = performer_sing_messages(
        "sys", "Bea", [], title="Roast", key="C major",
        bar_templates=[[("All", 2.0), ("hat", 2.0)]],
        role="high thirds", ensemble=True,
    )[1]["content"]
    assert "Solo vocal verse" in solo_msg
    assert "Ensemble choir song" in choir_msg

    # End-to-end: solo verse beat wakes ONLY Bea, then choir hook wakes all 3!
    called = {"Ada": 0, "Bea": 0, "Cal": 0}
    step = 0

    async def director_fn(_prov, _m, _t):
        nonlocal step
        step += 1
        if step == 1:
            yield (
                '{"action":"sing","title":"All Hat","key":"C major",'
                '"bars":["Yall(0.5) built(0.5) zero(1) working(1) code(1)"],'
                '"roles":{"Bea":"solo melody C4-G4","Ada":"off","Cal":"off"}}'
            )
        else:
            yield (
                '{"action":"sing","title":"All Hat","key":"C major",'
                '"bars":["All(2) hat(2)","No(2) app(2)"],'
                '"roles":{"Ada":"lead C4-G4","Bea":"thirds E4-B4","Cal":"low G3-C4"}}'
            )

    async def make_singer(who: str, note: str):
        called[who] += 1
        if step >= 1 and called[who] == 1 and who == "Bea":
            yield f"[sing bar=1]Yall({note},0.5) built({note},0.5) zero({note},1) working({note},1) code({note},1)[/sing]"
            return
        yield f"[sing bar=1]All({note},2) hat({note},2)[/sing] [sing bar=2]No({note},2) app({note},2)[/sing]"

    async def ada(_p, _m, _t):
        async for c in make_singer("Ada", "E4"):
            yield c

    async def bea(_p, _m, _t):
        async for c in make_singer("Bea", "G4"):
            yield c

    async def cal(_p, _m, _t):
        async for c in make_singer("Cal", "C4"):
            yield c

    agents = [
        _performer("Ada", "Samantha", ada, tmp_path),
        _performer("Bea", "Cori", bea, tmp_path),
        _performer("Cal", "Moira", cal, tmp_path),
    ]
    director = _director_session(director_fn, tmp_path)
    chunks = [("You", "Sing a country roast!")]

    await asyncio.wait_for(
        run_chorus(
            agents,
            chunks,
            director=director,
            synthesize=lambda _take, _v: _const_wav(0.05, 0.3),
            play=lambda _w: None,
            mode="channels",
            write=lambda _s: None,
            max_utterances=4,  # 1 solo utterance (Bea) + 3 choir utterances (Ada, Bea, Cal)
        ),
        timeout=5,
    )

    assert called == {"Ada": 1, "Bea": 2, "Cal": 1}
    assert [s for s, _ in chunks] == ["You", "Bea", "Ada", "Bea", "Cal"]


