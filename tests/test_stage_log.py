from voice_llm.stage_log import (
    ChannelView,
    StageLog,
    channel_identity_prompt,
    channel_turn_messages,
    collision_reflex_messages,
)


def test_directed_notes_stay_private_and_never_evict_public_turns():
    chunks = [("You", "Write me a surprise song!"), ("Ada", "Hold on!")]
    log = StageLog(chunks, ["Ada", "Bea", "Cal"])

    # 15 backstage notes must NEVER evict "You: Write me a surprise song!" from max_turns=4
    for i in range(15):
        log.add_note("Ada", f"draft step {i}", targets=("Bea",))
    log.add_note("Cal", "Ready on bass!", targets=None)

    bea_notes = log.visible_notes_for("Bea")
    cal_notes = log.visible_notes_for("Cal")
    assert any("draft step 14" in n.text for n in bea_notes)
    assert all("draft step" not in n.text for n in cal_notes)
    assert any("Ready on bass!" in n.text for n in cal_notes)

    sys_prompt = channel_identity_prompt("Base.", "Cal", ["Ada", "Bea", "Cal"])
    assert "low harmony" in sys_prompt
    assert "G3–D4" in sys_prompt

    msgs = channel_turn_messages(
        sys_prompt,
        "Cal",
        log,
        [
            ChannelView("Ada", "speaking", "Hold on—"),
            ChannelView("Bea", "idle"),
            ChannelView("Cal", "idle"),
        ],
        max_turns=4,
    )
    user_body = msgs[1]["content"]
    assert "You: Write me a surprise song!" in user_body
    assert "draft step" not in user_body
    assert "[note Cal -> all] Ready on bass!" in user_body
    assert 'Ada: SPEAKING: "Hold on—"' in user_body


def test_update_public_mutates_chunks_in_place_on_interruption():
    chunks = [("Topic", "party")]
    log = StageLog(chunks, ["Ada", "Bea"])
    entry_id = log.add_public("Ada", "We hid the cake inside the pantry.")
    assert chunks[-1] == ("Ada", "We hid the cake inside the pantry.")

    log.update_public(entry_id, "We hid the cake—", interrupted=True)
    assert chunks[-1] == ("Ada", "We hid the cake—")
    assert log.public_entries[entry_id].interrupted is True


def test_archive_song_notes_clears_broadcast_song_scratchpad_but_keeps_secrets():
    chunks = [("You", "Sing!")]
    log = StageLog(chunks, ["Ada", "Bea", "Cal"])
    log.add_note("Ada", "SONG 4 bars C major bar1=la(C4,4)", targets=None)
    log.add_note("Ada", "Pretend you forgot his name", targets=("Bea",))
    assert len(log.visible_notes_for("Bea")) == 2

    log.archive_song_notes()
    bea_after = log.visible_notes_for("Bea")
    assert [n.text for n in bea_after] == ["Pretend you forgot his name"]


def test_collision_reflex_messages_include_heard_and_queued_text():
    msgs = collision_reflex_messages(
        "Ada",
        heard_so_far="We hid the—",
        queued_ahead="birthday gift in the closet.",
        interjector="Bea",
        interjector_preview="ADA STOP TALKING!",
    )
    assert "[hold]" in msgs[0]["content"]
    assert "[drop]" in msgs[0]["content"]
    assert "birthday gift" in msgs[1]["content"]
    assert "ADA STOP TALKING!" in msgs[1]["content"]
    assert "politeness" in msgs[0]["content"]
    assert "Decision ([drop] to politely yield, or [hold]):" in msgs[1]["content"]


def test_channel_turn_messages_discourage_speech_pileups_especially_third_voice():
    log = StageLog([("You", "Taxes?")], ["Ada", "Bea", "Cal"])
    sys_prompt = channel_identity_prompt("Base.", "Cal", ["Ada", "Bea", "Cal"])
    assert "Never jump in 3rd on speech" in sys_prompt
    assert "Get silent if interrupted" in sys_prompt

    # 1 speaker talking -> polite [idle] default unless genuinely interjecting or singing
    one_talking = channel_turn_messages(
        sys_prompt,
        "Cal",
        log,
        [
            ChannelView("Ada", "speaking", "Let me explain"),
            ChannelView("Bea", "idle"),
            ChannelView("Cal", "idle"),
        ],
        max_turns=4,
    )[1]["content"]
    assert "do NOT jump in to speak unless you really need to interject" in one_talking

    # 2 speakers talking -> strong warning against jumping in 3rd
    two_talking = channel_turn_messages(
        sys_prompt,
        "Cal",
        log,
        [
            ChannelView("Ada", "speaking", "Let me explain"),
            ChannelView("Bea", "speaking", "Wait a second"),
            ChannelView("Cal", "idle"),
        ],
        max_turns=4,
    )[1]["content"]
    assert "2 speakers are ALREADY talking at once" in two_talking
    assert "jumping in 3rd" in two_talking

    # Singing active -> invites joining harmony
    singing = channel_turn_messages(
        sys_prompt,
        "Cal",
        log,
        [
            ChannelView("Ada", "singing", "sun is up", bar=1),
            ChannelView("Bea", "idle"),
            ChannelView("Cal", "idle"),
        ],
        max_turns=4,
        active_song_bar=1,
    )[1]["content"]
    assert "join in harmony" in singing
