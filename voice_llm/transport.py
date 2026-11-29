"""Sample-accurate multi-channel song transport and playhead word truncation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Literal

from voice_llm.markup import parse_sing
from voice_llm.sing import BEAT_SECONDS, SAMPLE_RATE, Take, VisemeSpan, note_hz, pitch_ratio

DEFAULT_BEATS_PER_BAR = 4.0
DEFAULT_PRE_ROLL_SEC = 0.22
_TRAILING_CUT_PUNCT = " ,;:-—"


@dataclass(frozen=True)
class ClipMeta:
    """Text and proportional word timing attached to one queued mixer clip."""

    text: str
    kind: Literal["speech", "rap", "sing", "rest"]
    duration: float
    word_starts: tuple[tuple[str, float], ...] = ()
    note_token: str | None = None
    bar: int | None = None


def build_clip_meta(
    take: Take,
    duration: float,
    spans: Sequence[VisemeSpan] = (),
    *,
    note_token: str | None = None,
    bar: int | None = None,
) -> ClipMeta:
    """Attach word onset estimates to ``take`` so mid-clip drops know what was heard."""
    if take.style == "rest":
        return ClipMeta("_", "rest", duration, (), note_token=note_token, bar=bar)
    kind: Literal["speech", "rap", "sing", "rest"] = (
        "sing" if take.style == "sing" else ("rap" if take.style == "rap" else "speech")
    )
    words = [word for word in take.text.split() if word]
    if not words or duration <= 0.0:
        return ClipMeta(take.text, kind, max(0.0, duration), (), note_token=note_token, bar=bar)

    active_start = spans[0].start if spans else 0.0
    active_end = (spans[-1].start + spans[-1].duration) if spans else duration
    active_span = max(0.02, min(duration, active_end) - max(0.0, active_start))

    weights = [max(1, sum(1 for ch in w if ch.isalnum())) for w in words]
    total_w = float(sum(weights))
    cursor = max(0.0, active_start)
    word_starts: list[tuple[str, float]] = []
    for word, weight in zip(words, weights, strict=True):
        word_starts.append((word, cursor))
        cursor += active_span * (weight / total_w)

    return ClipMeta(
        text=take.text,
        kind=kind,
        duration=duration,
        word_starts=tuple(word_starts),
        note_token=note_token,
        bar=bar,
    )


def truncate_played_clips(
    clips: Sequence[tuple[ClipMeta, float | None]],
) -> tuple[str, bool]:
    """Rebuild spoken/rapped/sung text from clips up to the exact audio playhead.

    ``played_seconds`` is ``None`` for clips that played to completion, or a
    non-negative float from ``VoiceMixer.drop_channel`` for interrupted/unstarted clips.
    Returns ``(audible_text, was_interrupted)``.
    """
    spoken_parts: list[str] = []
    was_cut = False
    active_mode: str | None = None

    def close_mode() -> None:
        nonlocal active_mode
        if active_mode == "sing":
            spoken_parts.append("[/sing]")
        elif active_mode == "rap":
            spoken_parts.append("[/rap]")
        active_mode = None

    for meta, played_sec in clips:
        if meta.kind == "rest":
            if played_sec is not None and played_sec < meta.duration * 0.90:
                was_cut = True
                break
            if meta.note_token and active_mode == "sing":
                spoken_parts.append(f" {meta.note_token}")
            continue

        completed = played_sec is None or (
            meta.duration > 0.0 and played_sec >= meta.duration * 0.92
        )
        if not completed:
            was_cut = True
            heard_sec = max(0.0, float(played_sec or 0.0))
            if heard_sec < 0.04:
                break
            if meta.kind == "sing":
                if heard_sec >= min(0.10, meta.duration * 0.35):
                    token = meta.note_token or meta.text
                    if active_mode != "sing":
                        close_mode()
                        if spoken_parts:
                            spoken_parts.append(" ")
                        open_tag = f"[sing bar={meta.bar}]" if meta.bar else "[sing]"
                        spoken_parts.append(open_tag + token)
                        active_mode = "sing"
                    else:
                        spoken_parts.append(" " + token)
                break

            heard_words = [
                word for word, onset in meta.word_starts if onset <= heard_sec - 0.015
            ]
            if not heard_words and meta.word_starts and heard_sec >= 0.07:
                heard_words = [meta.word_starts[0][0]]
            if heard_words:
                partial = " ".join(heard_words).rstrip(_TRAILING_CUT_PUNCT) + "—"
                if meta.kind == "rap":
                    if active_mode != "rap":
                        close_mode()
                        if spoken_parts:
                            spoken_parts.append(" ")
                        spoken_parts.append("[rap]" + partial)
                        active_mode = "rap"
                    else:
                        spoken_parts.append(" / " + partial)
                else:
                    close_mode()
                    if spoken_parts:
                        spoken_parts.append(" ")
                    spoken_parts.append(partial)
            elif spoken_parts and meta.kind == "speech" and active_mode is None:
                spoken_parts[-1] = spoken_parts[-1].rstrip(_TRAILING_CUT_PUNCT) + "—"
            break

        # Completed clip
        if meta.kind == "sing":
            token = meta.note_token or meta.text
            open_tag = f"[sing bar={meta.bar}]" if meta.bar else "[sing]"
            if active_mode != "sing":
                close_mode()
                if spoken_parts:
                    spoken_parts.append(" ")
                spoken_parts.append(open_tag + token)
                active_mode = "sing"
            else:
                spoken_parts.append(" " + token)
        elif meta.kind == "rap":
            if active_mode != "rap":
                close_mode()
                if spoken_parts:
                    spoken_parts.append(" ")
                spoken_parts.append("[rap]" + meta.text)
                active_mode = "rap"
            else:
                spoken_parts.append(" / " + meta.text)
        else:
            close_mode()
            if spoken_parts:
                spoken_parts.append(" ")
            spoken_parts.append(meta.text)

    close_mode()
    return "".join(spoken_parts).strip(), was_cut


def plan_bar_takes(
    body: str,
    *,
    beat_seconds: float = BEAT_SECONDS,
    beats_per_bar: float | None = DEFAULT_BEATS_PER_BAR,
    sample_rate: int = SAMPLE_RATE,
    ensemble: bool = True,
) -> list[tuple[Take, str]]:
    """Plan ``(Take, raw_token)`` pairs with zero cumulative sample drift across a bar.

    When ``beats_per_bar`` is set and ``body`` is shorter than a full bar (for
    example 3.5 beats in 4/4), a trailing rest ``Take`` pads out the remaining
    subdivision so subsequent bars stay locked to the downbeat.
    """
    parsed = parse_sing(body)
    if not parsed:
        return []

    pitched_hz = [note_hz(note) for _syl, note, beats in parsed if beats > 0 and note != "R"]
    bar_pitch_mul = (
        0.5
        if pitched_hz and max(pitched_hz) > 370.0 and min(pitched_hz) * 0.5 >= 110.0
        else 1.0
    )

    planned: list[tuple[Take, str]] = []
    cum_beats = 0.0
    prev_samples = 0

    for syllable, note, beats in parsed:
        if beats <= 0:
            continue
        cum_beats += beats
        target_samples = max(prev_samples + 1, int(round(cum_beats * beat_seconds * sample_rate)))
        exact_seconds = (target_samples - prev_samples) / float(sample_rate)
        prev_samples = target_samples
        beat_str = f"{beats:g}"
        if note == "R":
            planned.append(
                (Take("_", None, exact_seconds, style="rest", ensemble=ensemble), f"_(R,{beat_str})")
            )
        else:
            planned.append(
                (
                    Take(
                        syllable,
                        pitch_ratio(note_hz(note) * bar_pitch_mul),
                        exact_seconds,
                        style="sing",
                        ensemble=ensemble,
                    ),
                    f"{syllable}({note},{beat_str})",
                )
            )

    if beats_per_bar is not None and beats_per_bar > 0 and cum_beats > 0:
        rem = cum_beats % beats_per_bar
        if rem > 1e-4 and (beats_per_bar - rem) > 1e-4:
            pad_beats = beats_per_bar - rem
            cum_beats += pad_beats
            target_samples = max(
                prev_samples + 1,
                int(round(cum_beats * beat_seconds * sample_rate)),
            )
            pad_sec = (target_samples - prev_samples) / float(sample_rate)
            planned.append(
                (
                    Take("_", None, pad_sec, style="rest", ensemble=ensemble),
                    f"_(R,{pad_beats:g})",
                )
            )

    return planned


class SongTransport:
    """Shared bar/beat sample clock aligning multi-channel ``[sing]`` entries."""

    def __init__(
        self,
        *,
        beat_seconds: float = BEAT_SECONDS,
        beats_per_bar: float = DEFAULT_BEATS_PER_BAR,
        pre_roll_sec: float = DEFAULT_PRE_ROLL_SEC,
    ) -> None:
        self.beat_seconds = beat_seconds
        self.beats_per_bar = beats_per_bar
        self.pre_roll_sec = pre_roll_sec
        self._lock = Lock()
        self._epoch_sample: int | None = None
        self._sample_rate: int = SAMPLE_RATE
        self._max_bar: int = 0
        self._next_auto_bar: dict[str, int] = {}

    @property
    def active(self) -> bool:
        with self._lock:
            return self._epoch_sample is not None

    def bar_samples(self, sample_rate: int) -> int:
        return max(1, int(round(self.beats_per_bar * self.beat_seconds * sample_rate)))

    def _sync_rate_locked(self, sample_rate: int) -> None:
        if sample_rate <= 0 or sample_rate == self._sample_rate:
            return
        if self._epoch_sample is not None:
            ratio = sample_rate / float(self._sample_rate)
            self._epoch_sample = int(round(self._epoch_sample * ratio))
        self._sample_rate = sample_rate

    def reset(self) -> None:
        with self._lock:
            self._epoch_sample = None
            self._max_bar = 0
            self._next_auto_bar.clear()

    def maybe_expire(self, mixer_frame: int, sample_rate: int) -> bool:
        """Reset transport if the last scheduled bar has already played out."""
        with self._lock:
            if self._epoch_sample is None:
                return False
            self._sync_rate_locked(sample_rate)
            end_sample = self._epoch_sample + self._max_bar * self.bar_samples(sample_rate)
            if self._max_bar > 0 and mixer_frame >= end_sample:
                self._epoch_sample = None
                self._max_bar = 0
                self._next_auto_bar.clear()
                return True
            return False

    def current_bar(self, mixer_frame: int, sample_rate: int) -> int | None:
        with self._lock:
            if self._epoch_sample is None:
                return None
            self._sync_rate_locked(sample_rate)
            if mixer_frame <= self._epoch_sample:
                return 1
            elapsed = mixer_frame - self._epoch_sample
            bar = 1 + (elapsed // self.bar_samples(sample_rate))
            if self._max_bar > 0 and bar > self._max_bar:
                return None
            return int(bar)

    def schedule_bar(
        self,
        speaker: str,
        bar: int | None,
        *,
        bars_spanned: int = 1,
        mixer_frame: int,
        sample_rate: int,
        after_sample: int | None = None,
    ) -> tuple[int, int]:
        """Return ``(resolved_bar, start_sample)`` on ``VoiceMixer``'s sample clock."""
        with self._lock:
            self._sync_rate_locked(sample_rate)
            bar_len = self.bar_samples(sample_rate)
            if self._epoch_sample is None:
                lead_in = mixer_frame + int(round(self.pre_roll_sec * sample_rate))
                self._epoch_sample = max(lead_in, after_sample or 0)

            if bar is not None and bar >= 1:
                resolved = bar
            else:
                prev = self._next_auto_bar.get(speaker)
                if prev is not None:
                    resolved = prev
                elif mixer_frame <= self._epoch_sample:
                    resolved = 1
                else:
                    # Late unnumbered entry snaps cleanly to the next upcoming bar boundary.
                    elapsed = mixer_frame - self._epoch_sample
                    resolved = 2 + int(elapsed // bar_len)

            start = self._epoch_sample + (resolved - 1) * bar_len
            span = max(1, int(bars_spanned))
            self._next_auto_bar[speaker] = resolved + span
            self._max_bar = max(self._max_bar, resolved + span - 1)
            return resolved, start
