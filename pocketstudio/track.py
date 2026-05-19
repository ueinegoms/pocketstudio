"""Track data model — pure data, no audio dependencies."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


# Automation event: (sample_position, parameter_name, value)
AutoEvent = Tuple[int, str, float]


@dataclass
class Track:
    idx: int                              # 0-4
    # Audio data: list of float32 mono arrays appended during recording.
    # Concatenated into _audio on stop_recording().
    _chunks: List[np.ndarray] = field(default_factory=list, repr=False)
    _audio: np.ndarray = field(default=None, repr=False)

    start_sample: int = 0
    end_sample: int = 0                   # 0 means "use full length"

    volume: float = 1.0
    muted: bool = False

    # Automation events sorted by sample_pos
    automation: List[AutoEvent] = field(default_factory=list)

    # ------------------------------------------------------------------ audio

    def append_chunk(self, chunk: np.ndarray) -> None:
        """Called from audio thread — chunk is float32 mono 1-D."""
        self._chunks.append(chunk.copy())

    def finalize(self) -> None:
        """Concatenate chunks into a single array. Call after recording stops."""
        if self._chunks:
            self._audio = np.concatenate(self._chunks)
            self._chunks = []
        if self._audio is None:
            self._audio = np.zeros(0, dtype=np.float32)
        # Reset end marker to full length
        self.end_sample = len(self._audio)
        if self.start_sample >= self.end_sample:
            self.start_sample = 0

    def clear(self) -> None:
        self._chunks = []
        self._audio = None
        self.start_sample = 0
        self.end_sample = 0
        self.automation = []

    @property
    def audio(self) -> np.ndarray:
        if self._audio is None:
            return np.zeros(0, dtype=np.float32)
        return self._audio

    @property
    def has_audio(self) -> bool:
        return self._audio is not None and len(self._audio) > 0

    @property
    def active_length(self) -> int:
        end = self.end_sample if self.end_sample > 0 else len(self.audio)
        return max(0, end - self.start_sample)

    def get_slice(self, pos: int, length: int) -> np.ndarray:
        """
        Return length samples starting at pos relative to start_sample.
        Zero-pads if out of bounds. pos is absolute sample position in playback.
        """
        audio = self.audio
        if len(audio) == 0:
            return np.zeros(length, dtype=np.float32)

        end = self.end_sample if self.end_sample > 0 else len(audio)
        active = audio[self.start_sample:end]
        active_len = len(active)
        if active_len == 0:
            return np.zeros(length, dtype=np.float32)

        rel = pos % active_len  # looping
        out = np.zeros(length, dtype=np.float32)
        n = min(length, active_len - rel)
        out[:n] = active[rel:rel + n]
        if n < length:
            wrap = length - n
            out[n:n + min(wrap, active_len)] = active[:min(wrap, active_len)]
        return out

    # ---------------------------------------------------------------- automation

    def record_event(self, sample_pos: int, param: str, value: float) -> None:
        self.automation.append((sample_pos, param, value))

    def sort_automation(self) -> None:
        self.automation.sort(key=lambda e: e[0])

    def get_param_at(self, sample_pos: int, param: str, default: float) -> float:
        """Return interpolated param value at sample_pos."""
        events = [(s, v) for s, p, v in self.automation if p == param]
        if not events:
            return default
        # find surrounding events
        before = [(s, v) for s, v in events if s <= sample_pos]
        after = [(s, v) for s, v in events if s > sample_pos]
        if not before:
            return after[0][1] if after else default
        if not after:
            return before[-1][1]
        s0, v0 = before[-1]
        s1, v1 = after[0]
        if s1 == s0:
            return v1
        t = (sample_pos - s0) / (s1 - s0)
        return float(v0 + t * (v1 - v0))


def make_tracks(n: int = 5) -> List[Track]:
    return [Track(idx=i) for i in range(n)]
