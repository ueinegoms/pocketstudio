"""Audio engine — sounddevice duplex stream, state machine, recording & playback.

States
------
  IDLE       : stream open, silence out
  RECORDING  : capture input → track buffer, monitor through FX
  PLAYING    : mix all tracks through their FX chains → output
  EDIT_START : loop a short window around track.start_sample (live preview)

Flags (independent of state)
----
  monitoring        : when True, feeds mic input to output (additive with PLAYING)
  automation_enabled: when True, replay recorded automation events during playback

Thread model
------------
  Audio callback runs in PortAudio C thread.
  UI thread only touches:
    • engine.state  (read-only in callback)
    • engine.selected_track  (read-only in callback)
    • track.start_sample / track.end_sample  (int assignment is atomic in CPython)
    • fx_chain._queue  (deque, thread-safe append/popleft)
    • engine._cmd_queue  (deque of (cmd, *args) for state transitions)
"""
from __future__ import annotations

import collections
import threading
import numpy as np
import sounddevice as sd
from typing import Deque, List, Optional, Tuple

from .track import Track, make_tracks
from .fx_chain import FXChain


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_RATE   = 48000
BLOCK_SIZE    = 256      # ~5.3 ms per callback
NUM_TRACKS    = 5
MONITOR_VOL   = 0.7      # input monitor level while recording
PREVIEW_LEN_S = 0.5      # seconds to loop for start-point preview

# States
IDLE       = "IDLE"
RECORDING  = "RECORDING"
PLAYING    = "PLAYING"
EDIT_START = "EDIT_START"
# (MONITORING is no longer a state — it is engine.monitoring bool flag)
MONITORING = "MONITORING"   # kept for backwards compat, not used internally


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class AudioEngine:
    def __init__(self) -> None:
        self.tracks:    List[Track]    = make_tracks(NUM_TRACKS)
        self.fx:        List[FXChain]  = [FXChain(SAMPLE_RATE) for _ in range(NUM_TRACKS)]

        self.state:           str = IDLE
        self.selected_track:  int = 0     # 0-4

        # Additive flags (independent of state)
        self.monitoring: bool = False  # feed mic to output

        # Playback position (in samples, relative to track start_sample)
        self._playhead: int = 0

        # sample counter — incremented by callback, read by UI for automation timestamps
        self._sample_counter: int = 0

        # Command queue: UI → audio thread
        # Each item: (command_name, *args)
        self._cmd_queue: Deque[tuple] = collections.deque()

        # Waveform monitor: audio thread pushes latest block for UI to draw
        # deque(maxlen) keeps only the freshest N blocks (ring-buffer behaviour)
        self.monitor_buf: Deque[np.ndarray] = collections.deque(maxlen=64)

        self._stream: Optional[sd.Stream] = None

    # ---------------------------------------------------------------- control
    # All these are called from the UI thread.

    def start(self) -> None:
        """Open the stream. Call once at app startup."""
        # 'pulse' is the PipeWire PulseAudio compatibility layer — the only
        # device that reliably fires duplex callbacks on this system.
        # 'default' / 'pipewire' ALSA devices silently drop callbacks.
        self._stream = sd.Stream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype='float32',
            device='pulse',
            channels=(1, 2),          # 1-ch in, 2-ch out
            latency='low',
            callback=self._callback,
        )
        self._stream.start()

    def stop_stream(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def cmd_monitor(self) -> None:
        """Toggle input monitoring (additive — can be active during playback)."""
        self._cmd_queue.append(('monitor',))

    def cmd_record(self, track_idx: int) -> None:
        self._cmd_queue.append(('record', track_idx))

    def cmd_play(self) -> None:
        self._cmd_queue.append(('play',))

    def cmd_stop(self) -> None:
        self._cmd_queue.append(('stop',))

    def cmd_edit_start(self, track_idx: int) -> None:
        self._cmd_queue.append(('edit_start', track_idx))

    @property
    def sample_counter(self) -> int:
        return self._sample_counter

    @property
    def playhead(self) -> int:
        return self._playhead

    # ---------------------------------------------------------------- callback
    # Runs in PortAudio C thread. Keep it lean — no Python allocation,
    # no file I/O, no print().

    def _callback(
        self,
        indata:  np.ndarray,   # (BLOCK_SIZE, 1)  float32
        outdata: np.ndarray,   # (BLOCK_SIZE, 2)  float32
        frames:  int,
        time,
        status,
    ) -> None:
        outdata.fill(0)

        # --- drain command queue (state transitions) ---
        while self._cmd_queue:
            cmd = self._cmd_queue.popleft()
            self._handle_cmd(cmd)

        mono_in = indata[:, 0]   # 1-D view

        if self.state == RECORDING:
            self._do_record(mono_in, frames, outdata)
        elif self.state in (PLAYING, EDIT_START):
            self._do_play(frames, outdata)

        # Monitoring passthrough — additive, works alongside any non-recording state
        if self.monitoring and self.state != RECORDING:
            if self.state == IDLE:
                # Full FX passthrough so the user can hear themselves + tweak knobs
                self._do_monitor(mono_in, outdata)
            else:
                # During playback: dry passthrough to avoid double-processing FX chain
                mon = mono_in * MONITOR_VOL
                outdata[:, 0] += mon
                outdata[:, 1] += mon
                np.clip(outdata, -1.0, 1.0, out=outdata)

        # push waveform snapshot for UI (non-blocking — deque is thread safe)
        self.monitor_buf.append(outdata[:, 0].copy())

        self._sample_counter += frames

    def _handle_cmd(self, cmd: tuple) -> None:
        name = cmd[0]
        if name == 'monitor':
            self.monitoring = not self.monitoring

        elif name == 'record':
            tidx = cmd[1]
            # clear old data and fx queue
            self.tracks[tidx].clear()
            # reset FX state on track being overwritten (drain old queue)
            while self.fx[tidx]._queue:
                self.fx[tidx]._queue.popleft()
            self.selected_track = tidx
            self.state = RECORDING
            self._sample_counter = 0

        elif name == 'play':
            # finalize any track that has pending chunks (shouldn't happen, but safe)
            for t in self.tracks:
                if t._chunks:
                    t.finalize()
            self._playhead = 0
            self.state = PLAYING

        elif name == 'stop':
            if self.state == RECORDING:
                t = self.tracks[self.selected_track]
                t.finalize()
            # Sort all automation lists so get_param_at interpolates correctly
            # (playback recording may have appended events out of order)
            for t in self.tracks:
                t.sort_automation()
            self.state = IDLE
            self._playhead = 0

        elif name == 'edit_start':
            self.selected_track = cmd[1]
            self.state = EDIT_START
            self._playhead = 0

    def _do_monitor(self, mono_in: np.ndarray, outdata: np.ndarray) -> None:
        """Pass input through selected track's FX chain to output (no recording)."""
        tidx  = self.selected_track
        chain = self.fx[tidx]
        chain.drain_queue()   # still apply knob changes to hear them
        stereo = chain.process(mono_in * MONITOR_VOL)
        np.clip(stereo, -1.0, 1.0, out=stereo)
        outdata[:] = stereo

    def _do_record(self, mono_in: np.ndarray, frames: int, outdata: np.ndarray) -> None:
        tidx  = self.selected_track
        track = self.tracks[tidx]
        chain = self.fx[tidx]

        # Drain FX param queue and log automation events with sample-accurate pos
        for param, value in chain.drain_queue():
            track.record_event(self._sample_counter, param, value)

        # Store dry audio
        track.append_chunk(mono_in)

        # Monitor recording track through its FX
        stereo = chain.process(mono_in * MONITOR_VOL)

        # Mix in all other already-recorded tracks so you hear them while recording
        for other_idx, (other_track, other_chain) in enumerate(
                zip(self.tracks, self.fx)):
            if other_idx == tidx or not other_track.has_audio or other_track.muted:
                continue
            # Apply any pending UI param changes to their chains (but don't log automation)
            other_chain.drain_queue()
            vol   = other_track.volume
            # Use _sample_counter as playhead so other tracks loop from their start
            chunk = other_track.get_slice(self._sample_counter, frames)
            stereo = stereo + other_chain.process(chunk * float(vol))

        np.clip(stereo, -1.0, 1.0, out=stereo)
        outdata[:] = stereo

    def _playhead_record(self, track, param: str, value: float) -> None:
        """Write a live knob event at the current playhead, replacing any existing
        event for the same param within one block so replays don't stutter."""
        ph  = self._playhead
        win = BLOCK_SIZE * 2
        track.automation = [
            e for e in track.automation
            if not (e[1] == param and abs(e[0] - ph) <= win)
        ]
        track.record_event(ph, param, value)

    def _do_play(self, frames: int, outdata: np.ndarray) -> None:
        mix = np.zeros((frames, 2), dtype=np.float32)

        for tidx, (track, chain) in enumerate(zip(self.tracks, self.fx)):
            if not track.has_audio or track.muted:
                continue

            # 1. Replay recorded automation for this playhead position first.
            for param in ('rev_room', 'rev_damp', 'rev_wet',
                          'echo_time', 'echo_fb', 'echo_mix',
                          'cho_rate', 'cho_depth', 'cho_mix',
                          'dist_drive', 'dist_tone', 'dist_mix',
                          'eq_low', 'eq_mid', 'eq_high'):
                val = track.get_param_at(self._playhead, param, chain.get_param(param))
                chain.apply_automation(param, val)

            # 2. Drain live knob changes — these override automation for touched params
            #    AND are written back as new automation events so they persist on replay.
            for param, value in chain.drain_queue():
                # Drop any stale events at the same position to avoid duplicates
                # (keeps the list lean when the user scrubs a knob repeatedly)
                self._playhead_record(track, param, value)

            vol = track.get_param_at(self._playhead, 'volume', track.volume)

            chunk = track.get_slice(self._playhead, frames)
            stereo = chain.process(chunk * float(vol))
            mix += stereo

        # Soft-clip mix
        np.clip(mix, -1.0, 1.0, out=mix)
        outdata[:] = mix
        self._playhead += frames

    # _do_edit_start removed (callback uses _do_play for EDIT_START state)
