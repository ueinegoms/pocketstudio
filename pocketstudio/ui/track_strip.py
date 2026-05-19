"""
Track strip — one row per track in the left column.
Shows: track colour bar, index, REC indicator, volume knob, select highlight.
"""
from __future__ import annotations
import numpy as np
import pygame
from . import theme
from .knob import Knob
from ..audio_engine import AudioEngine, RECORDING, PLAYING


STRIP_H    = 96    # height per track strip
STRIP_X    = 0
STRIP_W    = theme.TRACK_STRIP_W


class TrackStrip:
    _WF_PTS = 80   # downsampled waveform point count for the mini display

    def __init__(self, track_idx: int, engine: AudioEngine) -> None:
        self.idx    = track_idx
        self._eng   = engine
        self._y     = track_idx * STRIP_H

        # Cached mini waveform: recomputed when track audio changes
        self._wf_cache: np.ndarray | None = None
        self._wf_cache_len: int = 0   # len(track.audio) when cache was built

        # Volume knob for this track
        cx = STRIP_X + STRIP_W - 30
        cy = self._y + STRIP_H // 2
        self.vol_knob = Knob(
            cx=cx, cy=cy, radius=16,
            label='VOL', param='volume',
            vmin=0.0, vmax=2.0, default=1.0,
            color=theme.TRACK_COLS[track_idx],
        )
        self.vol_knob.on_change = self._on_volume_change

        # REC button hit area
        rec_x = STRIP_X + 8
        rec_y = self._y + 8
        self._rec_rect = pygame.Rect(rec_x, rec_y, 20, 14)

    # ----------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.vol_knob.handle_event(event):
            return True
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self._rec_rect.collidepoint(event.pos)):
            # Select + start/stop recording
            eng = self._eng
            if eng.state == RECORDING and eng.selected_track == self.idx:
                eng.cmd_stop()
            else:
                if eng.state == RECORDING:
                    eng.cmd_stop()
                eng.cmd_record(self.idx)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            strip_rect = pygame.Rect(STRIP_X, self._y, STRIP_W, STRIP_H)
            if strip_rect.collidepoint(event.pos):
                self._eng.selected_track = self.idx
                return True
        return False

    # ----------------------------------------------------------------- draw

    def draw(self, surf: pygame.Surface) -> None:
        x, y, w, h = STRIP_X, self._y, STRIP_W, STRIP_H
        eng    = self._eng
        track  = eng.tracks[self.idx]
        col    = theme.TRACK_COLS[self.idx]
        active = (eng.selected_track == self.idx)
        recording = (eng.state == RECORDING and eng.selected_track == self.idx)

        # ---- background ----
        bg_col = (30, 30, 40) if active else theme.PANEL
        pygame.draw.rect(surf, bg_col, pygame.Rect(x, y, w, h))
        pygame.draw.rect(surf, theme.BORDER, pygame.Rect(x, y, w, h), 1)

        # ---- left colour bar ----
        pygame.draw.rect(surf, col, pygame.Rect(x, y, 4, h))

        # ---- track number (large) ----
        font_big = theme.get_font(28, bold=True)
        num_surf = font_big.render(str(self.idx + 1), True, col if active else theme.TEXT_DIM)
        surf.blit(num_surf, (x + 12, y + h // 2 - num_surf.get_height() // 2))

        # ---- REC button ----
        rec_col  = theme.RED if recording else (60, 40, 40)
        pygame.draw.rect(surf, rec_col, self._rec_rect, border_radius=3)
        pygame.draw.rect(surf, theme.BORDER, self._rec_rect, 1, border_radius=3)
        rec_label = theme.get_font(9, bold=True).render('REC', True, theme.WHITE)
        surf.blit(rec_label, (self._rec_rect.x + 1, self._rec_rect.y + 2))

        # ---- has-audio indicator: mini waveform ----
        if track.has_audio:
            self._draw_mini_waveform(surf, track, x, y, w, h, col)

        # ---- mute indicator ----
        if track.muted:
            mute_surf = theme.get_font(9).render('MUTE', True, theme.TEXT_DIM)
            surf.blit(mute_surf, (x + 8, y + h - 24))

        # ---- volume knob ----
        self.vol_knob.set_value(track.volume)
        self.vol_knob.draw(surf)

        # ---- active outline ----
        if active:
            pygame.draw.rect(surf, col, pygame.Rect(x, y, w, h), 2)

    # ---------------------------------------------------------------- callbacks

    def _on_volume_change(self, param: str, value: float) -> None:
        eng   = self._eng
        track = eng.tracks[self.idx]
        track.volume = value
        # Queue automation event (will be consumed by audio thread)
        eng.fx[self.idx].queue_param('volume', value)

    # ---------------------------------------------------------------- waveform

    def _get_mini_waveform(self, track) -> np.ndarray:
        """Return cached peak array of length _WF_PTS; recompute if stale."""
        audio_len = len(track.audio)
        if self._wf_cache is None or self._wf_cache_len != audio_len:
            audio = track.audio
            pts   = self._WF_PTS
            step  = max(1, len(audio) // pts)
            count = len(audio) // step
            if count > 0:
                sliced = audio[:count * step].reshape(count, step)
                peaks  = np.max(np.abs(sliced), axis=1)
                # Normalise
                mx = peaks.max()
                if mx > 0:
                    peaks = peaks / mx
            else:
                peaks = np.zeros(pts, dtype=np.float32)
            self._wf_cache = peaks
            self._wf_cache_len = audio_len
        return self._wf_cache

    def _draw_mini_waveform(self, surf, track, x, y, w, h, col) -> None:
        peaks = self._get_mini_waveform(track)
        n     = len(peaks)
        if n == 0:
            return

        # Draw in the bottom 22px of the strip, leaving room for vol knob
        wf_x   = x + 6
        wf_w   = w - 50   # leave space for vol knob on right
        wf_y   = y + h - 22
        wf_h   = 16
        mid    = wf_y + wf_h // 2

        # dim colour version for background strips
        eng    = self._eng
        active = (eng.selected_track == self.idx)
        wf_col = col if active else tuple(max(0, c - 80) for c in col)

        for i, peak in enumerate(peaks):
            px = wf_x + int(i * wf_w / n)
            ph = max(1, int(peak * (wf_h // 2)))
            pygame.draw.line(surf, wf_col, (px, mid - ph), (px, mid + ph), 1)
