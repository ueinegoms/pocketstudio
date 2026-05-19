"""
Waveform view with draggable start/end handles.

Features
--------
- Draws downsampled waveform for a Track
- Orange left handle  = start_sample  (dragging triggers EDIT_START preview)
- Orange right handle = end_sample
- Handle drag uses raw pixel mapping to sample position
- Live monitor waveform drawn on top when recording/playing
"""
from __future__ import annotations
import numpy as np
import pygame
from . import theme
from ..audio_engine import AudioEngine, EDIT_START

HANDLE_W  = 6
HANDLE_H  = 20
DOWNSAMPLE_PTS = 512
WAVEFORM_DISPLAY_H = 80   # pixels tall for waveform within view


class WaveformView:
    def __init__(self, x: int, y: int, w: int, h: int, engine: AudioEngine) -> None:
        self.rect   = pygame.Rect(x, y, w, h)
        self._engine = engine

        self._drag_start = False
        self._drag_end   = False

        # live monitor ring (from engine.monitor_buf)
        self._live_pts: list = []

    # ----------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event) -> bool:
        track = self._engine.tracks[self._engine.selected_track]
        if not track.has_audio:
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            if self._start_handle_rect(track).collidepoint(pos):
                self._drag_start = True
                return True
            if self._end_handle_rect(track).collidepoint(pos):
                self._drag_end = True
                return True

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self._drag_start or self._drag_end:
                self._drag_start = self._drag_end = False
                # If we were dragging start, stop preview
                if self._engine.state == EDIT_START:
                    self._engine.cmd_stop()
                return True

        if event.type == pygame.MOUSEMOTION:
            if self._drag_start:
                s = self._px_to_sample(event.pos[0], track)
                end = track.end_sample if track.end_sample > 0 else len(track.audio)
                track.start_sample = max(0, min(s, end - 256))
                # trigger live preview
                if self._engine.state != EDIT_START:
                    self._engine.cmd_edit_start(self._engine.selected_track)
                return True
            if self._drag_end:
                s = self._px_to_sample(event.pos[0], track)
                track.end_sample = max(track.start_sample + 256, min(s, len(track.audio)))
                return True

        return False

    # ----------------------------------------------------------------- draw

    def draw(self, surf: pygame.Surface) -> None:
        x, y, w, h = self.rect
        # background
        pygame.draw.rect(surf, theme.PANEL_DARK, self.rect)
        pygame.draw.rect(surf, theme.BORDER, self.rect, 1)

        engine = self._engine
        track  = engine.tracks[engine.selected_track]

        if track.has_audio:
            self._draw_waveform(surf, track)
            self._draw_handles(surf, track)

        self._draw_live_monitor(surf)
        self._draw_playhead(surf, track)

    def _draw_waveform(self, surf: pygame.Surface, track) -> None:
        x, y, w, h = self.rect
        audio = track.audio
        if len(audio) == 0:
            return

        # downsample
        step = max(1, len(audio) // DOWNSAMPLE_PTS)
        pts_count = len(audio) // step
        samples = audio[:pts_count * step].reshape(pts_count, step)
        peaks   = np.max(np.abs(samples), axis=1)

        mid    = y + h // 2
        amp    = (h // 2 - 10) * 0.8

        # dim region outside start/end
        end_s = track.end_sample if track.end_sample > 0 else len(audio)
        start_px = self._sample_to_px(track.start_sample, track)
        end_px   = self._sample_to_px(end_s, track)

        for i, peak in enumerate(peaks):
            px = x + int(i * w / pts_count)
            ph = int(peak * amp)
            in_range = start_px <= px <= end_px
            color = theme.LCD if in_range else theme.LCD_DIM
            if ph > 0:
                pygame.draw.line(surf, color, (px, mid - ph), (px, mid + ph), 1)

        # centre line
        pygame.draw.line(surf, theme.BORDER, (x, y + h // 2), (x + w, y + h // 2), 1)

    def _draw_handles(self, surf: pygame.Surface, track) -> None:
        sr = self._start_handle_rect(track)
        er = self._end_handle_rect(track)

        # shaded overlay between handles
        x, y, w, h = self.rect
        end_s = track.end_sample if track.end_sample > 0 else len(track.audio)
        spy = self._sample_to_px(track.start_sample, track)
        epy = self._sample_to_px(end_s, track)
        overlay = pygame.Surface((max(1, epy - spy), h), pygame.SRCALPHA)
        overlay.fill((255, 102, 0, 20))
        surf.blit(overlay, (spy, y))

        for rect, label in [(sr, 'S'), (er, 'E')]:
            pygame.draw.rect(surf, theme.ACCENT, rect)
            pygame.draw.rect(surf, theme.WHITE, rect, 1)
            font  = theme.get_font(9, bold=True)
            lsurf = font.render(label, True, theme.BG)
            surf.blit(lsurf, (rect.x + 1, rect.y + 4))

    def _draw_live_monitor(self, surf: pygame.Surface) -> None:
        engine = self._engine
        x, y, w, h = self.rect
        mid = y + h // 2

        # Drain monitor buf into a flat array (width samples)
        chunks = list(engine.monitor_buf)
        if not chunks:
            return
        flat = np.concatenate(chunks)
        if len(flat) < 2:
            return
        # Downsample to display width
        step = max(1, len(flat) // w)
        flat = flat[::step][:w]
        n = len(flat)

        amp = (h // 2 - 10) * 0.5
        xs  = x + (np.arange(n) * w / n).astype(int)
        ys  = (mid - flat * amp).astype(int)
        pts = list(zip(xs.tolist(), ys.tolist()))

        if len(pts) >= 2:
            pygame.draw.lines(surf, theme.ACCENT, False, pts, 1)

    def _draw_playhead(self, surf: pygame.Surface, track) -> None:
        from ..audio_engine import PLAYING, EDIT_START
        engine = self._engine
        if engine.state not in (PLAYING, EDIT_START) or not track.has_audio:
            return
        x, y, w, h = self.rect
        total  = len(track.audio)
        if total == 0:
            return
        end_s  = track.end_sample if track.end_sample > 0 else total
        active = end_s - track.start_sample
        if active <= 0:
            return
        # Map playback position to the same absolute-audio pixel space that
        # the waveform and handles use, so the playhead starts at the S marker.
        rel        = engine.playhead % active
        abs_sample = track.start_sample + rel
        px         = x + int(abs_sample * w / total)
        pygame.draw.line(surf, theme.WHITE, (px, y), (px, y + h), 1)

    # ---------------------------------------------------------------- helpers

    def _sample_to_px(self, sample: int, track) -> int:
        x, _, w, _ = self.rect
        total = len(track.audio)
        if total == 0:
            return x
        return x + int(sample * w / total)

    def _px_to_sample(self, px: int, track) -> int:
        x, _, w, _ = self.rect
        total = len(track.audio)
        if w == 0:
            return 0
        return int(max(0, min(total, (px - x) * total / w)))

    def _start_handle_rect(self, track) -> pygame.Rect:
        px = self._sample_to_px(track.start_sample, track)
        _, y, _, h = self.rect
        return pygame.Rect(px - HANDLE_W // 2, y + h // 2 - HANDLE_H // 2, HANDLE_W, HANDLE_H)

    def _end_handle_rect(self, track) -> pygame.Rect:
        end_s = track.end_sample if track.end_sample > 0 else len(track.audio)
        px    = self._sample_to_px(end_s, track)
        _, y, _, h = self.rect
        return pygame.Rect(px - HANDLE_W // 2, y + h // 2 - HANDLE_H // 2, HANDLE_W, HANDLE_H)
