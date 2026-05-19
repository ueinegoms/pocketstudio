"""
PocketStudio — main entry point.

Layout (800 × 600)
------------------
  [Track strips | Waveform view          | FX panel]
  [             | Bottom bar: transport  |          ]

Keyboard shortcuts
------------------
  SPACE   — toggle play / stop
  R       — record selected track
  1-5     — select track
  M       — mute/unmute selected track
  ESC     — stop
"""
from __future__ import annotations
import os
import sys
import json
import zipfile
import io
import subprocess
import tempfile
import numpy as np

# Disable pygame mixer before any pygame import
os.environ['SDL_AUDIODRIVER'] = 'dummy'

import pygame

# Re-enable proper SDL audio for display only — we use sounddevice for audio
# (setting SDL_AUDIODRIVER=dummy prevents pygame from touching the audio device)

from .audio_engine import AudioEngine, IDLE, RECORDING, PLAYING, EDIT_START, NUM_TRACKS
from . import fx_chain as _fc   # noqa: F401 — ensure module loaded
from .ui import theme
from .ui.knob import Knob
from .ui.waveform_view import WaveformView
from .ui.track_strip import TrackStrip, STRIP_H


FPS = 30   # 30fps is plenty for a sampler UI; halves render CPU


# ---------------------------------------------------------------------------
# FX Panel
# ---------------------------------------------------------------------------

class FXPanel:
    """Right-side panel: reverb, echo, chorus, distortion, EQ knobs — scrollable."""

    _COL_REV  = (120, 240, 160)   # green
    _COL_ECHO = (240, 200, 80)    # amber
    _COL_CHO  = (120, 180, 255)   # blue
    _COL_DIST = (255, 140, 60)    # orange
    _COL_EQ   = (200, 140, 255)   # violet

    def __init__(self, x: int, engine: AudioEngine) -> None:
        self._x         = x
        self._eng       = engine
        self._w         = theme.FX_PANEL_W
        self._scroll_y  = 0
        self._content_h = 0
        self._knobs:       list[Knob] = []
        self._knob_bases:  list[tuple] = []   # (bx, by) panel-relative content coords
        self._sec_meta:    list[tuple] = []   # (name, col, by_content) for headers
        self._last_tidx:   int = -1
        self._build_knobs()

    # ---------------------------------------------------------------- layout

    def _build_knobs(self) -> None:
        """
        Build knobs with content-local positions.
        Layout (panel-relative, scroll-aware):

          REVERB   y=8
            ROOM (50, 45)  DAMP (150, 45)
            WET  (50, 97)
          ECHO     y=139
            TIME (50,176)  FB (150,176)
            MIX  (50,228)
          CHORUS   y=270
            RATE (50,307)  DEPTH (150,307)
            MIX  (50,359)
          DRIVE    y=401
            DRV  (50,438)  TONE (150,438)
            MIX  (50,490)
          EQ       y=532
            LOW (40,569)  MID (100,569)  HIGH (160,569)

        content_h ≈ 614 px, viewport ≈ 580 px → ~34 px of scroll.
        """
        w    = self._w
        bxl  = w // 4        # 50
        bxr  = 3 * w // 4    # 150
        R    = 15

        # (section_header_by, col, [(bx, by, label, param, vmin, vmax, default)])
        sections = [
            (8,   self._COL_REV, [
                (bxl, 45,  'ROOM', 'rev_room',   0.0,  1.0,  0.5),
                (bxr, 45,  'DAMP', 'rev_damp',   0.0,  1.0,  0.5),
                (bxl, 97,  'WET',  'rev_wet',    0.0,  1.0,  0.0),
            ], 'REVERB'),
            (139, self._COL_ECHO, [
                (bxl, 176, 'TIME', 'echo_time',  0.05, 2.0,  0.25),
                (bxr, 176, 'FB',   'echo_fb',    0.0,  0.9,  0.4),
                (bxl, 228, 'MIX',  'echo_mix',   0.0,  1.0,  0.0),
            ], 'ECHO'),
            (270, self._COL_CHO, [
                (bxl, 307, 'RATE', 'cho_rate',   0.1,  5.0,  0.5),
                (bxr, 307, 'DPTH', 'cho_depth',  0.0,  1.0,  0.4),
                (bxl, 359, 'MIX',  'cho_mix',    0.0,  1.0,  0.0),
            ], 'CHORUS'),
            (401, self._COL_DIST, [
                (bxl, 438, 'DRV',  'dist_drive', 1.0, 20.0,  1.0),
                (bxr, 438, 'TONE', 'dist_tone',  0.0,  1.0,  0.7),
                (bxl, 490, 'MIX',  'dist_mix',   0.0,  1.0,  0.0),
            ], 'DRIVE'),
            (532, self._COL_EQ, [
                (40,  569, 'LOW',  'eq_low',    -12.0, 12.0, 0.0),
                (100, 569, 'MID',  'eq_mid',    -12.0, 12.0, 0.0),
                (160, 569, 'HIGH', 'eq_high',   -12.0, 12.0, 0.0),
            ], 'EQ'),
        ]

        self._knobs      = []
        self._knob_bases = []
        self._sec_meta   = []
        max_by = 0

        for (sy, col, knob_defs, name) in sections:
            self._sec_meta.append((name, col, sy))
            for (bx, by, label, param, vmin, vmax, default) in knob_defs:
                k = Knob(0, 0, R, label, param, vmin, vmax, default, col)
                k.on_change = self._on_knob_change
                self._knobs.append(k)
                self._knob_bases.append((bx, by))
                max_by = max(max_by, by)

        self._content_h = max_by + R + 14 + 20   # bottom knob + label + margin
        self._update_knob_screen_pos()

    def _update_knob_screen_pos(self) -> None:
        """Translate content coords → screen coords using current scroll offset."""
        for k, (bx, by) in zip(self._knobs, self._knob_bases):
            k.cx = self._x + bx
            k.cy = by - self._scroll_y

    @property
    def _viewport_h(self) -> int:
        return theme.WIN_H - 20     # leave 20 px at bottom for track indicator

    @property
    def _max_scroll(self) -> int:
        return max(0, self._content_h - self._viewport_h)

    # ---------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event) -> bool:
        # Mouse wheel scrolls the panel
        if event.type == pygame.MOUSEWHEEL:
            mx, my = pygame.mouse.get_pos()
            if self._x <= mx < self._x + self._w:
                self._scroll_y = max(0, min(
                    self._max_scroll,
                    self._scroll_y - event.y * 20,
                ))
                self._update_knob_screen_pos()
                return True

        for k in self._knobs:
            if k.handle_event(event):
                return True
        return False

    # ----------------------------------------------------------------- draw

    def draw(self, surf: pygame.Surface) -> None:
        x, w = self._x, self._w
        panel_rect = pygame.Rect(x, 0, w, theme.WIN_H)
        pygame.draw.rect(surf, theme.PANEL, panel_rect)
        pygame.draw.rect(surf, theme.BORDER, panel_rect, 1)

        tidx  = self._eng.selected_track
        chain = self._eng.fx[tidx]

        # Sync non-locked knobs from live state each frame
        for k in self._knobs:
            if not k.locked:
                k.set_value(chain.get_param(k.param))
        self._last_tidx = tidx

        # Clip everything to the scrollable viewport
        old_clip = surf.get_clip()
        surf.set_clip(pygame.Rect(x, 0, w, self._viewport_h))

        font = theme.get_font(10, bold=True)
        for name, col, by_content in self._sec_meta:
            sy = by_content - self._scroll_y
            if -20 < sy < self._viewport_h:
                lbl = font.render(name, True, col)
                surf.blit(lbl, (x + 8, sy))
                if by_content > 8:
                    pygame.draw.line(surf, theme.BORDER,
                                     (x + 4, sy - 2), (x + w - 4, sy - 2))

        for k in self._knobs:
            # Only draw if knob center is roughly within viewport
            if -k.radius - 20 < k.cy < self._viewport_h + k.radius:
                k.draw(surf)

        surf.set_clip(old_clip)

        # Thin scrollbar on right edge
        if self._max_scroll > 0:
            sb_h = max(20, int(self._viewport_h ** 2 / self._content_h))
            sb_y = int(self._scroll_y / self._max_scroll * (self._viewport_h - sb_h))
            pygame.draw.rect(surf, theme.BORDER,
                             pygame.Rect(x + w - 4, sb_y, 3, sb_h))

        # Track indicator
        col  = theme.TRACK_COLS[tidx]
        info = theme.get_font(9).render(f'T{tidx + 1}', True, col)
        surf.blit(info, (x + w - 22, theme.WIN_H - 18))

    def _on_knob_change(self, param: str, value: float) -> None:
        tidx = self._eng.selected_track
        self._eng.fx[tidx].queue_param(param, value)


# ---------------------------------------------------------------------------
# Transport bar
# ---------------------------------------------------------------------------

class TransportBar:
    """
    Two-row transport bar:
      Row 1 (y+6..y+34):  MON  REC  PLAY  STOP
      Row 2 (y+42..y+70): AUTO SAVE LOAD  EXPRT

    Action callbacks (save, load, export) are injected by App via
    the `actions` dict after construction.
    """
    _BTN_H  = 28
    _BTN_W1 = 64    # row-1 button width
    _BTN_W2 = 54    # row-2 button width
    _GAP    = 8

    def __init__(self, engine: AudioEngine) -> None:
        self._eng     = engine
        self.actions: dict[str, object] = {}   # 'save'/'load'/'export' → callable

        bx = theme.TRACK_STRIP_W + 8
        by = theme.BOTTOM_BAR_Y
        H  = self._BTN_H
        W1 = self._BTN_W1
        W2 = self._BTN_W2
        G  = self._GAP

        r1y = by + 6     # row 1 top
        r2y = by + 42    # row 2 top

        self._row1 = [
            ('MON',   'mon',    pygame.Rect(bx,              r1y, W1, H)),
            ('REC',   'rec',    pygame.Rect(bx + (W1+G),     r1y, W1, H)),
            ('PLAY',  'play',   pygame.Rect(bx + (W1+G)*2,   r1y, W1, H)),
            ('STOP',  'stop',   pygame.Rect(bx + (W1+G)*3,   r1y, W1, H)),
        ]
        self._row2 = [
            ('SAVE',  'save',   pygame.Rect(bx,              r2y, W2, H)),
            ('LOAD',  'load',   pygame.Rect(bx + (W2+G),     r2y, W2, H)),
            ('EXPRT', 'export', pygame.Rect(bx + (W2+G)*2,   r2y, W2, H)),
        ]
        self._buttons = self._row1 + self._row2

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return False
        eng = self._eng
        for label, cmd, rect in self._buttons:
            if not rect.collidepoint(event.pos):
                continue
            if cmd == 'mon':
                eng.cmd_monitor()
            elif cmd == 'rec':
                if eng.state == RECORDING:
                    eng.cmd_stop()
                else:
                    eng.cmd_record(eng.selected_track)
            elif cmd == 'play':
                if eng.state == PLAYING:
                    eng.cmd_stop()
                else:
                    eng.cmd_play()
            elif cmd == 'stop':
                eng.cmd_stop()
            elif cmd in ('save', 'load', 'export'):
                cb = self.actions.get(cmd)
                if cb:
                    cb()
            return True
        return False

    def draw(self, surf: pygame.Surface) -> None:
        eng  = self._eng
        bar_rect = pygame.Rect(
            theme.TRACK_STRIP_W, theme.BOTTOM_BAR_Y,
            theme.WIN_W - theme.TRACK_STRIP_W - theme.FX_PANEL_W,
            theme.BOTTOM_BAR_H,
        )
        pygame.draw.rect(surf, theme.PANEL_DARK, bar_rect)
        pygame.draw.rect(surf, theme.BORDER, bar_rect, 1)

        state   = eng.state
        font_r1 = theme.get_font(11, bold=True)
        font_r2 = theme.get_font(10, bold=True)

        for label, cmd, rect in self._buttons:
            is_r2 = cmd in ('save', 'load', 'export')
            font  = font_r2 if is_r2 else font_r1

            if cmd == 'mon':
                active = eng.monitoring
                col    = theme.ACCENT if active else (40, 35, 15)
            elif cmd == 'rec':
                active = (state == RECORDING)
                col    = theme.RED if active else (50, 30, 30)
            elif cmd == 'play':
                active = state in (PLAYING, EDIT_START)
                col    = theme.LCD if active else (20, 50, 20)
            elif cmd == 'save':
                active = False
                col    = (30, 50, 35)
            elif cmd == 'load':
                active = False
                col    = (30, 40, 55)
            elif cmd == 'export':
                active = False
                col    = (55, 40, 55)
            else:   # stop
                active = False
                col    = (40, 40, 55)

            pygame.draw.rect(surf, col, rect, border_radius=5)
            pygame.draw.rect(surf, theme.BORDER, rect, 1, border_radius=5)
            txt = font.render(label, True, theme.WHITE if active else theme.TEXT_DIM)
            tw, th = txt.get_size()
            surf.blit(txt, (rect.x + (rect.w - tw) // 2, rect.y + (rect.h - th) // 2))

        # State indicator (right of row 1)
        state_label = state
        if eng.monitoring:
            state_label += '+MON'
        state_col = {
            IDLE: theme.TEXT_DIM, RECORDING: theme.RED,
            PLAYING: theme.LCD, EDIT_START: theme.ACCENT,
        }.get(state, theme.TEXT_DIM)
        state_surf = theme.get_font(9, bold=True).render(state_label, True, state_col)
        r1_right = bar_rect.right - 8
        r1_mid_y = self._row1[0][2].centery
        surf.blit(state_surf, (r1_right - state_surf.get_width(),
                               r1_mid_y - state_surf.get_height() // 2))


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

class App:
    def __init__(self) -> None:
        pygame.init()
        pygame.mixer.pre_init(0, 0, 0, 0)   # disable mixer
        try:
            pygame.mixer.quit()
        except Exception:
            pass

        theme.init_fonts()

        self._screen = pygame.display.set_mode((theme.WIN_W, theme.WIN_H))
        pygame.display.set_caption('PocketStudio')

        self._clock  = pygame.time.Clock()
        self._engine = AudioEngine()

        # UI components
        self._strips = [TrackStrip(i, self._engine) for i in range(NUM_TRACKS)]

        wf_y = 0
        wf_h = theme.WIN_H - theme.BOTTOM_BAR_H
        self._waveform = WaveformView(
            theme.TRACK_STRIP_W, wf_y,
            theme.WAVEFORM_W, wf_h,
            self._engine,
        )

        self._fx_panel   = FXPanel(theme.WIN_W - theme.FX_PANEL_W, self._engine)
        self._transport  = TransportBar(self._engine)
        # Wire action callbacks so TransportBar can call them directly
        self._transport.actions['save']   = self._do_save
        self._transport.actions['load']   = self._do_load
        self._transport.actions['export'] = self._do_export

        # Flat list of ALL knobs for locked-knob priority routing (15 FX + 5 vol)
        self._knobs_all  = (
            [s.vol_knob for s in self._strips] + self._fx_panel._knobs
        )

        self._running = False
        self._status_msg:   str = ''    # brief overlay message
        self._status_timer: int = 0     # frames remaining to show it

    def run(self) -> None:
        self._engine.start()
        self._running = True

        try:
            while self._running:
                self._handle_events()
                self._draw()
                self._clock.tick(FPS)
        finally:
            self._engine.cmd_stop()
            self._engine.stop_stream()
            pygame.quit()

    # ---------------------------------------------------------------- events

    def _handle_events(self) -> None:
        eng = self._engine
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._running = False
                return

            # Keyboard shortcuts
            if event.type == pygame.KEYDOWN:
                ctrl = event.mod & pygame.KMOD_CTRL
                if event.key == pygame.K_ESCAPE:
                    eng.cmd_stop()
                elif event.key == pygame.K_t:
                    eng.cmd_monitor()
                elif event.key == pygame.K_e:
                    self._do_export()
                elif ctrl and event.key == pygame.K_s:
                    self._do_save()
                elif ctrl and event.key == pygame.K_l:
                    self._do_load()
                elif event.key == pygame.K_SPACE:
                    if eng.state == PLAYING:
                        eng.cmd_stop()
                    else:
                        eng.cmd_play()
                elif event.key == pygame.K_r:
                    if eng.state == RECORDING:
                        eng.cmd_stop()
                    else:
                        eng.cmd_record(eng.selected_track)
                elif event.key == pygame.K_m:
                    t = eng.tracks[eng.selected_track]
                    t.muted = not t.muted
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    eng.selected_track = event.key - pygame.K_1
                continue

            # --- Locked-knob priority ---
            # When any knob is locked (cursor hidden), it must receive mouse
            # events before anything else so unlock-click always registers.
            consumed = False
            if event.type in (pygame.MOUSEBUTTONDOWN,
                              pygame.MOUSEBUTTONUP,
                              pygame.MOUSEMOTION):
                for k in self._knobs_all:
                    if k.locked:
                        k.handle_event(event)
                        consumed = True
                        break

            # Normal routing (only reached when no knob is locked)
            if not consumed:
                for strip in self._strips:
                    if strip.handle_event(event):
                        consumed = True
                        break
            if not consumed:
                if self._waveform.handle_event(event):
                    consumed = True
            if not consumed:
                if self._fx_panel.handle_event(event):
                    consumed = True
            if not consumed:
                if self._transport.handle_event(event):
                    consumed = True

    # ----------------------------------------------------------------- draw

    def _draw(self) -> None:
        self._screen.fill(theme.BG)

        for strip in self._strips:
            strip.draw(self._screen)

        # Vertical separator
        pygame.draw.line(
            self._screen, theme.BORDER,
            (theme.TRACK_STRIP_W, 0), (theme.TRACK_STRIP_W, theme.WIN_H), 1,
        )

        self._waveform.draw(self._screen)
        self._fx_panel.draw(self._screen)
        self._transport.draw(self._screen)

        # Status toast (export / save / load feedback)
        if self._status_msg and self._status_timer > 0:
            self._status_timer -= 1
            msg_surf = theme.get_font(11, bold=True).render(self._status_msg, True, theme.LCD)
            mx = theme.TRACK_STRIP_W + (theme.WAVEFORM_W - msg_surf.get_width()) // 2
            my = theme.BOTTOM_BAR_Y - msg_surf.get_height() - 6
            pygame.draw.rect(self._screen, (15, 28, 18),
                             pygame.Rect(mx - 6, my - 4, msg_surf.get_width() + 12,
                                         msg_surf.get_height() + 8), border_radius=4)
            self._screen.blit(msg_surf, (mx, my))

        # Top info bar
        self._draw_topbar()

        pygame.display.flip()

    def _draw_topbar(self) -> None:
        eng    = self._engine
        track  = eng.tracks[eng.selected_track]
        col    = theme.TRACK_COLS[eng.selected_track]
        font   = theme.get_font(11, bold=True)

        # Track length (trimmed active region, not total recording)
        sr = 48000
        if track.has_audio:
            secs = track.active_length / sr
            length_str = f'{secs:.1f}s'
        else:
            length_str = '---'

        info = f'T{eng.selected_track + 1}  {length_str}'
        isurf = font.render(info, True, col)
        # Draw in waveform area, top-left corner — well above the transport bar
        self._screen.blit(isurf, (theme.TRACK_STRIP_W + 8, 6))


    # ---------------------------------------------------------------- export

    def _do_export(self) -> None:
        """Offline mix all tracks through fresh FX chains → mono MP3 (or WAV fallback)."""
        from scipy.io import wavfile
        from .fx_chain import FXChain
        from .audio_engine import SAMPLE_RATE, BLOCK_SIZE

        eng = self._engine
        tracks = eng.tracks

        max_len = max((t.active_length for t in tracks if t.has_audio), default=0)
        if max_len == 0:
            self._show_status('nothing to export')
            return

        mix = np.zeros(max_len, dtype=np.float32)

        for tidx, track in enumerate(tracks):
            if not track.has_audio or track.muted:
                continue
            chain = FXChain(SAMPLE_RATE)
            for param in FXChain.PARAMS:
                val = track.get_param_at(0, param, chain.get_param(param))
                chain.apply_automation(param, val)

            audio = track.audio
            start = track.start_sample
            end   = track.end_sample if track.end_sample else len(audio)
            clip  = audio[start:end]
            total = len(clip)
            out   = np.zeros(total, dtype=np.float32)

            for pos in range(0, total, BLOCK_SIZE):
                blk_end = min(pos + BLOCK_SIZE, total)
                chunk   = clip[pos:blk_end]
                if len(chunk) < BLOCK_SIZE:
                    chunk = np.pad(chunk, (0, BLOCK_SIZE - len(chunk)))
                for p in FXChain.PARAMS:
                    v = track.get_param_at(start + pos, p, chain.get_param(p))
                    chain.apply_automation(p, v)
                vol    = track.get_param_at(start + pos, 'volume', track.volume)
                stereo = chain.process(chunk * float(vol))
                mono_c = (stereo[:, 0] + stereo[:, 1]) * 0.5
                out_len = blk_end - pos
                out[pos:blk_end] = mono_c[:out_len]

            n = min(len(out), max_len)
            mix[:n] += out[:n]

        peak = float(np.max(np.abs(mix)))
        if peak > 0.0:
            mix = mix / peak * 0.9
        mix_i16 = (mix * 32767.0).astype(np.int16)

        tmp = tempfile.mktemp(suffix='.wav')
        wavfile.write(tmp, SAMPLE_RATE, mix_i16)

        out_mp3 = os.path.expanduser('~/Desktop/pocketstudio_export.mp3')
        try:
            result = subprocess.run(
                ['ffmpeg', '-y', '-i', tmp, '-ac', '1', '-q:a', '2', out_mp3],
                capture_output=True, timeout=30,
            )
            os.unlink(tmp)
            if result.returncode == 0:
                self._show_status(f'exported → {os.path.basename(out_mp3)}')
            else:
                raise RuntimeError('ffmpeg failed')
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            out_wav = os.path.expanduser('~/Desktop/pocketstudio_export.wav')
            wavfile.write(out_wav, SAMPLE_RATE, mix_i16)
            self._show_status(f'exported (WAV) → {os.path.basename(out_wav)}')

    # ----------------------------------------------------------------- save / load

    _SAVE_PATH = os.path.expanduser('~/Desktop/pocketstudio_project.psp')

    def _do_save(self) -> None:
        """Save all track audio + automation + FX state to .psp (zip) file."""
        eng = self._engine
        eng.cmd_stop()   # flush any in-progress recording

        meta: dict = {'version': 1, 'tracks': []}
        audio_bufs: dict[str, bytes] = {}

        for tidx, (track, fx) in enumerate(zip(eng.tracks, eng.fx)):
            t_meta: dict = {
                'idx':          tidx,
                'has_audio':    track.has_audio,
                'start_sample': track.start_sample,
                'end_sample':   track.end_sample,
                'volume':       track.volume,
                'muted':        track.muted,
                'automation':   track.automation,   # list of [pos, param, val]
                'fx': {p: fx.get_param(p) for p in type(fx).PARAMS},
            }
            meta['tracks'].append(t_meta)
            if track.has_audio:
                audio_bufs[f'track_{tidx}.f32'] = track.audio.tobytes()

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
            zf.writestr('project.json', json.dumps(meta))
            for name, data in audio_bufs.items():
                zf.writestr(name, data)

        with open(self._SAVE_PATH, 'wb') as f:
            f.write(buf.getvalue())

        self._show_status(f'saved → {os.path.basename(self._SAVE_PATH)}')

    def _do_load(self) -> None:
        """Load a .psp project file. Stops audio, replaces all track data."""
        if not os.path.exists(self._SAVE_PATH):
            self._show_status('no save file found')
            return

        eng = self._engine
        eng.cmd_stop()
        eng.stop_stream()

        try:
            with open(self._SAVE_PATH, 'rb') as f:
                buf = io.BytesIO(f.read())
            with zipfile.ZipFile(buf, 'r') as zf:
                meta = json.loads(zf.read('project.json'))
                audio_data: dict[str, bytes] = {}
                for name in zf.namelist():
                    if name.endswith('.f32'):
                        audio_data[name] = zf.read(name)

            for t_meta in meta.get('tracks', []):
                tidx  = t_meta['idx']
                track = eng.tracks[tidx]
                fx    = eng.fx[tidx]

                track.clear()
                track.start_sample = t_meta['start_sample']
                track.end_sample   = t_meta['end_sample']
                track.volume       = float(t_meta['volume'])
                track.muted        = bool(t_meta['muted'])
                # Automation: JSON gives lists, convert back to tuples
                track.automation   = [(int(e[0]), str(e[1]), float(e[2]))
                                      for e in t_meta.get('automation', [])]

                key = f'track_{tidx}.f32'
                if t_meta['has_audio'] and key in audio_data:
                    track._audio = np.frombuffer(audio_data[key], dtype=np.float32).copy()

                # Restore FX params directly (stream is stopped — safe to apply now)
                for param, value in t_meta.get('fx', {}).items():
                    fx._apply(param, float(value))

            self._show_status(f'loaded ← {os.path.basename(self._SAVE_PATH)}')

        except Exception as exc:
            self._show_status(f'load error: {exc}')
        finally:
            eng.start()

    # --------------------------------------------------------------- helpers

    def _show_status(self, msg: str, secs: float = 4.0) -> None:
        self._status_msg   = msg
        self._status_timer = int(FPS * secs)


def main() -> None:
    App().run()


if __name__ == '__main__':
    main()
