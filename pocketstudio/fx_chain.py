"""
FX chain — vectorized Freeverb reverb + feedback delay echo + chorus + distortion + EQ.
All state is in pre-allocated float32 arrays; safe to call from audio thread.
Parameter changes are queued from UI thread via a deque.

Optimisation notes
------------------
All comb filter delays (min 1116) are > BLOCK_SIZE (256), so reads and writes
never overlap within one block — we can do bulk slice ops on the ring buffer.
The LP filter inside each comb is first-order IIR handled by scipy.signal.lfilter
(C extension, releases GIL, ~10× faster than Python loop).
"""
from __future__ import annotations
import collections
import numpy as np
from scipy.signal import lfilter
from typing import Deque, Tuple


# ---------------------------------------------------------------------------
# Freeverb-style stereo reverb (8 comb + 4 allpass per channel)
# ---------------------------------------------------------------------------

_COMB_SIZES_L = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
_COMB_SIZES_R = [s + 23 for s in _COMB_SIZES_L]
_AP_SIZES_L   = [556, 441, 341, 225]
_AP_SIZES_R   = [s + 23 for s in _AP_SIZES_L]

_ALLPASS_G = 0.5


def _buf_read(buf: np.ndarray, pos: int, N: int) -> np.ndarray:
    """Read N samples from circular buffer starting at pos (no copy if contiguous)."""
    n = len(buf)
    rp = pos % n
    if rp + N <= n:
        return buf[rp:rp + N]
    return np.concatenate([buf[rp:], buf[:N - (n - rp)]])


def _buf_write(buf: np.ndarray, pos: int, data: np.ndarray) -> None:
    """Write data into circular buffer at pos."""
    n  = len(buf)
    wp = pos % n
    N  = len(data)
    if wp + N <= n:
        buf[wp:wp + N] = data
    else:
        split = n - wp
        buf[wp:] = data[:split]
        buf[:N - split] = data[split:]


class _CombFilter:
    """
    Feedback comb with first-order LP damping.
    Vectorized: delay >> block_size, so reads and writes don't overlap.
    """
    def __init__(self, size: int) -> None:
        self._buf  = np.zeros(size, dtype=np.float32)
        self._pos  = 0
        self._size = size
        self.feedback = 0.84
        self.damp     = 0.2
        self._lp_zi   = np.zeros(1, dtype=np.float64)   # lfilter zi

    def process(self, x: np.ndarray) -> np.ndarray:
        N  = len(x)
        # Read delayed samples
        delayed = _buf_read(self._buf, self._pos - self._size, N).astype(np.float64)
        # First-order LP: y[n] = (1-damp)*delayed[n] + damp*y[n-1]
        b = np.array([1.0 - self.damp], dtype=np.float64)
        a = np.array([1.0, -self.damp], dtype=np.float64)
        filtered, self._lp_zi = lfilter(b, a, delayed, zi=self._lp_zi)
        # Write new content: input + filtered feedback
        new_vals = (x.astype(np.float64) + filtered * self.feedback).astype(np.float32)
        _buf_write(self._buf, self._pos, new_vals)
        self._pos += N
        return delayed.astype(np.float32)


class _AllpassFilter:
    """
    Schroeder allpass: g = 0.5.
    For sizes >= block_size this is also fully vectorized; smaller sizes fall
    back to a compact numpy cumsum trick (no Python loops).
    """
    def __init__(self, size: int) -> None:
        self._buf  = np.zeros(size, dtype=np.float32)
        self._pos  = 0
        self._size = size

    def process(self, x: np.ndarray) -> np.ndarray:
        N  = len(x)
        size = self._size

        if size >= N:
            # No within-block dependency: read, compute, write.
            bv = _buf_read(self._buf, self._pos - size, N).copy()
            nv = x + bv * _ALLPASS_G
            _buf_write(self._buf, self._pos, nv.astype(np.float32))
            self._pos += N
            return (bv - nv * _ALLPASS_G).astype(np.float32)
        else:
            # Small delay (< block_size): process in sub-blocks of size `size`.
            out = np.empty(N, dtype=np.float32)
            processed = 0
            while processed < N:
                chunk = min(size, N - processed)
                bv = _buf_read(self._buf, self._pos - size, chunk).copy()
                nv = x[processed:processed + chunk] + bv * _ALLPASS_G
                _buf_write(self._buf, self._pos, nv.astype(np.float32))
                out[processed:processed + chunk] = (bv - nv * _ALLPASS_G).astype(np.float32)
                self._pos  += chunk
                processed  += chunk
            return out


class ReverbFX:
    def __init__(self) -> None:
        self._combs_l = [_CombFilter(s) for s in _COMB_SIZES_L]
        self._combs_r = [_CombFilter(s) for s in _COMB_SIZES_R]
        self._aps_l   = [_AllpassFilter(s) for s in _AP_SIZES_L]
        self._aps_r   = [_AllpassFilter(s) for s in _AP_SIZES_R]
        self.room_size: float = 0.5
        self.damping:   float = 0.5
        self.wet:       float = 0.0
        self.dry:       float = 1.0
        self._apply_params()

    def _apply_params(self) -> None:
        fb   = 0.7 + self.room_size * 0.28
        damp = self.damping * 0.4
        for c in self._combs_l + self._combs_r:
            c.feedback = fb
            c.damp     = damp

    def process(self, mono: np.ndarray) -> np.ndarray:
        """mono float32 1-D → stereo float32 (N,2)"""
        self._apply_params()
        inp = mono.astype(np.float32) * 0.015

        rev_l = sum(c.process(inp) for c in self._combs_l)
        rev_r = sum(c.process(inp) for c in self._combs_r)

        for ap in self._aps_l:
            rev_l = ap.process(rev_l)
        for ap in self._aps_r:
            rev_r = ap.process(rev_r)

        wet, dry = self.wet, self.dry
        out_l = dry * mono + wet * rev_l
        out_r = dry * mono + wet * rev_r
        return np.stack([out_l, out_r], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Echo / feedback delay  (vectorized — delay >> block_size always)
# ---------------------------------------------------------------------------

class EchoFX:
    _MAX_DELAY_S = 2.0

    def __init__(self, sample_rate: int = 48000) -> None:
        self._sr  = sample_rate
        self._buf = np.zeros(int(self._MAX_DELAY_S * sample_rate), dtype=np.float32)
        self._pos = 0

        self.delay_seconds: float = 0.25
        self.feedback:      float = 0.4
        self.mix:           float = 0.0

    def process(self, mono: np.ndarray) -> np.ndarray:
        """Vectorized when delay_samples >= len(mono)."""
        N = len(mono)
        delay_samp = max(N + 1, int(self.delay_seconds * self._sr))
        delay_samp = min(delay_samp, len(self._buf) - N - 1)

        echo = _buf_read(self._buf, self._pos - delay_samp, N).copy()
        new_vals = mono + echo * self.feedback
        _buf_write(self._buf, self._pos, new_vals.astype(np.float32))
        self._pos += N

        dry = 1.0 - self.mix
        return (dry * mono + self.mix * echo).astype(np.float32)


# ---------------------------------------------------------------------------
# Chorus  — stereo modulated delay, two LFO phases for width
# ---------------------------------------------------------------------------

class ChorusFX:
    _BUF_SAMPLES = 2400   # 50 ms @ 48 kHz — fits any sane rate/depth combo

    def __init__(self, sample_rate: int = 48000) -> None:
        self._sr    = sample_rate
        self._buf   = np.zeros(self._BUF_SAMPLES, dtype=np.float32)
        self._pos   = 0
        self._phase = 0.0
        self.rate:  float = 0.5   # LFO Hz  0.1 – 5.0
        self.depth: float = 0.4   # 0 – 1   (modulation amount)
        self.mix:   float = 0.0   # 0 – 1   (default off)

    def process(self, mono: np.ndarray) -> np.ndarray:
        """mono float32 → stereo float32 (N, 2)"""
        N   = len(mono)
        buf = self._buf
        n   = self._BUF_SAMPLES
        pos = self._pos

        # Write input into ring buffer (N always << n so no wrap needed)
        _buf_write(buf, pos, mono)

        # LFO indices for this block
        w     = 2.0 * np.pi * self.rate / self._sr
        t_arr = np.arange(N, dtype=np.float32)
        lfo_l = np.sin(self._phase + t_arr * w)
        lfo_r = np.cos(self._phase + t_arr * w)   # 90° offset → stereo width
        self._phase = float((self._phase + N * w) % (2.0 * np.pi))

        # base 10 ms ± depth×8 ms; minimum delay always ≥ 1 sample
        base_d = int(0.010 * self._sr)              # 480 @ 48 kHz
        mod_d  = int(0.008 * self._sr * self.depth)  # 0–384
        write_idx  = (pos + np.arange(N, dtype=np.int32)) % n
        delay_l    = np.clip(base_d + (lfo_l * mod_d).astype(np.int32), 1, n - 1)
        delay_r    = np.clip(base_d + (lfo_r * mod_d).astype(np.int32), 1, n - 1)
        read_idx_l = (write_idx - delay_l) % n
        read_idx_r = (write_idx - delay_r) % n

        cho_l = buf[read_idx_l]
        cho_r = buf[read_idx_r]

        self._pos = (pos + N) % n
        dry = 1.0 - self.mix
        return np.stack([
            dry * mono + self.mix * cho_l,
            dry * mono + self.mix * cho_r,
        ], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Distortion  — soft-clip waveshaper with tone (brightness) LP filter
# ---------------------------------------------------------------------------

class DistortionFX:
    def __init__(self, sample_rate: int = 48000) -> None:
        self._sr       = sample_rate
        self._lp_state = np.zeros(1, dtype=np.float64)
        self.drive: float = 1.0   # 1 – 20  (gain before tanh clip)
        self.tone:  float = 0.7   # 0 – 1   (0 = dark/bassy, 1 = bright)
        self.mix:   float = 0.0   # 0 – 1   (default off)

    def process(self, mono: np.ndarray) -> np.ndarray:
        """mono float32 → stereo float32 (N, 2)"""
        driven  = mono.astype(np.float64) * self.drive
        clipped = np.tanh(driven)
        # 1-pole LP tone control: y[n] = fc·x[n] + (1-fc)·y[n-1]
        fc  = float(np.clip(self.tone ** 2 * 0.49, 0.01, 0.49))
        b   = np.array([fc],           dtype=np.float64)
        a   = np.array([1.0, fc - 1.0], dtype=np.float64)
        toned, self._lp_state = lfilter(b, a, clipped, zi=self._lp_state)
        # Compensate gain so unity drive = unity output
        comp   = float(np.tanh(np.array(max(self.drive, 0.001))))
        out    = (toned / max(comp, 0.001)).astype(np.float32)
        result = (1.0 - self.mix) * mono + self.mix * out
        return np.stack([result, result], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# EQ  —  3-band biquad (low shelf, mid peak, high shelf)
#         Audio EQ Cookbook by Robert Bristow-Johnson
# ---------------------------------------------------------------------------

def _biquad_low_shelf(gain_db: float, fc: float, sr: int):
    """Return (b, a) normalised biquad coefficients for a low shelf at fc Hz."""
    A     = 10.0 ** (gain_db / 40.0)
    w0    = 2.0 * np.pi * fc / sr
    c, s  = np.cos(w0), np.sin(w0)
    alpha = s * np.sqrt(2.0) / 2.0          # S = 1 (maximally flat shelf)
    sq    = 2.0 * np.sqrt(A) * alpha
    b = np.array([A * ((A+1) - (A-1)*c + sq),
                  2.0*A * ((A-1) - (A+1)*c),
                  A * ((A+1) - (A-1)*c - sq)])
    a = np.array([(A+1) + (A-1)*c + sq,
                  -2.0 * ((A-1) + (A+1)*c),
                  (A+1) + (A-1)*c - sq])
    return b / a[0], a / a[0]


def _biquad_high_shelf(gain_db: float, fc: float, sr: int):
    """Return (b, a) normalised biquad coefficients for a high shelf at fc Hz."""
    A     = 10.0 ** (gain_db / 40.0)
    w0    = 2.0 * np.pi * fc / sr
    c, s  = np.cos(w0), np.sin(w0)
    alpha = s * np.sqrt(2.0) / 2.0
    sq    = 2.0 * np.sqrt(A) * alpha
    b = np.array([A * ((A+1) + (A-1)*c + sq),
                  -2.0*A * ((A-1) + (A+1)*c),
                  A * ((A+1) + (A-1)*c - sq)])
    a = np.array([(A+1) - (A-1)*c + sq,
                  2.0 * ((A-1) - (A+1)*c),
                  (A+1) - (A-1)*c - sq])
    return b / a[0], a / a[0]


def _biquad_peak(gain_db: float, fc: float, sr: int, bw_oct: float = 1.0):
    """Return (b, a) normalised biquad peaking EQ at fc Hz, bandwidth bw_oct octaves."""
    A     = 10.0 ** (gain_db / 40.0)
    w0    = 2.0 * np.pi * fc / sr
    s     = np.sin(w0)
    alpha = s * np.sinh(np.log(2.0) / 2.0 * bw_oct * w0 / s)
    b = np.array([1.0 + alpha * A,
                  -2.0 * np.cos(w0),
                  1.0 - alpha * A])
    a = np.array([1.0 + alpha / A,
                  -2.0 * np.cos(w0),
                  1.0 - alpha / A])
    return b / a[0], a / a[0]


class EqFX:
    """3-band EQ applied to the stereo signal (post-reverb)."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self._sr   = sample_rate
        self.low:  float = 0.0   # dB, low shelf  @ 250 Hz
        self.mid:  float = 0.0   # dB, peak       @ 1 kHz,  1 oct BW
        self.high: float = 0.0   # dB, high shelf @ 4 kHz
        # zi[band] shape (2, 2) = (filter_order, num_channels)
        self._zi_low  = np.zeros((2, 2), dtype=np.float64)
        self._zi_mid  = np.zeros((2, 2), dtype=np.float64)
        self._zi_high = np.zeros((2, 2), dtype=np.float64)

    def process(self, stereo: np.ndarray) -> np.ndarray:
        """stereo float32 (N,2) → stereo float32 (N,2)."""
        sig = stereo.astype(np.float64)
        b, a = _biquad_low_shelf(self.low,  250.0,  self._sr)
        sig, self._zi_low  = lfilter(b, a, sig, axis=0, zi=self._zi_low)
        b, a = _biquad_peak(   self.mid,   1000.0, self._sr)
        sig, self._zi_mid  = lfilter(b, a, sig, axis=0, zi=self._zi_mid)
        b, a = _biquad_high_shelf(self.high, 4000.0, self._sr)
        sig, self._zi_high = lfilter(b, a, sig, axis=0, zi=self._zi_high)
        return sig.astype(np.float32)


# ---------------------------------------------------------------------------
# Combined chain per track
# ---------------------------------------------------------------------------

class FXChain:
    """
    One per track. UI posts param changes via queue; audio thread consumes.
    All audio processing happens in audio thread only.
    """

    PARAMS = {
        # reverb
        'rev_room':   ('reverb',      'room_size',     0.0,  1.0,  0.5),
        'rev_damp':   ('reverb',      'damping',       0.0,  1.0,  0.5),
        'rev_wet':    ('reverb',      'wet',           0.0,  1.0,  0.0),
        # echo
        'echo_time':  ('echo',        'delay_seconds', 0.05, 2.0,  0.25),
        'echo_fb':    ('echo',        'feedback',      0.0,  0.9,  0.4),
        'echo_mix':   ('echo',        'mix',           0.0,  1.0,  0.0),
        # chorus
        'cho_rate':   ('chorus',      'rate',          0.1,  5.0,  0.5),
        'cho_depth':  ('chorus',      'depth',         0.0,  1.0,  0.4),
        'cho_mix':    ('chorus',      'mix',           0.0,  1.0,  0.0),
        # distortion
        'dist_drive': ('distortion',  'drive',         1.0,  20.0, 1.0),
        'dist_tone':  ('distortion',  'tone',          0.0,  1.0,  0.7),
        'dist_mix':   ('distortion',  'mix',           0.0,  1.0,  0.0),
        # eq (applied post-reverb as the last stage)
        'eq_low':     ('eq',          'low',           -12.0, 12.0, 0.0),
        'eq_mid':     ('eq',          'mid',           -12.0, 12.0, 0.0),
        'eq_high':    ('eq',          'high',          -12.0, 12.0, 0.0),
        # volume (automation only — not routed to a plugin attr)
        'volume':     (None,          None,            0.0,  2.0,  1.0),
    }

    def __init__(self, sample_rate: int = 48000) -> None:
        self._sr        = sample_rate
        self.reverb     = ReverbFX()
        self.echo       = EchoFX(sample_rate)
        self.chorus     = ChorusFX(sample_rate)
        self.distortion = DistortionFX(sample_rate)
        self.eq         = EqFX(sample_rate)
        self._queue: Deque[Tuple[str, float]] = collections.deque()

    # ---- called from UI thread ----

    def queue_param(self, param: str, value: float) -> None:
        self._queue.append((param, value))

    # ---- called from audio thread only ----

    def drain_queue(self) -> list:
        """Pop all pending param changes; return list of (param, value) for automation logging."""
        events = []
        while self._queue:
            param, value = self._queue.popleft()
            self._apply(param, value)
            events.append((param, value))
        return events

    def _apply(self, param: str, value: float) -> None:
        info = self.PARAMS.get(param)
        if not info:
            return
        owner, attr, lo, hi, _ = info
        clamped = float(np.clip(value, lo, hi))
        if owner == 'reverb':
            setattr(self.reverb, attr, clamped)
        elif owner == 'echo':
            setattr(self.echo, attr, clamped)
        elif owner == 'chorus':
            setattr(self.chorus, attr, clamped)
        elif owner == 'distortion':
            setattr(self.distortion, attr, clamped)
        elif owner == 'eq':
            setattr(self.eq, attr, clamped)

    def get_param(self, param: str) -> float:
        info = self.PARAMS.get(param)
        if not info:
            return 0.0
        owner, attr, lo, hi, default = info
        if owner == 'reverb':     return getattr(self.reverb, attr)
        if owner == 'echo':       return getattr(self.echo, attr)
        if owner == 'chorus':     return getattr(self.chorus, attr)
        if owner == 'distortion': return getattr(self.distortion, attr)
        if owner == 'eq':         return getattr(self.eq, attr)
        return default

    def apply_automation(self, param: str, value: float) -> None:
        """Apply automation event directly (audio thread, playback mode)."""
        self._apply(param, value)

    def process(self, mono: np.ndarray) -> np.ndarray:
        """
        mono float32 1-D → stereo float32 (N,2)
        Signal chain: chorus → distortion → echo → reverb → eq
        """
        cho_st    = self.chorus.process(mono)
        cho_mono  = (cho_st[:, 0] + cho_st[:, 1]) * 0.5
        dist_st   = self.distortion.process(cho_mono)
        dist_mono = (dist_st[:, 0] + dist_st[:, 1]) * 0.5
        echoed    = self.echo.process(dist_mono)
        stereo    = self.reverb.process(echoed)
        return self.eq.process(stereo)
