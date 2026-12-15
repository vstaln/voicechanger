import argparse
import subprocess
import sys
from signal import SIGTERM, signal as set_handler

import numpy as np
from scipy import signal
import parselmouth
from parselmouth.praat import call

from live import ensure_devices


# ---------- Studio EQ Helpers (Continuous state = zero clicks) ----------
def make_peaking_eq(freq: float, q: float, gain_db: float, fs: int):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / fs
    alpha = np.sin(w0) / (2.0 * q)
    b = np.array([1.0 + alpha * A, -2.0 * np.cos(w0), 1.0 - alpha * A])
    a = np.array([1.0 + alpha / A, -2.0 * np.cos(w0), 1.0 - alpha / A])
    return b / a[0], a / a[0]


def make_high_shelf(freq: float, gain_db: float, fs: int):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / fs
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)
    two_sqrtA_alpha = 2.0 * np.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrtA_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrtA_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrtA_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrtA_alpha

    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


# ---------- Real-Time Biomechanical Voice Engine ----------
class LiveBioVoiceChanger:
    def __init__(
        self,
        fs: int = 48000,
        pitch_ratio: float = 1.65,
        tract_ratio: float = 1.18,
        gate_db: float = -42.0,
    ):
        self.fs = fs
        self.pitch_ratio = pitch_ratio
        self.tract_ratio = tract_ratio
        self.gate_thresh = 10.0 ** (gate_db / 20.0)

        # Streaming geometry (~100-120ms algorithmic latency)
        self.hop = int(0.080 * fs)          # 80 ms per output chunk
        self.fade = int(0.020 * fs)         # 20 ms SOLA crossfade
        self.search = int(0.006 * fs)       # 6 ms phase alignment search
        self.tail_guard = int(0.020 * fs)   # 20 ms right lookahead for pitch tracker
        self.past_ctx = int(0.140 * fs)     # 140 ms left context for pitch tracker
        self.win_len = (
            self.past_ctx + self.search + self.fade + self.hop + self.tail_guard
        )

        self.in_buf = np.zeros(self.win_len, dtype=np.float64)
        self.prev_tail = np.zeros(self.fade, dtype=np.float64)

        # Raised-cosine crossfade curves (smooth energy transition)
        t = np.linspace(0.0, 1.0, self.fade)
        self.fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
        self.fade_out = 1.0 - self.fade_in

        # Pre-filter: 85 Hz High-Pass (kills desk rumble & fan hum)
        self.sos_hp = signal.butter(4, 85.0, btype="hp", fs=fs, output="sos")
        self.zi_hp = np.zeros((self.sos_hp.shape[0], 2), dtype=np.float64)

        # Post-EQ: cut male chest resonance (220 Hz) + add female vocal air (4.5 kHz)
        self.b_mud, self.a_mud = make_peaking_eq(220.0, q=1.2, gain_db=-3.5, fs=fs)
        self.zi_mud = np.zeros(2, dtype=np.float64)

        self.b_air, self.a_air = make_high_shelf(4500.0, gain_db=2.5, fs=fs)
        self.zi_air = np.zeros(2, dtype=np.float64)

        self.gate_hold_chunks = 0

    def _td_psola_shift(self, buf: np.ndarray) -> np.ndarray:
        """
        Decouples throat length (formants) from vocal folds (pitch) using
        Praat's Time-Domain PSOLA to preserve natural human vocal waveform texture.
        """
        try:
            # 1. Pretend audio was sampled faster -> shifts formants & pitch up by tract_ratio
            snd = parselmouth.Sound(buf, sampling_frequency=self.fs * self.tract_ratio)

            # 2. TD-PSOLA: adjust pitch independently & stretch duration back to original
            f_min = 60.0 * self.tract_ratio
            f_max = 500.0 * self.tract_ratio
            manip = call(snd, "To Manipulation", 0.01, f_min, f_max)

            pitch_tier = call(manip, "Extract pitch tier")
            call(
                pitch_tier,
                "Multiply frequencies",
                snd.xmin,
                snd.xmax,
                self.pitch_ratio / self.tract_ratio,
            )
            call([pitch_tier, manip], "Replace pitch tier")

            dur_tier = call(manip, "Extract duration tier")
            call(dur_tier, "Add point", (snd.xmin + snd.xmax) * 0.5, self.tract_ratio)
            call([dur_tier, manip], "Replace duration tier")

            resynth = call(manip, "Get resynthesis (overlap-add)")
            out = call(resynth, "Resample", self.fs, 50)
            y = out.values[0]
        except Exception:
            return np.zeros(self.win_len, dtype=np.float64)

        if len(y) < self.win_len:
            y = np.pad(y, (0, self.win_len - len(y)))
        elif len(y) > self.win_len:
            y = y[: self.win_len]
        return y

    def process_hop(self, new_chunk: np.ndarray) -> np.ndarray:
        # 1. Clean low-end rumble continuously
        cleaned, self.zi_hp = signal.sosfilt(
            self.sos_hp, new_chunk.astype(np.float64), zi=self.zi_hp
        )

        # 2. Roll input ring buffer
        self.in_buf[: -self.hop] = self.in_buf[self.hop :]
        self.in_buf[-self.hop :] = cleaned

        # 3. Noise gate with ~240ms hold so word endings never chop off
        rms = np.sqrt(np.mean(cleaned**2) + 1e-12)
        if rms > self.gate_thresh:
            self.gate_hold_chunks = 3
        elif self.gate_hold_chunks > 0:
            self.gate_hold_chunks -= 1

        if self.gate_hold_chunks == 0:
            out = np.zeros(self.hop, dtype=np.float64)
            out[: self.fade] = self.prev_tail * self.fade_out
            self.prev_tail.fill(0.0)
            return out.astype(np.float32)

        # 4. Run TD-PSOLA pitch + formant conversion
        y = self._td_psola_shift(self.in_buf)

        # 5. SOLA phase-locked crossfade (eliminates boundary clicks & flanging)
        start_search = self.past_ctx - self.search // 2
        if np.max(np.abs(self.prev_tail)) < 1e-5:
            best_offset = self.search // 2
        else:
            region = y[start_search : start_search + self.search + self.fade]
            corr = np.correlate(region, self.prev_tail, mode="valid")
            best_offset = int(np.argmax(corr))

        idx = start_search + best_offset
        seg = y[idx : idx + self.hop + self.fade]

        out = seg[: self.hop].copy()
        out[: self.fade] = self.prev_tail * self.fade_out + seg[: self.fade] * self.fade_in
        self.prev_tail = seg[self.hop : self.hop + self.fade].copy()

        # 6. Continuous studio EQ + soft safety limiter
        out, self.zi_mud = signal.lfilter(self.b_mud, self.a_mud, out, zi=self.zi_mud)
        out, self.zi_air = signal.lfilter(self.b_air, self.a_air, out, zi=self.zi_air)
        out = np.tanh(out * 1.1) * 0.92

        return out.astype(np.float32)


def default_source():
    return subprocess.run(
        ["pactl", "get-default-source"], capture_output=True, text=True, check=True
    ).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description="Real-Time Discord Biomechanical Voice Changer")
    parser.add_argument("--mic", help="PulseAudio source to record from (default: system default)")
    parser.add_argument("--out", default="vc_out", help="PulseAudio sink to play to (default: vc_out, heard as VoiceChanger_Mic)")
    parser.add_argument("--pitch", type=float, default=1.65, help="Pitch shift ratio (default: 1.65)")
    parser.add_argument("--tract", type=float, default=1.18, help="Throat/formant ratio (default: 1.18)")
    parser.add_argument("--gate", type=float, default=-42.0, help="Noise gate threshold dB (default: -42)")
    args = parser.parse_args()
    set_handler(SIGTERM, lambda *_: sys.exit(0))

    fs = 48000
    engine = LiveBioVoiceChanger(
        fs=fs, pitch_ratio=args.pitch, tract_ratio=args.tract, gate_db=args.gate
    )
    ensure_devices()
    mic = args.mic or default_source()
    fmt = ["--raw", "--format=float32le", f"--rate={fs}", "--channels=1"]
    mic_proc = subprocess.Popen(
        ["parec", *fmt, "--latency-msec=20", f"--device={mic}"], stdout=subprocess.PIPE
    )
    play = subprocess.Popen(
        ["pacat", *fmt, "--playback", "--latency-msec=60", f"--device={args.out}"],
        stdin=subprocess.PIPE,
    )
    print(
        f"{mic} -> pitch x{args.pitch}, tract x{args.tract}, gate {args.gate} dB -> {args.out}; Ctrl+C to stop",
        file=sys.stderr,
        flush=True,
    )
    frame = engine.hop * 4
    try:
        while chunk := mic_proc.stdout.read(frame):
            if len(chunk) < frame:
                break
            out = engine.process_hop(np.frombuffer(chunk, dtype=np.float32))
            play.stdin.write(out.tobytes())
            play.stdin.flush()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        for proc in (mic_proc, play):
            proc.terminate()


if __name__ == "__main__":
    main()
