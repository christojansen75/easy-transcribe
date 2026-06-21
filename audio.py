"""Audio capture: records system/speaker loopback and the microphone as two
SEPARATE streams so the transcriber can label who said what.

- System/speaker loopback (WASAPI)  -> "Participants" (the other people in the call)
- Microphone                        -> "Me" (you)

Both are captured at 16 kHz mono (what Whisper wants). A mixed copy is also kept
so the whole meeting can be saved as a single .wav file.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import soundcard as sc

SAMPLE_RATE = 16000
BLOCK = 1600  # 0.1s blocks


def list_speakers():
    return [(str(s.name), s.name) for s in sc.all_speakers()]


def list_microphones():
    return [(str(m.name), m.name) for m in sc.all_microphones(include_loopback=False)]


def default_speaker_name():
    try:
        return sc.default_speaker().name
    except Exception:
        return None


def default_microphone_name():
    try:
        return sc.default_microphone().name
    except Exception:
        return None


class AudioCapture:
    """Captures speaker loopback + (optional) mic as separate, timestamped streams.

    Each queue holds (wall_time, np.float32 block). `sys_q` is the participants'
    audio, `mic_q` is yours. `frames_mix` accumulates a mixed mono copy for the WAV.
    """

    def __init__(self, speaker_name=None, mic_name=None, capture_mic=True):
        self.speaker_name = speaker_name or default_speaker_name()
        self.mic_name = mic_name or default_microphone_name()
        self.capture_mic = capture_mic and self.mic_name is not None

        self.sys_q: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue()
        self.mic_q: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue()
        self.frames_mix: list[np.ndarray] = []

        self.start_time = None
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def start(self):
        self._stop.clear()
        self.start_time = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def get_mixed_audio(self) -> np.ndarray:
        if not self.frames_mix:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.frames_mix)

    def _run(self):
        try:
            spk = sc.get_microphone(id=self.speaker_name, include_loopback=True)
            spk_rec = spk.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK)

            mic = sc.get_microphone(id=self.mic_name) if self.capture_mic else None
            mic_rec = (
                mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK)
                if mic
                else None
            )

            with spk_rec as sr:
                mic_ctx = mic_rec.__enter__() if mic_rec else None
                try:
                    while not self._stop.is_set():
                        now = time.time()
                        sp = sr.record(numframes=BLOCK)
                        sp = (sp[:, 0] if sp.ndim > 1 else sp).astype(np.float32)
                        self.sys_q.put((now, sp))

                        if mic_ctx is not None:
                            mc = mic_ctx.record(numframes=BLOCK)
                            mc = (mc[:, 0] if mc.ndim > 1 else mc).astype(np.float32)
                            self.mic_q.put((now, mc))
                            n = min(len(sp), len(mc))
                            mixed = np.clip(sp[:n] + mc[:n], -1.0, 1.0).astype(np.float32)
                        else:
                            mixed = sp

                        self.frames_mix.append(mixed)
                finally:
                    if mic_ctx is not None:
                        mic_rec.__exit__(None, None, None)
        except Exception as e:
            self.error = str(e)
            time.sleep(0.1)
