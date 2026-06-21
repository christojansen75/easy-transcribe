"""Live transcription with faster-whisper, with per-stream speaker labels.

A single Whisper model processes two audio streams sequentially (so there are no
thread-safety issues and only one model is loaded):

- the "Participants" stream (system/speaker loopback)
- the "Me" stream (microphone)

Each finalized segment is emitted via on_text(speaker, text, wall_time), where
wall_time is the approximate real-world time the line was spoken (used to order
the two streams into a single timeline).
"""

from __future__ import annotations

import threading
import time

import numpy as np

SAMPLE_RATE = 16000


def build_model(model_size, download_root=None, offline=False, device="cpu", compute_type="int8"):
    """Create a WhisperModel.

    download_root : folder to store/look for models (keeps them inside the project
                    so they can be copied to an offline machine).
    offline       : if True, never touch the network (local_files_only) — required
                    on isolated/private networks.
    """
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=download_root,
        local_files_only=offline,
    )


def transcribe_path(model, path, language=None, progress=None):
    """Transcribe an audio file (mp3/m4a/wav/flac/…) via faster-whisper/PyAV.

    Yields (start, end, text). `progress(fraction)` is called as it advances.
    """
    segments, info = model.transcribe(
        path, language=language, vad_filter=True, beam_size=1
    )
    total = getattr(info, "duration", 0) or 0
    for seg in segments:
        text = seg.text.strip()
        if progress and total:
            progress(min(1.0, (seg.end or 0) / total))
        if text:
            yield (seg.start or 0.0, seg.end or 0.0, text)
    if progress:
        progress(1.0)


class DualTranscriber:
    def __init__(
        self,
        sys_q=None,
        mic_q=None,
        on_text=None,
        model_size="small",
        language=None,
        window_seconds=8.0,
        device="cpu",
        compute_type="int8",
        download_root=None,
        offline=False,
    ):
        self.download_root = download_root
        self.offline = offline
        self.sources = []
        if sys_q is not None:
            self.sources.append(("Participants", sys_q))
        if mic_q is not None:
            self.sources.append(("Me", mic_q))

        self.on_text = on_text or (lambda *a: None)
        self.model_size = model_size
        self.language = language
        self.window = int(window_seconds * SAMPLE_RATE)
        self.device = device
        self.compute_type = compute_type

        self.model = None
        self.status = "idle"
        self.error = None
        self._stop = threading.Event()
        self._thread = None

    def load_model(self):
        self.status = "loading model"
        self.model = build_model(
            self.model_size,
            download_root=self.download_root,
            offline=self.offline,
            device=self.device,
            compute_type=self.compute_type,
        )
        self.status = "ready"

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=60)

    def _run(self):
        try:
            if self.model is None:
                self.load_model()
            self.status = "listening"

            # Per-source: buffer of samples + wall-clock time the buffer started.
            bufs = {label: np.zeros(0, dtype=np.float32) for label, _ in self.sources}
            starts = {label: None for label, _ in self.sources}

            while not self._stop.is_set():
                got_any = False
                for label, q in self.sources:
                    while not q.empty():
                        ts, block = q.get()
                        if starts[label] is None:
                            starts[label] = ts
                        bufs[label] = np.concatenate([bufs[label], block])
                        got_any = True

                for label, _ in self.sources:
                    if len(bufs[label]) >= self.window:
                        self._flush(label, bufs[label], starts[label])
                        bufs[label] = np.zeros(0, dtype=np.float32)
                        starts[label] = None

                if not got_any:
                    time.sleep(0.1)

            # Drain whatever is left after Stop.
            for label, q in self.sources:
                while not q.empty():
                    ts, block = q.get()
                    if starts[label] is None:
                        starts[label] = ts
                    bufs[label] = np.concatenate([bufs[label], block])
            for label, _ in self.sources:
                if len(bufs[label]) > SAMPLE_RATE // 2:
                    self._flush(label, bufs[label], starts[label])
            self.status = "done"
        except Exception as e:
            self.error = str(e)
            self.status = "error"

    def _flush(self, label: str, audio: np.ndarray, start_time: float):
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400),
            beam_size=1,
        )
        base = start_time if start_time is not None else time.time()
        for seg in segments:
            text = seg.text.strip()
            if text:
                self.on_text(label, text, base + (seg.start or 0.0))
