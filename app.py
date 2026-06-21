"""Meeting Transcriber -- lightweight, fully-local desktop app.

Captures system/speaker audio (the other people in your Teams/Zoom/Meet call)
and your microphone as SEPARATE streams, so the live transcript is labeled
"Me" vs "Participants". On stop it saves a .txt transcript + .wav recording and
generates a local summary (key points + action items). No cloud, no integrations.

Run:  python app.py   (or double-click run.bat)
"""

from __future__ import annotations

import datetime as dt
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog

import soundfile as sf

import audio
from transcriber import DualTranscriber, build_model, transcribe_path
from summary import build_summary

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = os.path.join(BASE_DIR, "Recordings")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODELS = ["tiny", "base", "small", "medium", "large-v3"]
LANGUAGES = {"Auto-detect": None, "English": "en", "Afrikaans": "af",
             "French": "fr", "German": "de", "Spanish": "es", "Dutch": "nl"}

COLORS = {"Me": "#1565c0", "Participants": "#2e7d32",
          "Speaker": "#6a1b9a", "System": "#777777"}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Meeting Transcriber")
        root.geometry("860x660")
        root.minsize(680, 500)

        self.capture = None
        self.transcriber = None
        self.recording = False
        self.text_q: "queue.Queue[tuple[str, str, float]]" = queue.Queue()
        self.lines: list[tuple[float, str, str]] = []  # (wall_time, speaker, text)

        self._build_ui()
        self._refresh_devices()
        self.root.after(150, self._poll)

    # ---------- UI ----------
    def _build_ui(self):
        pad = dict(padx=6, pady=4)
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="Speaker (system audio):").grid(row=0, column=0, sticky="w")
        self.speaker_cb = ttk.Combobox(top, state="readonly", width=42)
        self.speaker_cb.grid(row=0, column=1, sticky="we", padx=4)

        ttk.Label(top, text="Microphone:").grid(row=1, column=0, sticky="w")
        self.mic_cb = ttk.Combobox(top, state="readonly", width=42)
        self.mic_cb.grid(row=1, column=1, sticky="we", padx=4)
        self.mic_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Capture my mic (\"Me\")", variable=self.mic_var).grid(
            row=1, column=2, sticky="w", padx=8
        )

        ttk.Label(top, text="Model:").grid(row=2, column=0, sticky="w")
        self.model_cb = ttk.Combobox(top, state="readonly", width=12, values=MODELS)
        self.model_cb.set("small")
        self.model_cb.grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(top, text="Language:").grid(row=2, column=1, sticky="e")
        self.lang_cb = ttk.Combobox(
            top, state="readonly", width=14, values=list(LANGUAGES.keys())
        )
        self.lang_cb.set("Auto-detect")
        self.lang_cb.grid(row=2, column=2, sticky="w", padx=4)

        self.offline_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="Offline (local models only — no network)",
            variable=self.offline_var,
        ).grid(row=0, column=2, sticky="w", padx=8)
        top.columnconfigure(1, weight=1)

        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)
        self.start_btn = ttk.Button(btns, text="● Start", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(btns, text="■ Stop & Save", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.import_btn = ttk.Button(btns, text="📁 Import audio…", command=self.import_file)
        self.import_btn.pack(side="left", padx=4)
        ttk.Button(btns, text="↻ Refresh devices", command=self._refresh_devices).pack(side="left", padx=4)
        ttk.Button(btns, text="Clear", command=self._clear).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(self.root, textvariable=self.status_var, foreground="#555").pack(
            anchor="w", padx=10
        )

        self.text = scrolledtext.ScrolledText(self.root, wrap="word", font=("Segoe UI", 11))
        self.text.pack(fill="both", expand=True, padx=10, pady=8)
        for label, color in COLORS.items():
            self.text.tag_configure(label, foreground=color)
        self.text.tag_configure("summary", foreground="#000000", font=("Consolas", 10))
        self.text.configure(state="disabled")

    def _refresh_devices(self):
        speakers = audio.list_speakers()
        mics = audio.list_microphones()
        self.speaker_cb["values"] = [n for _, n in speakers]
        self.mic_cb["values"] = [n for _, n in mics]
        ds, dm = audio.default_speaker_name(), audio.default_microphone_name()
        names_s = [n for _, n in speakers]
        names_m = [n for _, n in mics]
        if ds in names_s:
            self.speaker_cb.set(ds)
        elif speakers:
            self.speaker_cb.current(0)
        if dm in names_m:
            self.mic_cb.set(dm)
        elif mics:
            self.mic_cb.current(0)

    # ---------- actions ----------
    def start(self):
        if self.recording:
            return
        speaker = self.speaker_cb.get() or None
        mic = self.mic_cb.get() or None
        model = self.model_cb.get()
        language = LANGUAGES.get(self.lang_cb.get())

        self.capture = audio.AudioCapture(
            speaker_name=speaker, mic_name=mic, capture_mic=self.mic_var.get()
        )
        self.transcriber = DualTranscriber(
            sys_q=self.capture.sys_q,
            mic_q=self.capture.mic_q if self.mic_var.get() else None,
            on_text=self._on_text,
            model_size=model,
            language=language,
            download_root=MODELS_DIR,
            offline=self.offline_var.get(),
        )

        self.recording = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._set_status(f"Loading '{model}' model… (first run downloads it)")
        threading.Thread(target=self._start_worker, daemon=True).start()

    def _start_worker(self):
        try:
            self.transcriber.load_model()
            self.capture.start()
            self.transcriber.start()
            self._set_status("● Recording — transcribing live (Me / Participants)…")
        except Exception as e:
            self._set_status(f"Error: {e}")
            self.recording = False
            self.root.after(0, lambda: self.start_btn.config(state="normal"))
            self.root.after(0, lambda: self.stop_btn.config(state="disabled"))

    def stop(self):
        if not self.recording:
            return
        self._set_status("Stopping, finalizing transcript & building summary…")
        self.stop_btn.config(state="disabled")
        threading.Thread(target=self._stop_worker, daemon=True).start()

    def _stop_worker(self):
        try:
            if self.capture:
                self.capture.stop()
            if self.transcriber:
                self.transcriber.stop()
            # let any final queued lines drain into self.lines before summarizing
            self.root.after(300, self._finalize)
        except Exception as e:
            self._set_status(f"Error while saving: {e}")
            self.recording = False
            self.root.after(0, lambda: self.start_btn.config(state="normal"))

    def _finalize(self):
        # pull any remaining text out of the queue now
        self._drain_text_queue()
        try:
            self._save()
        except Exception as e:
            self._set_status(f"Error while saving: {e}")
        self.recording = False
        self.start_btn.config(state="normal")

    def _save(self):
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = os.path.join(RECORDINGS_DIR, f"meeting_{stamp}")

        ordered = sorted(self.lines, key=lambda x: x[0])
        speaker_lines = [(spk, txt) for _, spk, txt in ordered]

        duration = None
        if self.capture and self.capture.start_time:
            duration = (ordered[-1][0] - self.capture.start_time) if ordered else None

        summary = build_summary(speaker_lines, duration)

        # WAV
        if self.capture:
            data = self.capture.get_mixed_audio()
            if data.size:
                sf.write(base + ".wav", data, audio.SAMPLE_RATE, subtype="PCM_16")

        # TXT: summary first, then full transcript
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(summary)
            f.write("\n\n")
            f.write("FULL TRANSCRIPT\n")
            f.write("=" * 50 + "\n\n")
            for t, spk, txt in ordered:
                ts = dt.datetime.fromtimestamp(t).strftime("%H:%M:%S")
                f.write(f"[{ts}] {spk}: {txt}\n")

        # show summary in the pane
        self.text.configure(state="normal")
        self.text.insert("end", "\n" + "─" * 60 + "\n", "summary")
        self.text.insert("end", summary + "\n", "summary")
        self.text.configure(state="disabled")
        self.text.see("end")
        self._set_status(f"Saved transcript, audio & summary to: {RECORDINGS_DIR}")

    # ---------- import an audio file ----------
    def import_file(self):
        if self.recording:
            return
        path = filedialog.askopenfilename(
            title="Select an audio file to transcribe",
            filetypes=[
                ("Audio files", "*.mp3 *.wav *.m4a *.flac *.ogg *.aac *.wma *.mp4"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.start_btn.config(state="disabled")
        self.import_btn.config(state="disabled")
        self._set_status(f"Transcribing {os.path.basename(path)} …")
        threading.Thread(target=self._import_worker, args=(path,), daemon=True).start()

    def _import_worker(self, path):
        results = []  # (start_sec, text)
        try:
            model = build_model(
                self.model_cb.get(),
                download_root=MODELS_DIR,
                offline=self.offline_var.get(),
            )
            language = LANGUAGES.get(self.lang_cb.get())
            for start, end, text in transcribe_path(model, path, language=language):
                results.append((start, text))
                self.root.after(0, self._append_import_line, start, text)
                self.root.after(
                    0, self._set_status,
                    f"Transcribing {os.path.basename(path)} … {int(start)}s",
                )
            self.root.after(0, self._finalize_import, path, results)
        except Exception as e:
            msg = str(e)
            hint = ""
            if self.offline_var.get() and ("local_files_only" in msg or "not find" in msg.lower()):
                hint = ("  — model not found locally. Run download_models.py first "
                        "or untick Offline.")
            self.root.after(0, self._set_status, f"Import error: {msg}{hint}")
            self.root.after(0, self._reset_buttons)

    def _append_import_line(self, start, text):
        ts = f"{int(start) // 60:02d}:{int(start) % 60:02d}"
        self.text.configure(state="normal")
        self.text.insert("end", f"[{ts}] ", "System")
        self.text.insert("end", "Speaker: ", "Speaker")
        self.text.insert("end", f"{text}\n")
        self.text.configure(state="disabled")
        self.text.see("end")

    def _finalize_import(self, path, results):
        try:
            os.makedirs(RECORDINGS_DIR, exist_ok=True)
            speaker_lines = [("Speaker", t) for _, t in results]
            duration = results[-1][0] if results else None
            summary = build_summary(speaker_lines, duration)

            name = os.path.splitext(os.path.basename(path))[0]
            stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            out = os.path.join(RECORDINGS_DIR, f"{name}_{stamp}.txt")
            with open(out, "w", encoding="utf-8") as f:
                f.write(f"Source file: {path}\n\n")
                f.write(summary)
                f.write("\n\nFULL TRANSCRIPT\n" + "=" * 50 + "\n\n")
                for start, text in results:
                    ts = f"{int(start) // 60:02d}:{int(start) % 60:02d}"
                    f.write(f"[{ts}] {text}\n")

            self.text.configure(state="normal")
            self.text.insert("end", "\n" + "─" * 60 + "\n", "summary")
            self.text.insert("end", summary + "\n", "summary")
            self.text.configure(state="disabled")
            self.text.see("end")
            self._set_status(f"Done — transcript & summary saved to {out}")
        except Exception as e:
            self._set_status(f"Error saving import: {e}")
        finally:
            self._reset_buttons()

    def _reset_buttons(self):
        self.start_btn.config(state="normal")
        self.import_btn.config(state="normal")

    def _clear(self):
        self.lines.clear()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    # ---------- plumbing ----------
    def _on_text(self, speaker: str, text: str, wall_time: float):
        self.text_q.put((speaker, text, wall_time))

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _drain_text_queue(self):
        drained = False
        while not self.text_q.empty():
            speaker, text, wt = self.text_q.get()
            self.lines.append((wt, speaker, text))
            ts = dt.datetime.fromtimestamp(wt).strftime("%H:%M:%S")
            tag = speaker if speaker in COLORS else "System"
            self.text.configure(state="normal")
            self.text.insert("end", f"[{ts}] ", "System")
            self.text.insert("end", f"{speaker}: ", tag)
            self.text.insert("end", f"{text}\n")
            self.text.configure(state="disabled")
            drained = True
        if drained:
            self.text.see("end")

    def _poll(self):
        if self.capture and self.capture.error:
            self._set_status(f"Audio error: {self.capture.error}")
            self.capture.error = None
        if self.transcriber and self.transcriber.error:
            self._set_status(f"Transcriber error: {self.transcriber.error}")
            self.transcriber.error = None
        self._drain_text_queue()
        self.root.after(150, self._poll)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
