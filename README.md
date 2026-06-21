# Meeting Transcriber

Transcribe meetings on Windows — **Teams, Zoom, Google Meet, Slack, or any app**.
Instead of plugging into the Teams API, it captures your PC's **system audio**
(what comes out of your speakers = the other participants) and mixes in your
**microphone** (you), then transcribes everything locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Nothing is sent to
the cloud — audio stays on your machine.

## Features

- 🎙️ Captures **system/speaker audio + microphone** simultaneously (WASAPI loopback)
- 🗣️ **Who said what** — labels each line **Me** (your mic) vs **Participants** (system audio), color-coded
- 📝 **Live transcript** that updates while people talk
- 📁 **Import an audio file** (mp3, m4a, wav, flac, ogg, mp4…) and transcribe it
- 🧾 **Local summary** on stop — key points, action items, open questions, talk-time split
- 💾 Saves a timestamped **`.txt` transcript** and **`.wav` recording** on stop
- 🔒 **Fully local & private** — no cloud, no integrations
- 📴 **Offline mode** — load models locally with **zero network access** (for isolated/private networks)
- 🌍 Multiple languages + selectable model size (accuracy vs. speed)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Double-click **`run.bat`**, or:

```powershell
.venv\Scripts\python.exe app.py
```

The first run downloads the chosen Whisper model (the default `small` is ~460 MB).

## How to use

1. Pick your **Speaker** (the output device the call plays through) and **Microphone**.
2. Choose a **Model** and **Language** (Auto-detect works fine).
3. Click **● Start**, run your meeting, then **■ Stop & Save**.
4. Find your transcript and audio in the **`Recordings/`** folder.

## Import an existing recording

Click **📁 Import audio…**, pick an `.mp3` / `.m4a` / `.wav` / `.flac` / etc., and
it transcribes the file (decoded natively via PyAV — no ffmpeg install needed),
shows timestamps, and writes `Recordings/<filename>_<timestamp>.txt` with the
summary on top. Great for transcribing past meeting recordings.

## Offline mode (isolated / private networks)

By default the first run downloads the chosen model from Hugging Face. On a
locked-down network that download is blocked. To run with **zero outbound
connections**:

1. **On a machine with internet**, pre-cache the model(s) into `./models`:
   ```powershell
   .venv\Scripts\python.exe download_models.py small        # or: tiny base small medium large-v3
   ```
2. **Copy the whole project folder** (including `./models`) to the offline machine.
3. In the app, tick **“Offline (local models only — no network)”** and pick the
   same model size you downloaded.

In offline mode the app never contacts the network; if the selected model isn't
in `./models` it fails fast with a clear message instead of trying to download.

> **Antivirus / EDR note:** capturing system audio + mic is behaviorally similar
> to surveillance tools, so managed endpoint protection (CrowdStrike, Defender for
> Endpoint, etc.) may flag the *behavior*. Add a folder exclusion for the project
> (the sanctioned approach on managed machines), keep it as Python scripts rather
> than a packaged `.exe` (PyInstaller exes are frequently false-flagged), and
> confirm meeting-recording is allowed under your org's policy/consent rules.

## Model sizes (accuracy ↔ speed)

| Model      | Size    | Notes                                  |
|------------|---------|----------------------------------------|
| `tiny`     | ~75 MB  | Fastest, lowest accuracy               |
| `base`     | ~145 MB | Fast                                   |
| `small`    | ~460 MB | **Default** — good balance             |
| `medium`   | ~1.5 GB | More accurate, slower on CPU           |
| `large-v3` | ~3 GB   | Best accuracy; needs a strong CPU/GPU  |

> On a CPU, `small` transcribes comfortably in real time. For `medium`/`large`
> a GPU helps a lot — change `device="cuda"` in `transcriber.py` if you have an
> NVIDIA GPU with CUDA set up.

## Notes & tips

- **Hear nothing captured?** Make sure the **Speaker** dropdown matches the
  device your meeting audio actually plays through, then hit *Refresh devices*.
- **Speaker labels work best with headphones.** Your mic is labeled "Me" and the
  call audio is "Participants". If you use open speakers, your mic also picks up
  the participants, blurring the split — headphones keep it clean.
- All remote people are grouped as one **"Participants"** label. Telling
  individual remote speakers apart needs a heavy ML model (pyannote) and is left
  out to keep the app lightweight.
- The **summary** is heuristic (local, no LLM): it surfaces likely key points and
  action items by keyword/frequency — quick and private, but review it.
- Each meeting saves as `Recordings/meeting_YYYY-MM-DD_HH-MM-SS.{txt,wav}`. The
  `.txt` starts with the summary, followed by the full timestamped transcript.

## Privacy

All audio and transcription happen on your computer. The only network access is
the one-time model download from Hugging Face on first use.
