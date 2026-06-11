# Herr Pfoten TTS Studio

A desktop application for German TTS audio generation using ChatterboxMultilingualTTS with voice cloning.

## Features

- Voice cloning via reference audio (WAV or MP3)
- Per-chunk inline settings tags: `[exp:VALUE][cfg:VALUE][temp:VALUE][pause:VALUE]`
- Live preview panel showing detected chunks and their settings
- Global slider fallbacks for untagged chunks
- Threaded generation — GUI stays responsive
- Settings persistence (JSON)

## Installation

```bash
pip install customtkinter soundfile numpy chatterbox-tts
```

## Usage

Run `start.bat` or:

```bash
conda activate MoneyPrinterTurbo
python app.py
```

## Inline Tags

Add a tag line directly below any chunk to override global settings for that chunk:

```
Nur Bargeld.
[exp:0.6][cfg:0.2][temp:0.7][pause:1.0]

Ich beobachte alles.
```

Tags are optional. Chunks without tags use the global slider values.
