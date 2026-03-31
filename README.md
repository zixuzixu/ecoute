
# Ecoute

Ecoute is a live transcription tool that provides real-time transcripts for both the user's microphone input (You) and the user's speakers output (Speaker) in a textbox.

## Demo

https://github.com/user-attachments/assets/5616421f-838d-439f-8b15-0df7b8d33459

## Architecture

```
main.py                         Entry point, GUI (CustomTkinter), threading
AudioRecorder.py                Mic & speaker audio capture (platform-specific)
AudioTranscriber.py             Real-time transcription pipeline
TranscriberModels.py            Model abstraction (local Whisper / OpenAI API)
custom_speech_recognition/      Forked speech_recognition library
  __init__.py                   Microphone, Recognizer, AudioSource
  audio.py                      AudioData (PCM/WAV/AIFF/FLAC conversion)
  recognizers/whisper.py        OpenAI Whisper API wrapper
  exceptions.py                 Custom exceptions
```

**Data flow:**

```
Microphone ─> Queue ─┐
                      ├─> AudioTranscriber ─> Whisper Model ─> GUI (300ms refresh)
Speaker ───> Queue ──┘
```

- Two background threads capture audio from microphone and speaker
- Audio data is queued with timestamps as `(raw_bytes, datetime)` tuples
- The transcription thread drains both queues, detects phrase boundaries (3s silence), writes temp WAV files, and feeds them to the model
- Transcripts are merged chronologically and displayed in the GUI

## Getting Started

### Prerequisites

- Python >= 3.11
- FFmpeg
- (Optional) An OpenAI API key for `--api` mode

### Installation

#### macOS

```bash
# Install system dependencies
brew install ffmpeg portaudio

# Clone and set up
git clone https://github.com/SevaSk/ecoute
cd ecoute
uv sync

# (Optional) For speaker audio capture, install BlackHole
brew install blackhole-2ch
# Then open Audio MIDI Setup, create a "Multi-Output Device"
# that includes both your speakers and BlackHole.
# Set the Multi-Output Device as your system output.
```

#### Windows

```bash
# Install FFmpeg via Chocolatey (run PowerShell as Admin)
choco install ffmpeg

# Clone and set up
git clone https://github.com/SevaSk/ecoute
cd ecoute
uv sync
```

#### (Optional) OpenAI API Key

Set the `OPENAI_API_KEY` environment variable:

```bash
export OPENAI_API_KEY="your-api-key"
```

### Running

```bash
# Local model (tiny.en, English only, no API key needed)
uv run python main.py

# OpenAI Whisper API (faster, multi-language, requires API key)
uv run python main.py --api
```

### Running Tests

```bash
uv run pytest tests/ -v
```

## Platform Support

| Feature | Windows | macOS |
|---------|---------|-------|
| Microphone capture | WASAPI | CoreAudio (PyAudio) |
| Speaker capture | WASAPI loopback | BlackHole virtual audio device |
| Local transcription | CPU / CUDA GPU | CPU |
| API transcription | Yes | Yes |

**macOS speaker capture** requires [BlackHole](https://existential.audio/blackhole/):

1. `brew install blackhole-2ch`
2. Open **Audio MIDI Setup** > Create **Multi-Output Device** with your speakers + BlackHole
3. Set the Multi-Output Device as system output
4. Ecoute auto-detects BlackHole as the speaker input source

Without BlackHole, Ecoute will still run but the speaker channel falls back to the default microphone.

## Transcription Models

| Model | Flag | Speed | Languages | Cost |
|-------|------|-------|-----------|------|
| faster-whisper `tiny.en` | (default) | Fast (local) | English only | Free |
| OpenAI Whisper API | `--api` | Faster | Multi-language | OpenAI credits |

The local model runs on CPU with int8 quantization (or CUDA float32 if available). No internet connection required.

## Key Parameters

| Parameter | Value | Location |
|-----------|-------|----------|
| `RECORD_TIMEOUT` | 3s | `AudioRecorder.py` |
| `ENERGY_THRESHOLD` | 1000 | `AudioRecorder.py` |
| `PHRASE_TIMEOUT` | 3.05s | `AudioTranscriber.py` |
| `MAX_PHRASES` | 10 | `AudioTranscriber.py` |
| UI refresh interval | 300ms | `main.py` |

## Limitations

- **Default devices only:** Ecoute uses the system default microphone and speaker. Change your default device in system settings to use a different one.
- **Local model accuracy:** The `tiny.en` model trades accuracy for speed. Accents and uncommon words may not be recognized well.
- **English only (local):** The local model only supports English. Use `--api` for other languages.
- **macOS speaker capture:** Requires manual BlackHole setup. No native loopback API exists on macOS.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.
