# Whisper Batch Transcription

Batch speech-to-text transcription using [OpenAI Whisper](https://github.com/openai/whisper)
(`large` model). Walks a `MALE`/`FEMALE` dataset structure and writes a `.txt`
transcript next to each audio file.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate

# Install PyTorch (with CUDA support if available, adjust cu1xx to your CUDA version,
# or drop --index-url entirely for CPU-only)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Pretrained model

This project uses Whisper's **`large`** model. It is downloaded automatically on
first run via `whisper.load_model("large")` and cached under `~/.cache/whisper`.

## Expected data layout

```
data/source_data/
├── FEMALE/
│   └── *.wav | *.mp3 | *.m4a | *.flac | *.ogg
└── MALE/
    └── *.wav | *.mp3 | *.m4a | *.flac | *.ogg
```

## Usage

```bash
python transcribe_whisper.py
```

For every audio file directly under `data/source_data/MALE/` and
`data/source_data/FEMALE/`, transcribes it (English, GPU fp16 if available) and writes
a same-named `.txt` file next to it. Files that already have a `.txt` transcript are
skipped.

Edit `input_directory` and `model_size` at the bottom of `transcribe_whisper.py` to
change the dataset path or use a smaller/faster Whisper model (`tiny`, `base`, `small`,
`medium`, `large`).
