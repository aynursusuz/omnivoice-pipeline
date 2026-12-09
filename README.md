# omnivoice-pipeline

Text generation for OmniVoice voice design. The script writes short
conversational lines in nine languages, each with a voice instruction.
This repository produces texts only; it does not run OmniVoice or create audio.

- Languages: ja, zh, th, es, it, de, fr, ru, tr
- 53 everyday scenarios (commute, work, restaurant, fear, joy, whisper and
  others), each with an emotion
- Lines include hesitations and OmniVoice non-verbal tags such as
  `[laughter]` and `[sigh]`
- Included data: 9 files in `output/`, 10,000 lines per language (90,000 in total)

## Setup

Python 3.10+ and a DeepSeek API key.

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="..."
```

## Usage

```bash
python generate_texts.py --lang ja           # one language
python generate_texts.py --lang all          # all nine languages
python generate_texts.py --lang ja --clone   # writes ja_clone_texts.json
```

Use `--exclude-dir PATH` to skip lines that already exist in another
directory of JSON files.

Each language targets 10,000 unique lines of 30-150 characters. The script
resumes from an existing output file and re-runs until the target is reached.

## Output

`output/<lang>_texts.json` is a JSON list of objects:

| Field | Example |
|---|---|
| `text` | `[sigh] Es que no sé, de verdad.` |
| `instruct` | `male, middle-aged, medium pitch` |
| `emotion` | `worried` |
| `speaker` | `es_speaker_00001` |

## License

MIT
