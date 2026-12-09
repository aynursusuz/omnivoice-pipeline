#!/usr/bin/env python3
"""Generate natural conversational texts per language for OmniVoice.

Generates texts for: ja, zh, th, es, it, de, fr, ru, tr
Each language gets 10K unique texts with OmniVoice-format voice instructions.
Results are written to output/<lang>_texts.json (or <lang>_clone_texts.json
with --clone).

Based on DailyDialog patterns:
- Real everyday scenarios with emotional arcs
- Natural disfluencies (hesitation, self-correction, trailing off)
- Varied registers (casual, professional, intimate)
- Non-verbal cues: [laughter], [sigh], [surprise-ah]

Usage:
    export DEEPSEEK_API_KEY="sk-..."
    python generate_texts.py --lang ja
    python generate_texts.py --lang all
    python generate_texts.py --lang ja --exclude-dir /path/to/other/texts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

OUTPUT_DIR = Path(__file__).parent / "output"
TOTAL = 10_000  # target number of texts per language
MAX_CONCURRENT = 50
MAX_RETRIES = 5
PER_CALL = 10  # utterances requested per API call
MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"
TEMPERATURE = 1.0
MAX_TOKENS_PER_TEXT = 150
MIN_CHARS = 30
MAX_CHARS = 150
SEED = 42
OVERSAMPLE_FACTOR = 1.3  # extra calls to compensate for filtered/duplicate lines
SAVE_EVERY = 50  # write partial results every N completed calls
MAX_FILL_PASSES = 20  # extra passes to top up a language that came up short

# Quote characters stripped from both ends of each generated line.
STRIP_CHARS = ["「", "」", "『", "』", "«", "»", "‹", "›", "\u201c", "\u201d", "\u2018", "\u2019"]

# OmniVoice voice design attributes
GENDERS = ["male", "female"]
AGES = ["young", "middle-aged", "elderly"]

LANGUAGES = {
    "ja": {"name": "Japanese", "native": "日本語"},
    "zh": {"name": "Chinese", "native": "中文"},
    "th": {"name": "Thai", "native": "ภาษาไทย"},
    "es": {"name": "Spanish", "native": "Español"},
    "it": {"name": "Italian", "native": "Italiano"},
    "de": {"name": "German", "native": "Deutsch"},
    "fr": {"name": "French", "native": "Français"},
    "ru": {"name": "Russian", "native": "Русский"},
    "tr": {"name": "Turkish", "native": "Türkçe"},
}


def log(msg: str) -> None:
    """Print a timestamped message."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ── Scenarios (language-agnostic, translated by the LLM) ──────────────

SCENARIOS = [
    # Morning / Wake up
    {"scene": "Just woke up, talking to someone while still half-asleep, complaining about the alarm.",
     "emotion": "tired", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "Morning rush, running late for work, panicking while getting ready.",
     "emotion": "panic", "instruct_opts": ["high pitch"]},

    # Commute
    {"scene": "Stuck in traffic or a delayed train, frustrated and venting on the phone.",
     "emotion": "frustrated", "instruct_opts": ["medium pitch", "low pitch"]},
    {"scene": "On a quiet morning bus, whispering to a friend about something funny that happened.",
     "emotion": "whisper", "instruct_opts": ["whisper"]},

    # Work / Office
    {"scene": "Small talk with a coworker about weekend plans during a coffee break.",
     "emotion": "casual", "instruct_opts": ["medium pitch"]},
    {"scene": "Presenting an idea nervously in a meeting, trying to sound confident.",
     "emotion": "nervous", "instruct_opts": ["medium pitch", "high pitch"]},
    {"scene": "Complaining to a friend about a terrible boss or annoying coworker.",
     "emotion": "angry", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "Getting praised by the boss, feeling happy and proud.",
     "emotion": "happy", "instruct_opts": ["high pitch", "medium pitch"]},

    # Food / Restaurant
    {"scene": "Excitedly telling a friend about an amazing restaurant you just discovered.",
     "emotion": "excited", "instruct_opts": ["high pitch", "medium pitch"]},
    {"scene": "Ordering food at a restaurant, being indecisive and changing your mind.",
     "emotion": "casual", "instruct_opts": ["medium pitch"]},
    {"scene": "Complaining about food that arrived cold or wrong order.",
     "emotion": "angry", "instruct_opts": ["low pitch", "medium pitch"]},

    # Shopping
    {"scene": "Haggling at a market or asking for a discount, being persuasive.",
     "emotion": "persuasive", "instruct_opts": ["medium pitch"]},
    {"scene": "Excitedly finding something you've wanted for a long time on sale.",
     "emotion": "excited", "instruct_opts": ["high pitch"]},
    {"scene": "Returning a defective product, frustrated with customer service.",
     "emotion": "frustrated", "instruct_opts": ["low pitch", "medium pitch"]},

    # Fear / Horror
    {"scene": "Home alone at night, heard a strange noise, calling someone scared.",
     "emotion": "scared", "instruct_opts": ["whisper", "high pitch"]},
    {"scene": "Walking alone on a dark street, feeling followed, whispering into phone.",
     "emotion": "scared", "instruct_opts": ["whisper"]},
    {"scene": "Just experienced an earthquake, panicking and checking on family.",
     "emotion": "panic", "instruct_opts": ["high pitch"]},

    # Sadness
    {"scene": "Pet just passed away, crying while talking to a friend about it.",
     "emotion": "sad", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "Got rejected from dream job, feeling defeated and talking to parent.",
     "emotion": "sad", "instruct_opts": ["low pitch"]},
    {"scene": "Best friend is moving far away, saying goodbye with mixed emotions.",
     "emotion": "sad", "instruct_opts": ["medium pitch"]},
    {"scene": "Breakup, crying and venting to best friend on the phone late at night.",
     "emotion": "sad", "instruct_opts": ["low pitch", "medium pitch"]},

    # Joy / Celebration
    {"scene": "Just got accepted to university, calling parents with the news.",
     "emotion": "excited", "instruct_opts": ["high pitch", "very high pitch"]},
    {"scene": "Friend just had a baby, congratulating them with pure joy.",
     "emotion": "happy", "instruct_opts": ["high pitch", "medium pitch"]},
    {"scene": "Won a prize or lottery, can't believe it, telling everyone.",
     "emotion": "excited", "instruct_opts": ["high pitch"]},
    {"scene": "Wedding day, emotional speech to partner or guests.",
     "emotion": "emotional", "instruct_opts": ["medium pitch"]},

    # Whisper / Secret
    {"scene": "In a library, secretly gossiping about someone to a friend.",
     "emotion": "whisper", "instruct_opts": ["whisper"]},
    {"scene": "Baby is sleeping, tip-toeing around, whispering to partner.",
     "emotion": "whisper", "instruct_opts": ["whisper"]},
    {"scene": "Planning a surprise party, whispering so the person doesn't hear.",
     "emotion": "whisper", "instruct_opts": ["whisper"]},
    {"scene": "In class/meeting, secretly telling neighbor something hilarious.",
     "emotion": "whisper", "instruct_opts": ["whisper"]},

    # Laughter / Comedy
    {"scene": "Telling a friend about an embarrassing thing that happened to you.",
     "emotion": "laughing", "instruct_opts": ["medium pitch", "high pitch"]},
    {"scene": "Watching a comedy show together, can't stop laughing, trying to talk.",
     "emotion": "laughing", "instruct_opts": ["high pitch"]},
    {"scene": "Drunk at a party, telling exaggerated stories, high energy.",
     "emotion": "excited", "instruct_opts": ["high pitch", "medium pitch"]},

    # Anger / Argument
    {"scene": "Someone cut in line, confronting them about it.",
     "emotion": "angry", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "Argument with partner about household chores, getting heated.",
     "emotion": "angry", "instruct_opts": ["medium pitch", "low pitch"]},
    {"scene": "Road rage, yelling at another driver from inside the car.",
     "emotion": "angry", "instruct_opts": ["low pitch"]},

    # Worry / Anxiety
    {"scene": "Child is sick, worried parent calling the doctor.",
     "emotion": "worried", "instruct_opts": ["medium pitch", "high pitch"]},
    {"scene": "Before a big exam or interview, nervous self-talk or calling friend.",
     "emotion": "nervous", "instruct_opts": ["high pitch", "medium pitch"]},
    {"scene": "Waiting for medical test results, anxious and confiding in someone.",
     "emotion": "worried", "instruct_opts": ["low pitch", "medium pitch"]},

    # Nostalgia
    {"scene": "Looking at old photos, reminiscing about school days with a friend.",
     "emotion": "nostalgic", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "Visiting hometown after years, emotional about how things changed.",
     "emotion": "nostalgic", "instruct_opts": ["medium pitch"]},

    # Romance
    {"scene": "Confessing feelings to someone, extremely nervous and shy.",
     "emotion": "shy", "instruct_opts": ["medium pitch", "high pitch"]},
    {"scene": "Long-distance call with partner at night, missing them deeply.",
     "emotion": "tender", "instruct_opts": ["low pitch", "medium pitch"]},
    {"scene": "After a first date, excitedly telling friend how it went.",
     "emotion": "excited", "instruct_opts": ["high pitch"]},

    # Comfort / Encouragement
    {"scene": "Comforting a crying child who fell and scraped their knee.",
     "emotion": "gentle", "instruct_opts": ["medium pitch", "low pitch"]},
    {"scene": "Encouraging a friend who failed an exam to not give up.",
     "emotion": "encouraging", "instruct_opts": ["medium pitch"]},

    # Daily / Casual
    {"scene": "Calling to make a doctor or hair salon appointment.",
     "emotion": "polite", "instruct_opts": ["medium pitch"]},
    {"scene": "Asking a stranger for directions, being polite and grateful.",
     "emotion": "polite", "instruct_opts": ["medium pitch", "high pitch"]},
    {"scene": "Talking about the weather with a neighbor while walking the dog.",
     "emotion": "casual", "instruct_opts": ["medium pitch", "low pitch"]},
    {"scene": "Deciding what to cook for dinner, thinking out loud.",
     "emotion": "casual", "instruct_opts": ["medium pitch"]},

    # Tired / Exhausted
    {"scene": "After pulling an all-nighter for work, barely functional, calling in.",
     "emotion": "exhausted", "instruct_opts": ["low pitch", "very low pitch"]},
    {"scene": "New parent, sleep-deprived, mumbling about needing coffee.",
     "emotion": "exhausted", "instruct_opts": ["low pitch"]},

    # Surprise
    {"scene": "Running into an old friend unexpectedly after 10 years.",
     "emotion": "surprised", "instruct_opts": ["high pitch", "medium pitch"]},
    {"scene": "Opening a gift and finding something completely unexpected.",
     "emotion": "surprised", "instruct_opts": ["high pitch"]},
]

def make_instruct(scenario: dict, rng: random.Random) -> str:
    """Build a random voice instruction such as "female, young, high pitch"."""
    gender = rng.choice(GENDERS)
    age = rng.choice(AGES)
    pitch = rng.choice(scenario["instruct_opts"])
    parts = [gender, age, pitch]
    return ", ".join(parts)


NON_VERBAL_TAGS = {
    "scared": [],
    "panic": ["[surprise-ah]", "[surprise-oh]"],
    "sad": ["[sigh]"],
    "frustrated": ["[sigh]", "[dissatisfaction-hnn]"],
    "angry": ["[dissatisfaction-hnn]"],
    "happy": ["[laughter]"],
    "excited": ["[laughter]", "[surprise-wa]", "[surprise-ah]"],
    "laughing": ["[laughter]"],
    "whisper": [],
    "nervous": ["[question-ah]"],
    "casual": ["[confirmation-en]"],
    "tired": ["[sigh]"],
    "exhausted": ["[sigh]"],
    "nostalgic": ["[sigh]"],
    "worried": ["[sigh]", "[question-ah]"],
    "surprised": ["[surprise-ah]", "[surprise-oh]", "[surprise-wa]", "[surprise-yo]"],
    "shy": ["[question-ei]"],
    "tender": ["[sigh]"],
    "gentle": ["[confirmation-en]"],
    "encouraging": ["[confirmation-en]"],
    "polite": ["[confirmation-en]"],
    "persuasive": ["[question-en]"],
    "emotional": ["[sigh]", "[laughter]"],
}


def build_system_prompt(lang_code: str) -> str:
    """Return the system prompt template for a language (keeps a {count} slot)."""
    lang = LANGUAGES[lang_code]
    return f"""You are a conversational speech writer creating natural spoken monologues in {lang['name']} ({lang['native']}).
Generate realistic one-person speech — like someone talking on the phone, leaving a voice message, thinking out loud, or talking to a friend.

The speech must sound COMPLETELY HUMAN — not like text written by a machine. Real humans:
- Hesitate: "I was... well, I mean..." / pause mid-thought
- Correct themselves: "I went to the — no wait, the other place"
- Trail off: "I thought maybe we could..."
- Use filler words natural to {lang['name']}
- React with sounds: laugh mid-sentence, sigh before speaking, gasp in surprise
- Speak with rhythm — short bursts followed by longer thoughts
- Show real emotions: voice breaking when sad, speaking fast when excited, whispering when scared

You MUST naturally embed these non-verbal expression tags where appropriate:
- [laughter] — when amused, nervous laughing, laughing while talking
- [sigh] — exhaustion, disappointment, relief, nostalgia, resignation
- [confirmation-en] — "mm-hmm" agreement, nodding sound, "uh-huh"
- [question-en] — "hm?" questioning, thinking sound
- [question-ah] — "ah?" surprised question, seeking clarification
- [question-oh] — "oh?" mild surprise or realization
- [question-ei] — "ei?" disbelief, shy questioning
- [question-yi] — "yi?" startled question
- [surprise-ah] — "ah!" genuine shock, sudden realization
- [surprise-oh] — "oh!" amazement, wonder
- [surprise-wa] — "wa!" excitement, overwhelming emotion
- [surprise-yo] — "yo!" energetic surprise
- [dissatisfaction-hnn] — annoyed grunt, disapproval, frustration

Place these tags NATURALLY within the sentence — at the beginning, middle, or end — wherever a real person would make that sound. Not every sentence needs a tag, but many should have one. Multiple tags in one sentence is fine if natural.

Examples of good placement:
- "[sigh] I really thought things would be different this time..."
- "And then she just [laughter] she just walked right into the glass door!"
- "[surprise-ah] Wait, you're serious? That actually happened?"
- "[dissatisfaction-hnn] I've been waiting for twenty minutes already..."
- "Do you think maybe [question-en] we should just cancel?"

Critical rules:
- Write ONLY in {lang['name']}
- Each line is 30-150 characters, one complete spoken utterance
- Use natural SPOKEN {lang['name']} (casual, colloquial, NOT formal/written)
- Make it sound like a real human being, not a textbook
- No numbering, no labels, one utterance per line
- {{count}} utterances please, all different content"""


async def generate_batch(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    lang_code: str,
    scenario: dict,
    count: int,
    rng: random.Random,
) -> list[dict]:
    """Request `count` utterances for one scenario; return [] if all retries fail."""
    system = build_system_prompt(lang_code)
    # Suggest relevant non-verbal tags for this emotion
    suggested_tags = NON_VERBAL_TAGS.get(scenario["emotion"], [])
    tag_hint = f"\nSuggested non-verbal tags for this emotion: {', '.join(suggested_tags)}" if suggested_tags else ""
    user_msg = (
        f"Situation: {scenario['scene']}\n"
        f"Emotion: {scenario['emotion']}{tag_hint}\n"
        f"Write in {LANGUAGES[lang_code]['name']} only. "
        f"Make it sound like a REAL person — with natural hesitations, emotional reactions, "
        f"and non-verbal sounds embedded naturally in the speech."
    )

    for attempt in range(MAX_RETRIES):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system.format(count=count)},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=count * MAX_TOKENS_PER_TEXT,
                )
            content = resp.choices[0].message.content.strip()
            results = []
            for line in content.split("\n"):
                line = re.sub(r"^\d+[\.\)\:]\s*", "", line.strip())
                line = line.strip('"').strip("'")
                for q in STRIP_CHARS:
                    line = line.strip(q)
                line = line.strip()
                if line and MIN_CHARS <= len(line) <= MAX_CHARS:
                    results.append({
                        "text": line,
                        "instruct": make_instruct(scenario, rng),
                        "emotion": scenario["emotion"],
                    })
            return results
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep((2 ** attempt) + random.random())
            else:
                log(f"  Batch failed: {e}")
                return []
    return []


def load_texts(directory: Path) -> set[str]:
    """Collect the "text" field of every entry in the *.json files of a directory."""
    texts: set[str] = set()
    for path in directory.glob("*.json"):
        try:
            with open(path, encoding="utf-8") as fh:
                for entry in json.load(fh):
                    texts.add(entry.get("text", ""))
        except Exception:
            # Skip files that are unreadable or not a list of entries.
            pass
    return texts


def save(path: Path, entries: list[dict]) -> None:
    """Write entries to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)


async def generate_for_language(
    lang_code: str, suffix: str = "", exclude_dirs: list[Path] | None = None
) -> None:
    """Generate texts for one language and merge them into its output file."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print(
            "ERROR: DEEPSEEK_API_KEY is not set. "
            'Export it first, e.g. export DEEPSEEK_API_KEY="sk-..."',
            file=sys.stderr,
        )
        sys.exit(1)

    output_file = OUTPUT_DIR / f"{lang_code}{suffix}_texts.json"
    prefix = f"{lang_code}_speaker" if not suffix else f"{lang_code}_clone"

    # Load all existing texts across all files to avoid duplicates
    all_existing_texts = load_texts(OUTPUT_DIR)
    # Texts from other directories that must not overlap with the new ones
    for directory in exclude_dirs or []:
        all_existing_texts |= load_texts(directory)
    log(f"[{lang_code}] Loaded {len(all_existing_texts)} existing texts to avoid duplicates")

    client = AsyncOpenAI(api_key=api_key, base_url=BASE_URL)
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    existing = []
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            existing = json.load(f)
    existing_texts = {e["text"] for e in existing} | all_existing_texts
    remaining = TOTAL - len(existing)

    if remaining <= 0:
        log(f"[{lang_code}] Already have {len(existing)} entries. Done.")
        return

    log(f"[{lang_code}] Generating {remaining} texts ({len(existing)} existing)...")

    rng = random.Random(SEED + hash(lang_code + suffix) + len(existing))
    target_calls = int((remaining * OVERSAMPLE_FACTOR) / PER_CALL) + 1
    tasks = [generate_batch(client, sem, lang_code, rng.choice(SCENARIOS), PER_CALL, rng)
             for _ in range(target_calls)]

    log(f"[{lang_code}]   Dispatching {len(tasks)} API calls...")

    all_new = []
    completed = 0

    for coro in asyncio.as_completed(tasks):
        entries = await coro
        for entry in entries:
            if entry["text"] not in existing_texts and len(all_new) + len(existing) < TOTAL:
                entry["speaker"] = f"{prefix}_{len(existing) + len(all_new) + 1:05d}"
                all_new.append(entry)
                existing_texts.add(entry["text"])
        completed += 1

        if completed % SAVE_EVERY == 0 or completed == len(tasks):
            merged = existing + all_new
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            save(output_file, merged)
            log(f"[{lang_code}]   {completed}/{len(tasks)} calls — {len(merged)} total")

    merged = existing + all_new
    save(output_file, merged)

    log(f"[{lang_code}] Done — {len(merged)} entries")
    if len(merged) < TOTAL:
        log(f"[{lang_code}]   {TOTAL - len(merged)} short. Re-run to fill.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate conversational texts for OmniVoice.",
    )
    parser.add_argument(
        "--lang",
        help=f"language code ({', '.join(LANGUAGES)}) or 'all'",
    )
    parser.add_argument(
        "--clone",
        action="store_true",
        help="write <lang>_clone_texts.json instead of <lang>_texts.json",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        type=Path,
        default=None,
        metavar="PATH",
        help="directory of *.json files whose texts must not be repeated "
             "(may be given more than once)",
    )
    return parser.parse_args()


async def run(lang_arg: str, suffix: str, exclude_dirs: list[Path] | None) -> None:
    """Generate for the requested languages, re-running to fill any shortfall."""
    lang_codes = list(LANGUAGES) if lang_arg == "all" else [lang_arg]
    for lang_code in lang_codes:
        await generate_for_language(lang_code, suffix, exclude_dirs)
        for _ in range(MAX_FILL_PASSES):
            output_file = OUTPUT_DIR / f"{lang_code}{suffix}_texts.json"
            if output_file.exists():
                with open(output_file, encoding="utf-8") as f:
                    count = len(json.load(f))
                if count >= TOTAL:
                    break
            await generate_for_language(lang_code, suffix, exclude_dirs)


def main() -> None:
    args = parse_args()

    if args.lang is None:
        print("Usage: python generate_texts.py --lang <code|all> [--clone] [--exclude-dir PATH]")
        print(f"Languages: {', '.join(LANGUAGES.keys())}, all")
        sys.exit(1)

    if args.lang != "all" and args.lang not in LANGUAGES:
        print(f"Unknown language: {args.lang}")
        sys.exit(1)

    suffix = "_clone" if args.clone else ""
    asyncio.run(run(args.lang, suffix, args.exclude_dir))


if __name__ == "__main__":
    main()
