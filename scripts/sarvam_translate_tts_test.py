from __future__ import annotations

import argparse
from pathlib import Path

from sarvam import generate_telugu_audio, translate_to_telugu

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "output" / "sarvam_translation_test.wav"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate English text to Telugu and synthesize it with Sarvam."
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="English text to translate. If omitted, the script prompts for text.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output WAV path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    english_text = (args.text or input("Enter English text: ")).strip()
    if not english_text:
        parser.error("English text cannot be empty.")

    telugu_text = translate_to_telugu(english_text)
    generate_telugu_audio(
        text=telugu_text,
        emotion="normal",
        output_path=args.output,
    )

    print(f"Telugu translation: {telugu_text}")
    print(f"Audio saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
