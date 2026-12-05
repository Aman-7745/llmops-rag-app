from pathlib import Path
import re

TIMESTAMP_PATTERN = re.compile(
    r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s+-->\s+"
    r"\d{2}:\d{2}:\d{2}[.,]\d{3}(?:\s+.*)?$"
)


def clean_transcript_text(transcript: str) -> str:
    """Remove timestamp lines from a transcript and return only the spoken text."""
    lines = transcript.splitlines()
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if TIMESTAMP_PATTERN.match(stripped):
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)


def load_and_clean_transcripts(original_dir: Path | str,
                               new_dir: Path | str):
    ORIGINAL_PATH = Path(original_dir)
    NEW_PATH = Path(new_dir)
    
    # create the new directory
    NEW_PATH.mkdir(parents=True, exist_ok=True)
    
    if not ORIGINAL_PATH.is_dir():
        raise FileNotFoundError(f"Transcript input folder not found: {ORIGINAL_PATH}")

    transcripts = sorted(
        path for path in ORIGINAL_PATH.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".vtt", ".srt"}
    )
    for transcript_path in transcripts:
        # read the text file
        file_content = transcript_path.read_text(encoding="utf-8")
        # clean the text
        cleaned_content = clean_transcript_text(file_content)
        # filename
        filename = transcript_path.name
        # create the output path
        output_path = NEW_PATH / filename
        # write the file content
        output_path.write_text(data=cleaned_content,
                               encoding="utf-8")

    print(f"Processed {len(transcripts)} transcript(s) from {ORIGINAL_PATH} into {NEW_PATH}")


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent

    load_and_clean_transcripts(REPO_ROOT / "data" / "raw",
                               REPO_ROOT / "data" / "processed")
