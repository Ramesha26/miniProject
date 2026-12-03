"""Download the public UCI Cleveland processed heart-disease dataset."""

from pathlib import Path
from urllib.request import Request, urlopen

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
DESTINATION = Path(__file__).resolve().parent / "dataset" / "processed.cleveland.data"


def main() -> None:
    request = Request(DATASET_URL, headers={"User-Agent": "HeartwiseEducationalProject/1.0"})
    with urlopen(request, timeout=30) as response:
        content = response.read()
    if len(content) < 1000 or b"html" in content[:200].lower():
        raise ValueError("The UCI download did not return the expected dataset file.")
    rows = [line for line in content.splitlines() if line.strip()]
    if len(rows) < 250:
        raise ValueError(f"Unexpected UCI dataset size: {len(rows)} rows.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(content)
    print(f"Downloaded {len(rows)} rows from {DATASET_URL}")
    print(f"Saved dataset to {DESTINATION}")


if __name__ == "__main__":
    main()
