"""Create the RetailIQ folder structure. Safe to run repeatedly."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = ["config", "data/raw", "data/interim", "data/processed", "data/external",
           "notebooks", "src", "database", "models", "reports", "tests", "utils", "docs"]
PACKAGES = ["config", "src", "utils"]
GITIGNORE = """.venv/
__pycache__/
*.pyc
.pytest_cache/
.ipynb_checkpoints/
.env
.streamlit/secrets.toml
data/raw/*
data/interim/*
data/processed/*
!data/**/.gitkeep
"""


def main() -> None:
    for folder in FOLDERS:
        path = ROOT / folder
        path.mkdir(parents=True, exist_ok=True)
        if folder.startswith("data/"):
            (path / ".gitkeep").touch()
    for package in PACKAGES:
        (ROOT / package / "__init__.py").touch()
    gitignore = ROOT / ".gitignore"
    if not gitignore.exists():          # never overwrite your own edits
        gitignore.write_text(GITIGNORE, encoding="utf-8")
    print(f"Project structure ready at {ROOT}")


if __name__ == "__main__":
    main()
