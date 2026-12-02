"""
Script per scaricare in locale il dataset Kaggle
`eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering`
e copiarne i file nella cartella `./data/` del progetto.
"""

from pathlib import Path
import shutil
import kagglehub


DATASET_ID = "eihabsaatialsoruji/bigdata-with-ground-truth-4-k-means-clustering"
LOCAL_DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    """Scarica il dataset tramite kagglehub e copia i file in `./data/`."""
    print(f"Download del dataset '{DATASET_ID}' in corso...")
    cache_path = Path(kagglehub.dataset_download(DATASET_ID))
    print(f"Cache kagglehub: {cache_path}")

    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    copied_files = []
    for src in sorted(cache_path.rglob("*")):
        if src.is_file():
            rel = src.relative_to(cache_path)
            dst = LOCAL_DATA_DIR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            size_mb = dst.stat().st_size / (1024 * 1024)
            copied_files.append((dst, size_mb))

    print(f"\nFile copiati in '{LOCAL_DATA_DIR}':")
    for dst, size_mb in copied_files:
        print(f"  - {dst.name} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
