"""Download GloVe 100-d (Wikipedia+Gigaword, 6B tokens) for experiment E6 (~128 MB)."""
import urllib.request
from pathlib import Path

URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
       "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")
OUT = Path(__file__).resolve().parents[1] / "data/external/glove-wiki-gigaword-100.gz"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print("Already present:", OUT)
    else:
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, OUT)
        print("Saved to", OUT)
