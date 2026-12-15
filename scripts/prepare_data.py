"""Step 1: download (if needed), de-duplicate and split the SMS Spam Collection.

    python scripts/prepare_data.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import prepare_splits  # noqa: E402
from src.utils import load_yaml, resolve, save_json  # noqa: E402

# Mirror of the UCI file (https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
MIRROR = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

if __name__ == "__main__":
    cfg = load_yaml(resolve("config/config.yaml"))
    raw = resolve(cfg["data"]["raw_path"])
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", MIRROR)
        urllib.request.urlretrieve(MIRROR, raw)
    stats = prepare_splits(cfg["data"]["raw_path"], cfg["data"]["processed_dir"],
                           cfg["data"]["val_size"], cfg["data"]["test_size"], seed=cfg["seed"])
    save_json(stats, resolve("outputs/results/split_stats.json"))
    print(stats)
