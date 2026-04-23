import argparse
import json
import random
import subprocess
from pathlib import Path

REPO_ID = "rshaojimmy/DGM4"
BASE_URL = "https://hf-mirror.com/datasets/rshaojimmy/DGM4/resolve/main"


def is_valid_jpeg(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 1024:
            return False
        with open(path, 'rb') as f:
            head = f.read(2)
        return head == b'\xff\xd8'
    except Exception:
        return False

def download_file_curl(rel_path: str, output_path: Path):
    """Use curl.exe to download file for better proxy/SSL handling."""
    url = f"{BASE_URL}/{rel_path}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        "curl.exe", "-L", url,
        "-o", str(output_path),
        "--ssl-no-revoke",
        "--retry", "3",
        "--silent"
    ]
    
    print(f"Downloading {rel_path}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise Exception(f"Curl failed with code {result.returncode}: {result.stderr}")

def sample_and_download(anns, target_count, output_root: Path, rng: random.Random):
    pool = anns[:]
    rng.shuffle(pool)
    selected = []
    downloaded = set()

    for ann in pool:
        if len(selected) >= target_count:
            break
        img_rel = ann["image"]
        if img_rel not in downloaded:
            target_path = output_root / img_rel
            try:
                if not is_valid_jpeg(target_path):
                    if target_path.exists():
                        try:
                            target_path.unlink()
                        except Exception:
                            pass
                    download_file_curl(img_rel, target_path)
                    if not is_valid_jpeg(target_path):
                        try:
                            target_path.unlink()
                        except Exception:
                            pass
                        raise Exception('downloaded file is not a valid JPEG')
                downloaded.add(img_rel)
            except Exception as e:
                print(f"Failed to download {img_rel}: {e}")
                continue
        selected.append(ann)
    return selected, len(downloaded)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-root", type=str, default="datasets")
    args = parser.parse_args()

    # Use path relative to script or CWD
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    metadata_root = output_root / "metadata"
    train_meta = metadata_root / "train.json"
    val_meta = metadata_root / "val.json"

    if not train_meta.exists() or not val_meta.exists():
        print(f"Error: Metadata not found in {metadata_root}")
        print("Please ensure train.json and val.json are in the datasets/metadata directory.")
        return

    with open(train_meta, "r", encoding="utf-8") as f:
        train_anns = json.load(f)
    with open(val_meta, "r", encoding="utf-8") as f:
        val_anns = json.load(f)

    rng = random.Random(args.seed)

    print(f"Sampling and downloading {args.train_count} train images...")
    train_sel, train_img_n = sample_and_download(train_anns, args.train_count, output_root, rng)
    
    print(f"Sampling and downloading {args.val_count} val images...")
    val_sel, val_img_n = sample_and_download(val_anns, args.val_count, output_root, rng)

    lite_meta_dir = metadata_root / "metadata_lite"
    lite_meta_dir.mkdir(parents=True, exist_ok=True)

    train_json = lite_meta_dir / f"train_{len(train_sel)}.json"
    val_json = lite_meta_dir / f"val_{len(val_sel)}.json"

    with open(train_json, "w", encoding="utf-8") as f:
        json.dump(train_sel, f, ensure_ascii=False)
    with open(val_json, "w", encoding="utf-8") as f:
        json.dump(val_sel, f, ensure_ascii=False)

    print(f"\nSuccess!")
    print(f"train samples: {len(train_sel)}, unique images: {train_img_n}")
    print(f"val samples: {len(val_sel)}, unique images: {val_img_n}")
    print(f"train lite json: {train_json}")
    print(f"val lite json: {val_json}")

if __name__ == "__main__":
    main()
