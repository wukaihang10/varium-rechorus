"""Prepare Grocery and MovieLens 1M for the leave-one-out Top-K experiments."""

import argparse
import hashlib
import io
from pathlib import Path
import ssl
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np
import pandas as pd


URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ARCHIVE_MD5 = "c4d9eecfca2ab87c1945afe126590906"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MOVIELENS_CACHE = DATA_DIR / "MovieLens_1M_LOO" / "ml-1m.zip"
GROCERY_ROOT = (
    "https://raw.githubusercontent.com/THUwangcy/ReChorus/"
    "c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food"
)
GROCERY_SHA256 = {
    "train": "75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4",
    "dev": "39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80",
    "test": "3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4",
}


def download_bytes(url):
    tls = ssl.create_default_context(cafile=certifi.where())
    with urlopen(url, timeout=60, context=tls) as response:
        return response.read()


def read_grocery(split):
    path = DATA_DIR / "Grocery_and_Gourmet_Food" / f"{split}.csv"
    if not path.exists():
        raw = download_bytes(f"{GROCERY_ROOT}/{path.name}")
        if hashlib.sha256(raw).hexdigest() != GROCERY_SHA256[split]:
            raise ValueError(f"Grocery file does not match the pinned ReChorus revision: {split}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".csv.tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    return pd.read_csv(path, sep="\t", usecols=["user_id", "item_id", "time"])


def read_ratings(archive):
    path = archive or MOVIELENS_CACHE
    download = archive is None and not path.exists()
    if download:
        raw = download_bytes(URL)
    else:
        raw = path.read_bytes()
    if hashlib.md5(raw, usedforsecurity=False).hexdigest() != ARCHIVE_MD5:
        raise ValueError("MovieLens archive does not match the GroupLens checksum")
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".zip.tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    with ZipFile(io.BytesIO(raw)) as dataset, dataset.open("ml-1m/ratings.dat") as ratings:
        rows = ([int(value) for value in row.split(b"::")] for row in ratings)
        data = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "time"])
    for column in ("user_id", "item_id"):
        data[column] = np.searchsorted(np.sort(data[column].unique()), data[column]) + 1
    # Keep each recorded rating as an implicit interaction. Break timestamp ties by item ID.
    return data[["user_id", "item_id", "time"]].sort_values(["user_id", "time", "item_id"])


def split_movielens(data):
    distance_from_last = data.groupby("user_id").cumcount(ascending=False)
    return {
        "train": data.loc[distance_from_last > 1],
        "dev": data.loc[distance_from_last == 1].copy(),
        "test": data.loc[distance_from_last == 0].copy(),
    }


def prepare(splits, output_dir):
    data = pd.concat(splits.values(), ignore_index=True)
    catalog = np.sort(data["item_id"].unique())
    observed = {
        uid: rows["item_id"].to_numpy()
        for uid, rows in data.groupby("user_id")
    }
    for split, seed in (("dev", 1), ("test", 2)):
        rng = np.random.default_rng(seed)
        splits[split]["neg_items"] = [
            rng.choice(np.setdiff1d(catalog, observed[uid]), size=99, replace=False).tolist()
            for uid in splits[split]["user_id"]
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, table in splits.items():
        path = output_dir / f"{split}.csv"
        temporary = path.with_suffix(".csv.tmp")
        table.to_csv(temporary, sep="\t", index=False)
        temporary.replace(path)
        print(f"{split}: {len(table):,} interactions -> {path}")
    print(f"{data['user_id'].nunique():,} users, {data['item_id'].nunique():,} items")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local GroupLens ml-1m.zip. Downloaded if omitted.")
    parser.add_argument("--dataset", choices=("both", "grocery", "movielens"), default="both")
    args = parser.parse_args()
    if args.dataset in ("both", "grocery"):
        grocery = {split: read_grocery(split) for split in ("train", "dev", "test")}
        prepare(grocery, DATA_DIR / "Grocery_LOO")
    if args.dataset in ("both", "movielens"):
        prepare(split_movielens(read_ratings(args.archive)), DATA_DIR / "MovieLens_1M_LOO")
