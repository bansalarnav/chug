"""Fetch just the pinned WikiText-2 raw test split for local benchmark use.

Run with uv run --no-project --with pyarrow==19.0.1 corpus.py > test.txt
Do not check the text or the token-level transient audit data into the repo.
"""
import hashlib
import sys
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
URL = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/test-00000-of-00001.parquet"


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91":
        raise ValueError(f"unexpected WikiText-2 test parquet SHA-256 {digest}")
    print("WikiText-2 test parquet SHA-256", digest, file=sys.stderr)
    table = pq.read_table(pa.BufferReader(data), columns=["text"])
    for paragraph in table["text"].to_pylist():
        text = paragraph.strip()
        if text and not text.startswith("="):
            print(text)


if __name__ == "__main__":
    main()
