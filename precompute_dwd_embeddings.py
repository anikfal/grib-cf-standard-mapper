#!/usr/bin/env python3
import json
import re
import os
import pickle
import time
from openai import OpenAI

# -------------------------
# CONFIG
# -------------------------
DWD_FILE = "grib_merged_final.def"
OUT_CACHE = "dwd_embeddings.pkl"

EMBED_MODEL = "text-embedding-3-large"   # OpenAI high-quality embeddings
RETRY_LIMIT = 8
RETRY_WAIT = 10

client = OpenAI()   # must have OPENAI_API_KEY set


# -------------------------
# Parse DWD .def file
# -------------------------
def parse_dwd_def(path):
    dwd_vars = []
    with open(path, "r") as f:
        lines = f.readlines()

    current_long = None

    for line in lines:
        line = line.strip()

        # Long name (comment line)
        if line.startswith("#") and "paramId" not in line:
            current_long = line[1:].strip()
            continue

        # Short name line:  'FI' = {
        m = re.match(r"'([^']+)' *= *\{", line)
        if m:
            short = m.group(1)
            if current_long:
                dwd_vars.append({
                    "shortName": short,
                    "longName": current_long
                })
            current_long = None

    return dwd_vars


# -------------------------
# Safe embedding wrapper with retry
# -------------------------
def embed_with_retry(text):
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            r = client.embeddings.create(
                model=EMBED_MODEL,
                input=text
            )
            return r.data[0].embedding

        except Exception as e:
            wait = RETRY_WAIT * attempt
            print(f"[Embedding ERROR attempt {attempt}/{RETRY_LIMIT}] {e}", flush=True)
            print(f"Retrying in {wait} seconds...", flush=True)
            time.sleep(wait)

    print("FAILED permanently after retries.", flush=True)
    return None


# -------------------------
# Load existing cache (if any)
# -------------------------
def load_existing_cache():
    if os.path.exists(OUT_CACHE):
        print("Loading existing DWD embeddings cache...", flush=True)
        with open(OUT_CACHE, "rb") as f:
            return pickle.load(f)
    return {}


# -------------------------
# MAIN
# -------------------------
def main():
    print("Parsing DWD variable definitions...")
    dwd_vars = parse_dwd_def(DWD_FILE)
    print(f"Total DWD variables: {len(dwd_vars)}")

    dwd_embeddings = load_existing_cache()
    completed = len(dwd_embeddings)
    print(f"Resuming from {completed}/{len(dwd_vars)}", flush=True)

    # Start processing
    for i in range(completed, len(dwd_vars)):
        var = dwd_vars[i]
        short = var["shortName"]
        text = var["shortName"] + " " + var["longName"]

        print(f"\n=== Embedding {i+1}/{len(dwd_vars)}: {short} ===", flush=True)
        emb = embed_with_retry(text)

        if emb is None:
            print(f"Skipping {short} due to errors.", flush=True)
            continue

        dwd_embeddings[short] = emb

        # Save checkpoint every 20 variables
        if (i + 1) % 20 == 0:
            with open(OUT_CACHE, "wb") as f:
                pickle.dump(dwd_embeddings, f)
            print("Checkpoint saved.", flush=True)

    # Final save
    with open(OUT_CACHE, "wb") as f:
        pickle.dump(dwd_embeddings, f)

    print("\nAll DWD embeddings completed!")
    print(f"Saved to: {OUT_CACHE}")


if __name__ == "__main__":
    main()

