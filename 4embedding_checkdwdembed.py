import json
import re
import time
import os
import numpy as np
import pickle
from openai import OpenAI

# -------------------------
# CONFIGURATION
# -------------------------
CF_FILE = "cf_names.json"
DWD_FILE = "grib_merged_final.def"
DWD_EMB_CACHE = "dwd_embeddings.pkl"

EMBED_MODEL = "text-embedding-3-large" #"alias-embeddings"  # your custom embedding model
LLM_MODEL = "alias-large"         # your custom reasoning model

CF_EMB_CACHE = "cf_embeddings.pkl"
PROGRESS_FILE = "progress.json"

OUT_SIMPLE = "dwd_cf_mapping.json"
OUT_DETAILED = "dwd_cf_mapping_detailed.json"

RETRY_LIMIT = 8      # number of LLM retry attempts
RETRY_WAIT = 10      # seconds between retries
TOP_K = 10           # top candidates to send to the LLM

clientbla = OpenAI(
    base_url="https://api.helmholtz-blablador.fz-juelich.de/v1",
    api_key="glpat-PztUgKwAOHPmzwR_8MwRYm86MQp1Omc4OAk.01.0z11r4h0k"
)

clientopenai = OpenAI()

# -------------------------
# DWD PARSER
# -------------------------
def parse_dwd_def(path):
    dwd_vars = []
    with open(path, "r") as f:
        lines = f.readlines()

    current_long = None

    for line in lines:
        line = line.strip()
        if line.startswith("#") and "paramId" not in line:
            current_long = line[1:].strip()
            continue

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
# CF PARSER
# -------------------------
def parse_cf(path):
    with open(path, "r") as f:
        data = json.load(f)

    cf_list = []
    for entry in data["results"]["bindings"]:
        name = entry["prefLabel"]["value"]
        definition = entry["definition"]["value"]
        cf_list.append({
            "name": name,
            "definition": definition
        })

    return cf_list


# -------------------------
# EMBEDDING UTILITIES
# -------------------------
def embed(text):
    """Embed a single string using your custom embedding model."""
    r = clientopenai.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return r.data[0].embedding


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# -------------------------
# LLM REASONING (with retries)
# -------------------------
def safe_llm_call(prompt):
    """Retry-safe LLM call for unstable servers (localhost:8200 crash, etc.)."""
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            r = clientbla.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
            return r.choices[0].message.content

        except Exception as e:
            wait = RETRY_WAIT * attempt
            print(f"[LLM ERROR attempt {attempt}/{RETRY_LIMIT}] {e}", flush=True)
            print(f"Retrying in {wait} seconds...", flush=True)
            time.sleep(wait)

    print("LLM permanently failed after retries.", flush=True)
    return None


def pick_best_cf(dwd_var, candidates):
    prompt = f"""
You are matching meteorological variables to CF standard names.

DWD variable:
shortName: {dwd_var["shortName"]}
description: "{dwd_var["longName"]}"

Candidate CF variables (name + definition):
{json.dumps(candidates, indent=2)}

TASK:
Pick the single best CF standard name out of these candidates.
Output JSON only:
{{
  "cf_name": "...",
  "confidence": ...,
  "reason": "..."
}}
"""

    text = safe_llm_call(prompt)
    if text is None:
        return {"cf_name": None, "confidence": 0, "reason": "LLM failed permanently"}

    try:
        return json.loads(text)
    except:
        return {"cf_name": None, "confidence": 0, "reason": "JSON parse error"}


# ---------------------------
# LOAD OR BUILD CF EMBEDDINGS
# ---------------------------
def load_or_build_cf_embeddings(cf_list):
    if os.path.exists(CF_EMB_CACHE):
        print("Loading CF embeddings from cache...", flush=True)
        with open(CF_EMB_CACHE, "rb") as f:
            data = pickle.load(f)
        return data["cf_list"], data["embeddings"]

    print("Embedding CF vocabulary...", flush=True)
    cf_texts = [entry["name"] + " " + entry["definition"] for entry in cf_list]
    cf_embeddings = []

    for i, text in enumerate(cf_texts, start=1):
        if i % 50 == 0 or i == 1:
            print(f"Embedding {i}/{len(cf_texts)}", flush=True)
        emb = embed(text)
        cf_embeddings.append(emb)

    print("Saving CF embeddings to cache...", flush=True)
    with open(CF_EMB_CACHE, "wb") as f:
        pickle.dump({
            "cf_list": cf_list,
            "embeddings": cf_embeddings
        }, f)

    return cf_list, cf_embeddings

# ----------------------------
# LOAD OR BUILD DWD EMBEDDINGS
# ----------------------------
def load_or_build_dwd_embeddings(dwd_vars):
    if os.path.exists(DWD_EMB_CACHE):
        print("Loading DWD embeddings from cache...", flush=True)
        with open(DWD_EMB_CACHE, "rb") as f:
            return pickle.load(f)

    print("No DWD embedding cache found — computing embeddings...", flush=True)
    dwd_embeddings = {}

    for i, dwd in enumerate(dwd_vars, start=1):
        text = dwd["shortName"] + " " + dwd["longName"]

        if i % 50 == 0 or i == 1:
            print(f"Embedding DWD {i}/{len(dwd_vars)}: {dwd['shortName']}", flush=True)

        emb = embed(text)   # <-- OpenAI embedding model
        dwd_embeddings[dwd["shortName"]] = emb

    print("Saving DWD embeddings to cache...", flush=True)
    with open(DWD_EMB_CACHE, "wb") as f:
        pickle.dump(dwd_embeddings, f)

    return dwd_embeddings


# -------------------------
# CHECKPOINT MANAGEMENT
# -------------------------
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {}


def save_progress(prog):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(prog, f, indent=2)


# -------------------------
# MAIN PIPELINE
# -------------------------
def main():
    print("Loading CF vocabulary...")
    cf_list_raw = parse_cf(CF_FILE)

    print("Loading or creating CF embeddings...")
    cf_list, cf_embeddings = load_or_build_cf_embeddings(cf_list_raw)

    print("Loading DWD variables...")
    dwd_vars = parse_dwd_def(DWD_FILE)

    print("Loading or creating DWD embeddings...")
    dwd_embeddings = load_or_build_dwd_embeddings(dwd_vars)

    progress = load_progress()
    simple_map = progress.get("simple", {})
    detailed_map = progress.get("detailed", {})

    start_index = len(simple_map)
    print(f"Resuming from variable {start_index}/{len(dwd_vars)}", flush=True)

    for i in range(start_index, len(dwd_vars)):
        dwd = dwd_vars[i]
        short = dwd["shortName"]

        print(f"\n=== Matching {i+1}/{len(dwd_vars)}: {short} ===", flush=True)

        # Load precomputed embedding
        dwd_emb = dwd_embeddings[short]

        # Compute cosine similarity against *CF* embeddings
        sims = [cosine_similarity(dwd_emb, ce) for ce in cf_embeddings]
        top_idx = np.argsort(sims)[-TOP_K:][::-1]

        candidates = [
            {
                "name": cf_list[j]["name"],
                "definition": cf_list[j]["definition"],
                "similarity": float(sims[j])
            }
            for j in top_idx
        ]

        result = pick_best_cf(dwd, candidates)

        # Save results
        simple_map[short] = result["cf_name"]
        detailed_map[short] = {
            **result,
            "dwd_long_name": dwd["longName"],
            "candidates": candidates
        }

        if i % 20 == 0:
            save_progress({"simple": simple_map, "detailed": detailed_map})
            print("Checkpoint saved.", flush=True)


# RUN
if __name__ == "__main__":
    main()

