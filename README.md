# GRIB to CF Standard Name Mapper (LLM-Assisted)

## Overview

This project provides an **AI-assisted pipeline** to automatically map meteorological GRIB variable names to **CF (Climate and Forecast) standard names**.

The system combines:
- **Embedding-based candidate retrieval** — semantic similarity search over the CF vocabulary
- **Large Language Model (LLM) ranking** — selects the best CF match from top candidates

---

## Architecture

### Step 1 — Precompute Embeddings
Embed all DWD GRIB variable names using OpenAI's `text-embedding-3-large` model and cache them locally.

### Step 2 — Semantic Matching + LLM Ranking
For each DWD variable:
1. Compute cosine similarity against all CF standard name embeddings
2. Retrieve the top-K most similar CF candidates
3. Pass candidates to an LLM (Helmholtz Blablador) to select the best match
4. Save results with confidence scores and reasoning

---

## Project Structure

```
.
├── precompute_dwd_embeddings.py     # Step 1: precompute and cache DWD variable embeddings
├── 3embedding.py                    # Step 2: main mapping pipeline (on-the-fly DWD embedding)
├── 4embedding_checkdwdembed.py      # Step 2 (faster): uses precomputed DWD embeddings
├── find_duplicate_dwd_variables.py  # Utility: detect duplicate shortNames in the DWD .def file
├── grib_merged_final.def            # DWD GRIB variable definitions
├── cf_names.json                    # CF standard names vocabulary (labels + definitions)
├── cf_labels_only.txt               # CF standard name labels only
└── duplicates.json                  # Identified duplicate DWD variable entries
```

---

## Requirements

- Python 3.x
- `openai`
- `numpy`

```bash
pip install openai numpy
```

API access required:
- **OpenAI API** — for embeddings (`text-embedding-3-large`)
- **Helmholtz Blablador API** — for LLM ranking (`alias-large`)

---

## Setup

Set your API keys as environment variables:

```bash
export OPENAI_API_KEY="your_openai_key"
export BLABLADOR_API_KEY="your_blablador_key"
```

---

## Usage

### 1. Precompute DWD Embeddings

```bash
python precompute_dwd_embeddings.py
```

Outputs `dwd_embeddings.pkl` (cached embeddings for all DWD variables).

### 2. Run the Mapping Pipeline

Using precomputed embeddings (recommended — faster):

```bash
python 4embedding_checkdwdembed.py
```

Or with on-the-fly DWD embedding:

```bash
python 3embedding.py
```

Both scripts support **resumable execution** — progress is checkpointed every 20 variables to `progress.json`.

### 3. (Optional) Find Duplicate DWD Variables

```bash
python find_duplicate_dwd_variables.py
```

Outputs `duplicates.json` listing all shortNames that appear more than once in the DWD definitions file.

---

## Output

| File | Description |
|---|---|
| `dwd_cf_mapping.json` | Simple `shortName → CF standard name` dictionary |
| `dwd_cf_mapping_detailed.json` | Full results including confidence scores, LLM reasoning, and top-K candidates |
| `duplicates.json` | Duplicate shortName entries found in the DWD definitions |

### Example mapping entry (`dwd_cf_mapping_detailed.json`)

```json
"2t": {
  "cf_name": "air_temperature",
  "confidence": 0.97,
  "reason": "2t is the standard ECMWF short name for 2-metre air temperature, directly matching the CF standard name.",
  "dwd_long_name": "2 metre temperature",
  "candidates": [...]
}
```

---

## Limitations

- AI-based mapping may introduce occasional misclassification; validation is recommended for critical datasets
- Requires valid API credentials for both OpenAI and Blablador services

---

## License

This project is licensed under the MIT License.

---

## Author

Amirhossein Nikfal
Research Scientist in Atmospheric and Earth System Science  
Jülich Supercomputing Centre (JSC)
