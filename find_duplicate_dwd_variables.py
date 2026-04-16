#!/usr/bin/env python3
import re
import json

DWD_FILE = "grib_merged_final.def"
OUT_FILE = "duplicates.json"


def parse_dwd_def(path):
    dwd_vars = []
    current_long = None

    with open(path, "r") as f:
        lines = f.readlines()

    param_id = None
    indicator_type = None

    for line in lines:
        line = line.strip()

        # paramId line: #paramId: 500006
        m_param = re.match(r"#paramId:\s*(\d+)", line)
        if m_param:
            param_id = int(m_param.group(1))

        # longName comment
        if line.startswith("#") and "paramId" not in line:
            current_long = line[1:].strip()
            continue

        # shortName line: 'FI' = {
        m = re.match(r"'([^']+)' *= *\{", line)
        if m:
            short = m.group(1)

            # Save entry
            dwd_vars.append({
                "shortName": short,
                "longName": current_long,
                "paramId": param_id
            })

            # Reset only the longName, NOT paramId
            current_long = None

    return dwd_vars


def find_duplicates(dwd_vars):
    seen = {}
    duplicates = {}

    for item in dwd_vars:
        sn = item["shortName"]

        if sn not in seen:
            seen[sn] = [item]  # store list of occurrences
        else:
            seen[sn].append(item)

    # Only keep names with > 1 occurrence
    for sn, items in seen.items():
        if len(items) > 1:
            duplicates[sn] = items

    return duplicates


def main():
    print("Parsing DWD definitions...")
    dwd_vars = parse_dwd_def(DWD_FILE)
    print(f"Total entries parsed: {len(dwd_vars)}")

    print("Finding duplicates...")
    duplicates = find_duplicates(dwd_vars)
    print(f"Found {len(duplicates)} duplicated shortNames.")

    # Save to JSON
    with open(OUT_FILE, "w") as f:
        json.dump(duplicates, f, indent=2)

    print(f"Duplicate details saved to {OUT_FILE}")

    # Print top offenders
    print("\nTop duplicated names:")
    sorted_dups = sorted(duplicates.items(), key=lambda kv: len(kv[1]), reverse=True)

    for sn, items in sorted_dups[:20]:
        print(f"  {sn}: {len(items)} occurrences")


if __name__ == "__main__":
    main()

