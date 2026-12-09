from pathlib import Path
import os
import sys
os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path.cwd()))
import matplotlib
matplotlib.use("Agg")

import json
import numpy as np
index_path=next(Path("data/provenance").glob("*file_index.json"))
cert_path=next(Path("data/provenance").glob("*Cert*.txt"))
from pathlib import Path
import json

index_path = next(Path("data/provenance").glob("*file_index.json"))

cert_path = Path(
    "data/provenance/opendata-cern-ch-record-14221-files-Cert-271036-284044-13TeV.txt"
)

with open(index_path) as f:
    index = json.load(f)

with open(cert_path) as f:
    certification = json.load(f)


def extract_root_urls(obj):
    urls = []

    if isinstance(obj, dict):
        for value in obj.values():
            urls.extend(extract_root_urls(value))

    elif isinstance(obj, list):
        for value in obj:
            urls.extend(extract_root_urls(value))

    elif isinstance(obj, str):
        if obj.startswith("root://") and obj.endswith(".root"):
            urls.append(obj)

    return urls


urls = sorted(set(extract_root_urls(index)))

print("ROOT files available:", len(urls))
print("Certified runs:", len(certification))
print("First ROOT file:", urls[0])
print("Certification file loaded successfully!")
print("Run 280385:", certification.get("280385"))
import awkward as ak
import numpy as np
import pandas as pd
import uproot
import hashlib
import time

OUTPUT = Path("data/raw")
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET_EVENTS = 1_000_000

TRIGGERS = [
    "HLT_DoubleMu4_3_Bs",
    "HLT_DoubleMu4_3_Jpsi_Displaced",
    "HLT_DoubleMu4_JpsiTrk_Displaced",
    "HLT_DoubleMu4_PsiPrimeTrk_Displaced",
    "HLT_DoubleMu4_LowMassNonResonantTrk_Displaced",
    "HLT_Mu7p5_L2Mu2_Jpsi",
    "HLT_Mu7p5_L2Mu2_Upsilon",
    "HLT_Mu16_TkMu0_dEta18_Onia",
    "HLT_Mu16_TkMu0_dEta18_Phi",
    "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL",
    "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ",
    "HLT_IsoMu24",
]

ALL_BRANCHES = list(dict.fromkeys(BRANCHES + TRIGGERS))

print("Target certified events:", TARGET_EVENTS)
print("Requested branches:", len(ALL_BRANCHES))
print("Output directory:", OUTPUT)
def certified_mask(events):

    runs = ak.to_numpy(events["run"])
    lumis = ak.to_numpy(events["luminosityBlock"])

    mask = np.zeros(len(events), dtype=bool)

    for run in np.unique(runs):

        intervals = certification.get(str(int(run)), [])

        run_mask = runs == run

        for low, high in intervals:

            mask |= (
                run_mask
                & (lumis >= low)
                & (lumis <= high)
            )

    return mask


print("Certification function ready.")

MANIFEST = OUTPUT / "acquisition_manifest.json"

if MANIFEST.exists():
    records = json.loads(MANIFEST.read_text())
else:
    records = []

completed = {
    record["url"]
    for record in records
}

total_certified = sum(
    record["certified_events"]
    for record in records
)

# Reproducible file ordering, independent of resonance results.
rng = np.random.default_rng(2026)
ordered_urls = rng.permutation(urls).tolist()

start_time = time.time()

for i, url in enumerate(ordered_urls, start=1):

    if total_certified >= TARGET_EVENTS:
        break

    if url in completed:
        continue

    file_id = hashlib.sha256(
        url.encode()
    ).hexdigest()[:12]

    print("\n" + "=" * 65)
    print(f"Processing source {i}/{len(urls)}")
    print(url.split("/")[-1])

    raw_count = 0
    certified_count = 0
    saved_files = []
    source_runs = set()

    try:

        with uproot.open(url, timeout=120) as root_file:

            tree = root_file["Events"]

            available = set(tree.keys())

            missing = [
                b for b in BRANCHES
                if b not in available
            ]

            if missing:
                raise KeyError(
                    f"Missing core branches: {missing}"
                )

            selected = [
                b for b in ALL_BRANCHES
                if b in available
            ]

            for batch_id, events in enumerate(
                tree.iterate(
                    expressions=selected,
                    step_size="25 MB",
                    library="ak"
                )
            ):

                raw_count += len(events)

                mask = certified_mask(events)

                filtered = events[mask]

                if len(filtered) == 0:
                    continue

                source_runs.update(
                    ak.to_list(
                        np.unique(
                            ak.to_numpy(filtered["run"])
                        )
                    )
                )

                filename = (
                    f"cms_{file_id}_{batch_id:04d}.parquet"
                )

                destination = OUTPUT / filename

                ak.to_parquet(
                    filtered,
                    str(destination),
                    compression="zstd"
                )

                saved_files.append(filename)

                certified_count += len(filtered)

        record = {
            "url": url,
            "raw_events": raw_count,
            "certified_events": certified_count,
            "runs": sorted(source_runs),
            "branches": selected,
            "output_files": saved_files,
        }

        records.append(record)

        MANIFEST.write_text(
            json.dumps(records, indent=2)
        )

        completed.add(url)

        total_certified += certified_count

        print(f"Raw events: {raw_count:,}")
        print(f"Certified events: {certified_count:,}")
        print(f"Total acquired: {total_certified:,}")

        print(
            f"Progress: "
            f"{100 * total_certified / TARGET_EVENTS:.2f}%"
        )

    except Exception as error:

        print("Acquisition error:", error)

        # Remove incomplete source-file outputs.
        for filename in saved_files:
            (OUTPUT / filename).unlink(missing_ok=True)

        print("Skipping unsuccessful source.")

elapsed = (time.time() - start_time) / 60

print("\n" + "=" * 65)
print("ACQUISITION SUMMARY")
print("=" * 65)

print(f"Completed source files: {len(records)}")
print(f"Certified events: {total_certified:,}")
print(f"Elapsed time: {elapsed:.2f} minutes")
