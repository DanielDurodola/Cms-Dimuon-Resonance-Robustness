from pathlib import Path
import os
import sys
os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path.cwd()))
import matplotlib
matplotlib.use("Agg")

OUTPUT=Path("data/raw")

import awkward as ak
import numpy as np
import pandas as pd
from pathlib import Path
import time

PAIR_OUTPUT = Path("data/processed")
PAIR_OUTPUT.mkdir(parents=True, exist_ok=True)

start = time.time()

total_pairs = 0
total_os = 0
total_ss = 0
invalid_pairs = 0

for i, path in enumerate(
    sorted(OUTPUT.glob("*.parquet")), start=1
):

    events = ak.from_parquet(str(path))

    muon_fields = [
        field for field in events.fields
        if field.startswith("Muon_")
    ]

    muons = ak.zip({
        field.replace("Muon_", "", 1): events[field]
        for field in muon_fields
    })

    pairs = ak.combinations(
        muons,
        2,
        fields=["mu1", "mu2"]
    )

    a = pairs.mu1
    b = pairs.mu2

    pt1 = ak.values_astype(a.pt, np.float64)
    pt2 = ak.values_astype(b.pt, np.float64)

    eta1 = ak.values_astype(a.eta, np.float64)
    eta2 = ak.values_astype(b.eta, np.float64)

    phi1 = ak.values_astype(a.phi, np.float64)
    phi2 = ak.values_astype(b.phi, np.float64)

    m1 = ak.values_astype(a.mass, np.float64)
    m2 = ak.values_astype(b.mass, np.float64)

    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)

    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)

    E1 = np.sqrt(
        px1**2 + py1**2 + pz1**2 + m1**2
    )

    E2 = np.sqrt(
        px2**2 + py2**2 + pz2**2 + m2**2
    )

    mass_squared = (
        (E1 + E2)**2
        - (px1 + px2)**2
        - (py1 + py2)**2
        - (pz1 + pz2)**2
    )

    mass = np.sqrt(
        np.maximum(mass_squared, 0)
    )

    pair_pt = np.sqrt(
        (px1 + px2)**2
        + (py1 + py2)**2
    )

    delta_phi = (
        (phi1 - phi2 + np.pi)
        % (2 * np.pi)
    ) - np.pi

    delta_eta = eta1 - eta2

    delta_r = np.sqrt(
        delta_eta**2 + delta_phi**2
    )

    charge_product = a.charge * b.charge

    valid = (
        np.isfinite(mass)
        & np.isfinite(pair_pt)
        & np.isfinite(delta_r)
        & (mass_squared >= -1e-8)
        & (pt1 > 0)
        & (pt2 > 0)
        & (abs(a.charge) == 1)
        & (abs(b.charge) == 1)
    )

    invalid_pairs += int(ak.sum(~valid))

    def flatten(array):
        return ak.to_numpy(
            ak.flatten(array[valid])
        )

    columns = {
        "mass": flatten(mass),
        "pair_pt": flatten(pair_pt),
        "delta_eta": flatten(delta_eta),
        "delta_phi": flatten(delta_phi),
        "delta_r": flatten(delta_r),
        "charge_product": flatten(charge_product),
        "opposite_sign": flatten(charge_product == -1),
        "leading_pt": flatten(np.maximum(pt1, pt2)),
        "subleading_pt": flatten(np.minimum(pt1, pt2)),
        "max_abs_eta": flatten(
            np.maximum(abs(eta1), abs(eta2))
        ),
    }

    # Preserve individual muon measurements.
    for field in muons.fields:
        columns[f"mu1_{field}"] = flatten(a[field])
        columns[f"mu2_{field}"] = flatten(b[field])

    # Preserve event identity and trigger information.
    event_fields = [
        "run", "luminosityBlock", "event", "nMuon"
    ]

    event_fields += [
        field for field in events.fields
        if field.startswith("HLT_")
    ]

    for field in event_fields:

        broadcast = ak.broadcast_arrays(
            events[field],
            mass
        )[0]

        columns[field] = flatten(broadcast)

    df_pairs = pd.DataFrame(columns)

    df_pairs.to_parquet(
        PAIR_OUTPUT / path.name,
        compression="zstd",
        index=False
    )

    n = len(df_pairs)
    n_os = int(df_pairs["opposite_sign"].sum())
    n_ss = n - n_os

    total_pairs += n
    total_os += n_os
    total_ss += n_ss

    print(
        f"Batch {i}: "
        f"{n:,} pairs | "
        f"OS: {n_os:,} | "
        f"SS: {n_ss:,}"
    )

print("\n" + "=" * 60)
print("DIMUON RECONSTRUCTION SUMMARY")
print("=" * 60)

print("Total valid pairs:", f"{total_pairs:,}")
print("Opposite-sign pairs:", f"{total_os:,}")
print("Same-sign pairs:", f"{total_ss:,}")
print("Invalid pairs rejected:", invalid_pairs)

print(
    "Elapsed time:",
    round(time.time() - start, 2),
    "seconds"
)
