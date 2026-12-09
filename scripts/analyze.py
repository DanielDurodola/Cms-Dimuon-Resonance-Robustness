from pathlib import Path
import os
import sys
os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path.cwd()))
import matplotlib
matplotlib.use("Agg")

PAIR_OUTPUT = Path("data/processed")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Original notebook cell 16

import matplotlib.pyplot as plt

bins = np.geomspace(0.21, 150, 500)

os_hist = np.zeros(len(bins) - 1)
ss_hist = np.zeros(len(bins) - 1)

for path in sorted(PAIR_OUTPUT.glob("*.parquet")):

    data = pd.read_parquet(
        path,
        columns=["mass", "opposite_sign"]
    )

    os_mass = data.loc[
        data["opposite_sign"], "mass"
    ]

    ss_mass = data.loc[
        ~data["opposite_sign"], "mass"
    ]

    os_hist += np.histogram(os_mass, bins=bins)[0]
    ss_hist += np.histogram(ss_mass, bins=bins)[0]

fig, ax = plt.subplots(figsize=(15, 8))

ax.stairs(
    os_hist,
    bins,
    label="Opposite-sign dimuons",
    linewidth=1.5,
    color="navy"
)

ax.stairs(
    ss_hist,
    bins,
    label="Same-sign dimuons",
    linewidth=1.2,
    color="darkorange",
    alpha=0.8
)

references = {
    r"$\eta$": 0.548,
    r"$\rho/\omega$": 0.779,
    r"$\phi$": 1.019,
    r"$J/\psi$": 3.097,
    r"$\psi(2S)$": 3.686,
    r"$\Upsilon(1S)$": 9.460,
    r"$Z$": 91.188
}

for name, mass in references.items():

    ax.axvline(
        mass,
        linestyle="--",
        color="gray",
        alpha=0.6
    )

    ax.text(
        mass,
        0.97,
        name,
        transform=ax.get_xaxis_transform(),
        rotation=90,
        va="top",
        ha="right"
    )

ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Dimuon invariant mass (GeV)")
ax.set_ylabel("Candidates per bin")

ax.set_title(
    "CMS Open Data — Dimuon Invariant Mass Spectrum\n"
    "2016 Run G | 13 TeV | 1,091,587 certified events"
)

ax.legend()
ax.grid(alpha=0.15)

fig.tight_layout()

fig.savefig(
    "figures/cms_dimuon_mass_spectrum.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

pd.DataFrame({
    "mass_lower_GeV": bins[:-1],
    "mass_upper_GeV": bins[1:],
    "opposite_sign_count": os_hist.astype(int),
    "same_sign_count": ss_hist.astype(int)
}).to_csv(
    "results/dimuon_mass_spectrum.csv",
    index=False
)


# Original notebook cell 17

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

FIGURES = Path("figures")
RESULTS = Path("results")

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

frames = []

for path in sorted(PAIR_OUTPUT.glob("*.parquet")):

    frames.append(pd.read_parquet(
        path,
        columns=[
            "mass",
            "opposite_sign",
            "leading_pt",
            "subleading_pt",
            "max_abs_eta",
            "mu1_looseId",
            "mu2_looseId"
        ]
    ))

data = pd.concat(frames, ignore_index=True)

# Preliminary offline quality selection.
quality = (
    (data["subleading_pt"] > 2.0)
    & (data["max_abs_eta"] < 2.4)
    & data["mu1_looseId"]
    & data["mu2_looseId"]
)

windows = [
    ("eta", 0.45, 0.65, 0.548, 100),
    ("rho_omega", 0.65, 0.90, 0.783, 125),
    ("phi", 0.90, 1.12, 1.019, 110),
    ("Jpsi", 2.95, 3.30, 3.097, 140),
    ("Psi2S", 3.45, 3.90, 3.686, 100),
    ("Upsilon", 8.50, 11.00, 9.460, 125),
    ("Z", 70.0, 110.0, 91.188, 100)
]

summary = []

for name, low, high, reference, n_bins in windows:

    bins = np.linspace(low, high, n_bins + 1)

    os = data["opposite_sign"]
    ss = ~os

    raw_os = np.histogram(
        data.loc[os, "mass"], bins
    )[0]

    raw_ss = np.histogram(
        data.loc[ss, "mass"], bins
    )[0]

    selected_os = np.histogram(
        data.loc[os & quality, "mass"], bins
    )[0]

    selected_ss = np.histogram(
        data.loc[ss & quality, "mass"], bins
    )[0]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.stairs(
        raw_os, bins,
        label="Baseline OS",
        color="navy"
    )

    ax.stairs(
        raw_ss, bins,
        label="Baseline SS",
        color="darkorange"
    )

    ax.stairs(
        selected_os, bins,
        label="Quality-selected OS",
        color="green"
    )

    ax.stairs(
        selected_ss, bins,
        label="Quality-selected SS",
        color="gray",
        linestyle=":"
    )

    ax.axvline(
        reference,
        color="red",
        linestyle="--",
        label="Reference mass"
    )

    if name == "Upsilon":
        for ref in [10.023, 10.355]:
            ax.axvline(
                ref,
                color="red",
                linestyle="--"
            )

    ax.set_xlabel("Dimuon invariant mass (GeV)")
    ax.set_ylabel("Candidates per bin")
    ax.set_title(f"CMS Dimuon Spectrum: {name}")
    ax.legend()
    ax.grid(alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{name}_spectrum.png",
        dpi=300
    )

    fig.savefig(
        FIGURES / f"{name}_spectrum.pdf"
    )

    plt.close()
    plt.close(fig)

    pd.DataFrame({
        "mass_lower": bins[:-1],
        "mass_upper": bins[1:],
        "baseline_os": raw_os,
        "baseline_ss": raw_ss,
        "selected_os": selected_os,
        "selected_ss": selected_ss
    }).to_csv(
        RESULTS / f"{name}_spectrum.csv",
        index=False
    )

    summary.append({
        "resonance": name,
        "reference_mass_GeV": reference,
        "window_lower_GeV": low,
        "window_upper_GeV": high,
        "baseline_os": int(raw_os.sum()),
        "baseline_ss": int(raw_ss.sum()),
        "selected_os": int(selected_os.sum()),
        "selected_ss": int(selected_ss.sum()),
        "os_retention_percent": (
            100 * selected_os.sum()
            / max(raw_os.sum(), 1)
        )
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS / "resonance_window_summary.csv",
    index=False
)

print("\nRESONANCE WINDOW SUMMARY\n")
print(summary_df.to_string(index=False))


# Original notebook cell 18

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

frames = []

for path in sorted(PAIR_OUTPUT.glob("*.parquet")):

    batch = pd.read_parquet(path)

    columns = [
        "mass",
        "opposite_sign",
        "run",
        "luminosityBlock",
        "event"
    ]

    columns += [
        c for c in batch.columns
        if c.startswith("HLT_")
    ]

    frames.append(batch[columns])

trigger_data = pd.concat(
    frames,
    ignore_index=True
)

trigger_columns = [
    c for c in trigger_data.columns
    if c.startswith("HLT_")
]

os = trigger_data["opposite_sign"]

bins = np.linspace(0.21, 6.0, 580)

baseline = np.histogram(
    trigger_data.loc[os, "mass"],
    bins
)[0]

summary = []
histograms = {
    "mass_lower_GeV": bins[:-1],
    "mass_upper_GeV": bins[1:],
    "baseline_os": baseline
}

for trigger in trigger_columns:

    known = trigger_data[trigger].notna()
    fired = trigger_data[trigger].eq(True)

    selected = os & known & fired

    count = int(selected.sum())

    unique_events = trigger_data.loc[
        selected,
        ["run", "luminosityBlock", "event"]
    ].drop_duplicates().shape[0]

    summary.append({
        "trigger": trigger,
        "known_os_candidates": int((os & known).sum()),
        "os_candidates": count,
        "unique_os_events": unique_events
    })

    hist = np.histogram(
        trigger_data.loc[selected, "mass"],
        bins
    )[0]

    histograms[trigger] = hist

    if count < 100:
        continue

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.stairs(
        baseline,
        bins,
        label="All OS candidates",
        color="navy",
        alpha=0.6
    )

    ax.stairs(
        hist,
        bins,
        label=trigger,
        color="darkorange"
    )

    ax.set_yscale("log")
    ax.set_xlabel("Dimuon invariant mass (GeV)")
    ax.set_ylabel("Candidates per bin")
    ax.set_title("Trigger-conditioned dimuon spectrum")

    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{trigger}_spectrum.png",
        dpi=300
    )

    fig.savefig(
        FIGURES / f"{trigger}_spectrum.pdf"
    )

    plt.close(fig)

trigger_summary = pd.DataFrame(summary)

trigger_summary = trigger_summary.sort_values(
    "os_candidates",
    ascending=False
)

trigger_summary.to_csv(
    RESULTS / "trigger_summary.csv",
    index=False
)

pd.DataFrame(histograms).to_csv(
    RESULTS / "trigger_conditioned_spectra.csv",
    index=False
)

print("TRIGGER INVESTIGATION")
print("=" * 70)
print(trigger_summary.to_string(index=False))

print("\nTrigger analysis completed.")


# Original notebook cell 19

dominant_trigger = (
    "HLT_DoubleMu4_LowMassNonResonantTrk_Displaced"
)

os_data = trigger_data.loc[
    trigger_data["opposite_sign"]
].copy()

fired = os_data[dominant_trigger].eq(True)
not_fired = os_data[dominant_trigger].eq(False)

bins = np.linspace(0.21, 6.0, 580)

h_on = np.histogram(
    os_data.loc[fired, "mass"], bins
)[0]

h_off = np.histogram(
    os_data.loc[not_fired, "mass"], bins
)[0]

total = h_on + h_off

fraction = np.divide(
    h_on,
    total,
    out=np.full(len(total), np.nan),
    where=total > 0
)

fig, axes = plt.subplots(
    2, 1, figsize=(13, 10),
    sharex=True
)

axes[0].stairs(
    h_on, bins,
    label="Dominant trigger fired"
)

axes[0].stairs(
    h_off, bins,
    label="Dominant trigger did not fire"
)

axes[0].set_yscale("log")
axes[0].set_ylabel("Candidates per bin")
axes[0].legend()

axes[1].stairs(
    fraction, bins,
    color="purple"
)

axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("Trigger-associated fraction")
axes[1].set_xlabel("Dimuon invariant mass (GeV)")

for ax in axes:

    for edge in [0.5, 1.0, 2.9, 4.0, 5.0]:
        ax.axvline(
            edge,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

    ax.grid(alpha=0.15)

fig.suptitle(
    "Trigger-Associated Spectral Distortions\n"
    "CMS 2016 Open Data, 13 TeV"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "dominant_trigger_distortions.png",
    dpi=300
)

fig.savefig(
    FIGURES / "dominant_trigger_distortions.pdf"
)

plt.close()

pd.DataFrame({
    "mass_lower_GeV": bins[:-1],
    "mass_upper_GeV": bins[1:],
    "trigger_on": h_on,
    "trigger_off": h_off,
    "trigger_fraction": fraction
}).to_csv(
    RESULTS / "dominant_trigger_distortions.csv",
    index=False
)

print("Trigger-on OS candidates:", fired.sum())
print("Trigger-off OS candidates:", not_fired.sum())


# Original notebook cell 20

split_summary = []

for path in sorted(PAIR_OUTPUT.glob("*.parquet")):

    batch = pd.read_parquet(path)

    event_hash = pd.util.hash_pandas_object(
        batch[["run", "luminosityBlock", "event"]],
        index=False
    ).to_numpy(dtype=np.uint64)

    batch["development_sample"] = (
        event_hash % 100 < 70
    )

    batch.to_parquet(
        path,
        compression="zstd",
        index=False
    )

    split_summary.append(
        batch[[
            "run",
            "luminosityBlock",
            "event",
            "development_sample"
        ]].drop_duplicates()
    )

event_split = pd.concat(
    split_summary,
    ignore_index=True
).drop_duplicates()

n_dev = int(
    event_split["development_sample"].sum()
)

n_val = len(event_split) - n_dev

print("STATISTICAL SAMPLE SUMMARY")
print("=" * 60)
print("Development events:", n_dev)
print("Validation events:", n_val)
print("Total events with valid pairs:", len(event_split))

event_split.groupby(
    "development_sample"
).size().rename(
    "event_count"
).to_csv(
    RESULTS / "statistical_sample_summary.csv"
)


# Original notebook cell 21

from scipy.optimize import least_squares
from scipy.special import ndtr, expit

fit_frames = []

for path in sorted(PAIR_OUTPUT.glob("*.parquet")):

    fit_frames.append(pd.read_parquet(
        path,
        columns=[
            "mass",
            "opposite_sign",
            "development_sample",
            "leading_pt",
            "subleading_pt",
            "max_abs_eta",
            "mu1_looseId",
            "mu2_looseId"
        ]
    ))

fit_data = pd.concat(
    fit_frames,
    ignore_index=True
)

fit_data = fit_data.loc[
    fit_data["opposite_sign"]
    & fit_data["development_sample"]
].copy()

quality = (
    (fit_data["subleading_pt"] > 2)
    & (fit_data["max_abs_eta"] < 2.4)
    & fit_data["mu1_looseId"]
    & fit_data["mu2_looseId"]
)

RESONANCES = {
    "rho_omega": (0.65, 0.90, 0.783, 125),
    "phi": (0.90, 1.12, 1.019, 110),
    "Jpsi": (2.95, 3.30, 3.097, 140)
}


from src.fitting import fit_resonance


fit_results = []

for name, config in RESONANCES.items():

    models = ["linear", "quadratic"]

    if name == "phi":
        models.append("step")

    for selection, sample in [
        ("baseline", fit_data),
        ("quality", fit_data.loc[quality])
    ]:

        for model in models:

            result = fit_resonance(
                sample["mass"].to_numpy(),
                config,
                model
            )

            S = result["signal_yield"]
            B = result["background_yield"]

            fit_results.append({
                "resonance": name,
                "selection": selection,
                "model": model,
                "success": result["success"],
                "boundary_hit": result["boundary_hit"],
                "fitted_mass_GeV": result["mass"],
                "observed_sigma_GeV": result["width"],
                "mass_shift_MeV": (
                    1000 * (result["mass"] - config[2])
                ),
                "signal_yield": S,
                "background_yield": B,
                "purity_proxy": S / max(S + B, 1),
                "significance_proxy": (
                    S / np.sqrt(max(S + B, 1))
                ),
                "deviance_per_dof": (
                    result["deviance"] / result["dof"]
                ),
                "AIC": result["aic"]
            })

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            ax.stairs(
                result["observed"],
                result["edges"],
                label="CMS data"
            )

            ax.stairs(
                result["signal"]
                + result["background"],
                result["edges"],
                label="Total fit"
            )

            ax.stairs(
                result["background"],
                result["edges"],
                label="Background",
                linestyle="--"
            )

            ax.stairs(
                result["signal"],
                result["edges"],
                label="Signal component"
            )

            ax.set_xlabel(
                "Dimuon invariant mass (GeV)"
            )

            ax.set_ylabel("Candidates per bin")

            ax.set_title(
                f"{name} | {selection} | {model}"
            )

            ax.legend()
            fig.tight_layout()

            filename = (
                f"fit_{name}_{selection}_{model}"
            )

            fig.savefig(
                FIGURES / f"{filename}.png",
                dpi=300
            )

            fig.savefig(
                FIGURES / f"{filename}.pdf"
            )

            plt.close(fig)

fit_summary = pd.DataFrame(fit_results)

fit_summary.to_csv(
    RESULTS / "preliminary_resonance_fits.csv",
    index=False
)

print(
    fit_summary.round(5).to_string(index=False)
)


# Original notebook cell 22

import itertools
import time

start = time.time()

columns = [
    "mass",
    "opposite_sign",
    "development_sample",
    "leading_pt",
    "subleading_pt",
    "max_abs_eta",
    "delta_r",
    "mu1_looseId",
    "mu2_looseId",
    "mu1_mediumId",
    "mu2_mediumId",
    "mu1_tightId",
    "mu2_tightId"
]

atlas_data = pd.concat([
    pd.read_parquet(path, columns=columns)
    for path in sorted(PAIR_OUTPUT.glob("*.parquet"))
], ignore_index=True)

atlas_data = atlas_data.loc[
    atlas_data["opposite_sign"]
    & atlas_data["development_sample"]
].copy()

PREFERRED_MODELS = {
    "rho_omega": "linear",
    "phi": "step",
    "Jpsi": "linear"
}

SCAN_PARAMETERS = {
    "subleading_pt": [0, 1, 2, 3, 4, 5, 6],
    "leading_pt": [0, 2, 4, 6, 8, 10, 15],
    "max_abs_eta": [0.8, 1.2, 1.6, 2.0, 2.4],
    "delta_r": [0.1, 0.2, 0.4, 0.8, 1.5, 3, 6],
    "muon_id": ["none", "loose", "medium", "tight"]
}

def selection_mask(data, parameter, threshold):

    if parameter in [
        "subleading_pt",
        "leading_pt"
    ]:
        return data[parameter] >= threshold

    if parameter in [
        "max_abs_eta",
        "delta_r"
    ]:
        return data[parameter] <= threshold

    if parameter == "muon_id":

        if threshold == "none":
            return np.ones(len(data), dtype=bool)

        return (
            data[f"mu1_{threshold}Id"]
            & data[f"mu2_{threshold}Id"]
        )

    raise ValueError(parameter)


atlas_rows = []

for name, config in RESONANCES.items():

    low, high, ref, nbins = config

    region = atlas_data.loc[
        atlas_data["mass"].between(low, high)
    ].copy()

    model = PREFERRED_MODELS[name]

    baseline = fit_resonance(
        region["mass"].to_numpy(),
        config,
        model
    )

    S0 = baseline["signal_yield"]
    B0 = baseline["background_yield"]

    Z0 = S0 / np.sqrt(max(S0 + B0, 1))

    for parameter, thresholds in SCAN_PARAMETERS.items():

        for threshold in thresholds:

            mask = selection_mask(
                region, parameter, threshold
            )

            selected = region.loc[mask]

            row = {
                "resonance": name,
                "parameter": parameter,
                "threshold": threshold,
                "model": model,
                "candidates": len(selected),
                "candidate_retention": (
                    len(selected) / len(region)
                )
            }

            if len(selected) < 200:

                row["status"] = "insufficient_candidates"
                atlas_rows.append(row)
                continue

            try:

                result = fit_resonance(
                    selected["mass"].to_numpy(),
                    config,
                    model
                )

                S = result["signal_yield"]
                B = result["background_yield"]

                Z = S / np.sqrt(max(S + B, 1))

                row.update({
                    "status": "fitted",
                    "success": result["success"],
                    "boundary_hit": result["boundary_hit"],
                    "fitted_mass_GeV": result["mass"],
                    "observed_sigma_GeV": result["width"],
                    "mass_shift_reference_MeV": (
                        1000 * (result["mass"] - ref)
                    ),
                    "mass_shift_baseline_MeV": (
                        1000 * (
                            result["mass"] - baseline["mass"]
                        )
                    ),
                    "signal_yield": S,
                    "background_yield": B,
                    "signal_retention": S / max(S0, 1e-10),
                    "background_rejection": (
                        1 - B / max(B0, 1e-10)
                    ),
                    "purity_proxy": S / max(S + B, 1),
                    "significance_proxy": Z,
                    "relative_significance": (
                        Z / max(Z0, 1e-10)
                    ),
                    "deviance_per_dof": (
                        result["deviance"] / result["dof"]
                    )
                })

            except Exception as error:

                row["status"] = "fit_error"
                row["error"] = str(error)

            atlas_rows.append(row)

    print(f"Completed: {name}")

atlas = pd.DataFrame(atlas_rows)

atlas.to_csv(
    RESULTS / "cross_resonance_robustness_atlas.csv",
    index=False
)

print("\nROBUSTNESS ATLAS SUMMARY")
print("=" * 60)

print("Total configurations:", len(atlas))
print(atlas["status"].value_counts())

print(
    "Elapsed time:",
    round(time.time() - start, 2),
    "seconds"
)


# Original notebook cell 23

metrics = {
    "signal_retention": "Fitted signal retention",
    "background_rejection": "Background rejection",
    "relative_significance": "Relative significance proxy",
    "mass_shift_baseline_MeV": "Peak displacement (MeV)"
}

resonance_names = list(RESONANCES)

for parameter, thresholds in SCAN_PARAMETERS.items():

    for metric, label in metrics.items():

        matrix = np.full(
            (len(resonance_names), len(thresholds)),
            np.nan
        )

        for i, name in enumerate(resonance_names):

            for j, threshold in enumerate(thresholds):

                rows = atlas.loc[
                    (atlas["resonance"] == name)
                    & (atlas["parameter"] == parameter)
                    & (atlas["threshold"] == threshold)
                    & (atlas["status"] == "fitted")
                    & (atlas["success"] == True)
                    & (atlas["boundary_hit"] == False)
                ]

                if len(rows):
                    matrix[i, j] = rows.iloc[0][metric]

        fig, ax = plt.subplots(figsize=(11, 4))

        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap="coolwarm" if "shift" in metric else "viridis"
        )

        ax.set_xticks(range(len(thresholds)))
        ax.set_xticklabels(thresholds)

        ax.set_yticks(range(len(resonance_names)))
        ax.set_yticklabels(resonance_names)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):

                if np.isfinite(matrix[i, j]):

                    ax.text(
                        j, i,
                        f"{matrix[i, j]:.2f}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=9
                    )

        ax.set_xlabel(parameter)
        ax.set_title(f"{label} — {parameter}")

        fig.colorbar(image, ax=ax)
        fig.tight_layout()

        filename = f"atlas_{parameter}_{metric}"

        fig.savefig(
            FIGURES / f"{filename}.png",
            dpi=300
        )

        fig.savefig(
            FIGURES / f"{filename}.pdf"
        )

        plt.close(fig)

print("Robustness heatmaps generated.")


# Original notebook cell 24

eligible = atlas.loc[
    (atlas["status"] == "fitted")
    & (atlas["success"] == True)
    & (atlas["boundary_hit"] == False)
    & (atlas["signal_retention"] >= 0.70)
    & (atlas["deviance_per_dof"] <= 1.5)
].copy()

best = (
    eligible
    .sort_values(
        "relative_significance",
        ascending=False
    )
    .groupby("resonance")
    .head(5)
)

best.to_csv(
    RESULTS / "promising_selection_configurations.csv",
    index=False
)

print(best[[
    "resonance",
    "parameter",
    "threshold",
    "signal_retention",
    "background_rejection",
    "relative_significance",
    "mass_shift_baseline_MeV",
    "deviance_per_dof"
]].round(5).to_string(index=False))


# Original notebook cell 25

import itertools
import time
import numpy as np
import pandas as pd

start = time.time()

optimization_rows = []

BASELINES = {}

for name, config in RESONANCES.items():

    low, high, ref, nbins = config

    region = atlas_data.loc[
        atlas_data["mass"].between(low, high)
    ]

    BASELINES[name] = fit_resonance(
        region["mass"].to_numpy(),
        config,
        PREFERRED_MODELS[name]
    )


def combined_mask(
    data, muon_id, pt_min,
    eta_max, dr_max
):

    mask = (
        (data["subleading_pt"] >= pt_min)
        & (data["max_abs_eta"] <= eta_max)
        & (data["delta_r"] <= dr_max)
    )

    if muon_id != "none":

        mask &= (
            data[f"mu1_{muon_id}Id"]
            & data[f"mu2_{muon_id}Id"]
        )

    return mask


grid = list(itertools.product(
    ["none", "loose", "medium", "tight"],
    [0, 2, 4],
    [1.6, 2.0, 2.4, 10.0],
    [0.2, 0.4, 0.8, 1.5, 10.0]
))

scaled_grid = list(itertools.product(
    ["none", "loose", "medium", "tight"],
    [0, 0.5, 1, 2, 3],
    [1.6, 2.0, 2.4, 10.0],
    [0.2, 0.4, 0.8, 1.5, 10.0]
))

for name, config in RESONANCES.items():

    low, high, ref, nbins = config

    region = atlas_data.loc[
        atlas_data["mass"].between(low, high)
    ].copy()

    base = BASELINES[name]

    S0 = base["signal_yield"]
    B0 = base["background_yield"]

    Z0 = S0 / np.sqrt(S0 + B0)

    for strategy, configurations in [
        ("absolute", grid),
        ("mass_scaled", scaled_grid)
    ]:

        for idx, parameters in enumerate(
            configurations
        ):

            muon_id, pt_value, eta_max, dr_max = parameters

            pt_min = (
                pt_value * ref
                if strategy == "mass_scaled"
                else pt_value
            )

            mask = combined_mask(
                region,
                muon_id,
                pt_min,
                eta_max,
                dr_max
            )

            masses = region.loc[
                mask, "mass"
            ].to_numpy()

            row = {
                "resonance": name,
                "strategy": strategy,
                "configuration_id": idx,
                "muon_id": muon_id,
                "pt_parameter": pt_value,
                "pt_min_GeV": pt_min,
                "eta_max": eta_max,
                "dr_max": dr_max,
                "candidates": len(masses)
            }

            if len(masses) < 200:

                row["status"] = "insufficient"
                optimization_rows.append(row)
                continue

            try:

                result = fit_resonance(
                    masses,
                    config,
                    PREFERRED_MODELS[name]
                )

                S = result["signal_yield"]
                B = result["background_yield"]

                Z = S / np.sqrt(max(S + B, 1))

                row.update({
                    "status": "fitted",
                    "success": result["success"],
                    "boundary_hit": result["boundary_hit"],
                    "signal_retention": S / S0,
                    "background_rejection": 1 - B / B0,
                    "purity_proxy": S / max(S + B, 1),
                    "relative_significance": Z / Z0,
                    "mass_shift_MeV": 1000 * (
                        result["mass"] - base["mass"]
                    ),
                    "observed_sigma_GeV": result["width"],
                    "deviance_per_dof": (
                        result["deviance"]
                        / result["dof"]
                    )
                })

            except Exception as error:

                row["status"] = "fit_error"
                row["error"] = str(error)

            optimization_rows.append(row)

        print(
            f"Completed: {name} | {strategy}"
        )

optimization = pd.DataFrame(
    optimization_rows
)

optimization.to_csv(
    RESULTS / "multidimensional_optimization.csv",
    index=False
)

print("\nOPTIMIZATION SUMMARY")
print("=" * 60)

print("Total configurations:", len(optimization))

print(optimization["status"].value_counts())

print(
    "Elapsed time:",
    round(time.time() - start, 2),
    "seconds"
)


# Original notebook cell 26

eligible_opt = optimization.loc[
    (optimization["status"] == "fitted")
    & (optimization["success"] == True)
    & (optimization["boundary_hit"] == False)
    & (optimization["signal_retention"] >= 0.70)
    & (optimization["deviance_per_dof"] <= 1.5)
    & (optimization["mass_shift_MeV"].abs() <= 5)
].copy()

# Independently optimized absolute selections.
specific = (
    eligible_opt.loc[
        eligible_opt["strategy"] == "absolute"
    ]
    .sort_values(
        "relative_significance",
        ascending=False
    )
    .groupby("resonance")
    .head(1)
    .copy()
)

specific["final_strategy"] = "resonance_specific"

chosen = [specific]

# Common absolute and mass-scaled selections.
for strategy in ["absolute", "mass_scaled"]:

    subset = eligible_opt.loc[
        eligible_opt["strategy"] == strategy
    ]

    scores = subset.groupby(
        "configuration_id"
    ).agg(
        resonance_count=("resonance", "nunique"),
        mean_score=("relative_significance", "mean"),
        worst_score=("relative_significance", "min")
    )

    scores = scores.loc[
        scores["resonance_count"] == len(RESONANCES)
    ]

    if scores.empty:

        print("No eligible common selection:", strategy)
        continue

    best_id = scores.sort_values(
        ["mean_score", "worst_score"],
        ascending=False
    ).index[0]

    best_rows = subset.loc[
        subset["configuration_id"] == best_id
    ].copy()

    best_rows["final_strategy"] = (
        "universal"
        if strategy == "absolute"
        else "mass_scaled"
    )

    chosen.append(best_rows)

final_selections = pd.concat(
    chosen,
    ignore_index=True
)

final_selections.to_csv(
    RESULTS / "optimized_selection_strategies.csv",
    index=False
)

display_columns = [
    "final_strategy",
    "resonance",
    "muon_id",
    "pt_min_GeV",
    "eta_max",
    "dr_max",
    "signal_retention",
    "background_rejection",
    "relative_significance",
    "mass_shift_MeV"
]

print("\nOPTIMAL SELECTION STRATEGIES\n")

print(
    final_selections[display_columns]
    .round(5)
    .to_string(index=False)
)


# Original notebook cell 27

validation = pd.concat([
    pd.read_parquet(path, columns=columns)
    for path in sorted(PAIR_OUTPUT.glob("*.parquet"))
], ignore_index=True)

validation = validation.loc[
    validation["opposite_sign"]
    & ~validation["development_sample"]
].copy()

validation_rows = []

for _, choice in final_selections.iterrows():

    name = choice["resonance"]

    config = RESONANCES[name]

    low, high, ref, nbins = config

    region = validation.loc[
        validation["mass"].between(low, high)
    ]

    model = PREFERRED_MODELS[name]

    baseline = fit_resonance(
        region["mass"].to_numpy(),
        config,
        model
    )

    mask = combined_mask(
        region,
        choice["muon_id"],
        choice["pt_min_GeV"],
        choice["eta_max"],
        choice["dr_max"]
    )

    selected = fit_resonance(
        region.loc[mask, "mass"].to_numpy(),
        config,
        model
    )

    S0 = baseline["signal_yield"]
    B0 = baseline["background_yield"]

    S = selected["signal_yield"]
    B = selected["background_yield"]

    Z0 = S0 / np.sqrt(max(S0 + B0, 1))
    Z = S / np.sqrt(max(S + B, 1))

    validation_rows.append({
        "strategy": choice["final_strategy"],
        "resonance": name,
        "baseline_fit_success": baseline["success"],
        "selected_fit_success": selected["success"],
        "baseline_boundary_hit": baseline["boundary_hit"],
        "selected_boundary_hit": selected["boundary_hit"],
        "baseline_candidates": len(region),
        "selected_candidates": int(mask.sum()),
        "baseline_signal": S0,
        "selected_signal": S,
        "signal_retention": S / max(S0, 1e-10),
        "background_rejection": 1 - B / max(B0, 1e-10),
        "development_relative_significance": (
            choice["relative_significance"]
        ),
        "validation_relative_significance": (
            Z / max(Z0, 1e-10)
        ),
        "baseline_mass_GeV": baseline["mass"],
        "selected_mass_GeV": selected["mass"],
        "mass_shift_MeV": 1000 * (
            selected["mass"] - baseline["mass"]
        ),
        "observed_sigma_GeV": selected["width"],
        "deviance_per_dof": (
            selected["deviance"] / selected["dof"]
        )
    })

validation_results = pd.DataFrame(
    validation_rows
)

validation_results.to_csv(
    RESULTS / "held_out_validation_results.csv",
    index=False
)

print("\nHELD-OUT VALIDATION RESULTS\n")

print(
    validation_results.round(5)
    .to_string(index=False)
)


# Original notebook cell 28

import numpy as np
import pandas as pd
import time

start = time.time()

N_BOOTSTRAP = 2000
RANDOM_SEED = 2026

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_columns = list(dict.fromkeys(
    columns + ["run", "luminosityBlock", "event"]
))

bootstrap_data = pd.concat([
    pd.read_parquet(path, columns=bootstrap_columns)
    for path in sorted(PAIR_OUTPUT.glob("*.parquet"))
], ignore_index=True)

bootstrap_data = bootstrap_data.loc[
    bootstrap_data["opposite_sign"]
    & ~bootstrap_data["development_sample"]
].copy()

bootstrap_rows = []

def acceptable_fit(result):
    return (
        result["success"]
        and not result["boundary_hit"]
        and result["signal_yield"] > 0
    )

for name in ["rho_omega", "Jpsi"]:

    config = RESONANCES[name]
    low, high, ref, nbins = config

    region = bootstrap_data.loc[
        bootstrap_data["mass"].between(low, high)
    ].copy()

    event_index = pd.MultiIndex.from_frame(
        region[["run", "luminosityBlock", "event"]]
    )

    event_codes, unique_events = pd.factorize(
        event_index
    )

    n_events = len(unique_events)

    masses = region["mass"].to_numpy()

    choices = final_selections.loc[
        final_selections["resonance"] == name
    ]

    masks = {}

    for _, choice in choices.iterrows():

        masks[choice["final_strategy"]] = (
            combined_mask(
                region,
                choice["muon_id"],
                choice["pt_min_GeV"],
                choice["eta_max"],
                choice["dr_max"]
            ).to_numpy(dtype=bool)
        )

    for repetition in range(N_BOOTSTRAP):

        sampled_events = rng.integers(
            0, n_events, size=n_events
        )

        event_weights = np.bincount(
            sampled_events,
            minlength=n_events
        )

        weights = event_weights[event_codes]

        baseline_masses = np.repeat(
            masses, weights
        )

        baseline = fit_resonance(
            baseline_masses,
            config,
            PREFERRED_MODELS[name]
        )

        for strategy, mask in masks.items():

            row = {
                "resonance": name,
                "strategy": strategy,
                "repetition": repetition,
                "status": "invalid_fit"
            }

            if not acceptable_fit(baseline):
                bootstrap_rows.append(row)
                continue

            selected_masses = np.repeat(
                masses[mask],
                weights[mask]
            )

            selected = fit_resonance(
                selected_masses,
                config,
                PREFERRED_MODELS[name]
            )

            if not acceptable_fit(selected):
                bootstrap_rows.append(row)
                continue

            S0 = baseline["signal_yield"]
            B0 = baseline["background_yield"]

            S = selected["signal_yield"]
            B = selected["background_yield"]

            Z0 = S0 / np.sqrt(S0 + B0)
            Z = S / np.sqrt(S + B)

            row.update({
                "status": "valid",
                "baseline_mass_GeV": baseline["mass"],
                "selected_mass_GeV": selected["mass"],
                "mass_shift_MeV": 1000 * (
                    selected["mass"] - baseline["mass"]
                ),
                "observed_sigma_GeV": selected["width"],
                "signal_yield": S,
                "signal_retention": S / S0,
                "background_rejection": 1 - B / B0,
                "relative_significance": Z / Z0
            })

            bootstrap_rows.append(row)

        if (repetition + 1) % 50 == 0:
            print(
                name,
                repetition + 1,
                "/",
                N_BOOTSTRAP
            )

bootstrap = pd.DataFrame(bootstrap_rows)

bootstrap.to_csv(
    RESULTS / "event_level_bootstrap.csv",
    index=False
)

print("\nBOOTSTRAP SUMMARY")
print("=" * 60)

print(bootstrap["status"].value_counts())

print(
    "Elapsed time:",
    round(time.time() - start, 2),
    "seconds"
)



# Original notebook cell 29

bootstrap_summary_rows = []

bootstrap_metrics = [
    "selected_mass_GeV",
    "observed_sigma_GeV",
    "mass_shift_MeV",
    "signal_yield",
    "signal_retention",
    "background_rejection",
    "relative_significance"
]

for (name, strategy), group in bootstrap.groupby(
    ["resonance", "strategy"]
):

    valid = group.loc[
        group["status"] == "valid"
    ]

    for metric in bootstrap_metrics:

        values = valid[metric].dropna().to_numpy()

        if len(values) == 0:
            continue

        bootstrap_summary_rows.append({
            "resonance": name,
            "strategy": strategy,
            "metric": metric,
            "valid_repetitions": len(values),
            "valid_fraction": len(values) / N_BOOTSTRAP,
            "mean": np.mean(values),
            "median": np.median(values),
            "bootstrap_std": np.std(values, ddof=1),
            "ci_95_lower": np.percentile(values, 2.5),
            "ci_95_upper": np.percentile(values, 97.5)
        })

bootstrap_summary = pd.DataFrame(
    bootstrap_summary_rows
)

bootstrap_summary.to_csv(
    RESULTS / "bootstrap_confidence_intervals.csv",
    index=False
)

print("\nSTATISTICAL CONFIDENCE INTERVALS\n")

print(
    bootstrap_summary.loc[
        bootstrap_summary["metric"].isin([
            "relative_significance",
            "mass_shift_MeV"
        ])
    ].round(6).to_string(index=False)
)


# Original notebook cell 30

comparison_rows = []

for name in ["rho_omega", "Jpsi"]:

    subset = bootstrap.loc[
        (bootstrap["resonance"] == name)
        & (bootstrap["status"] == "valid")
    ]

    paired = subset.pivot(
        index="repetition",
        columns="strategy",
        values="relative_significance"
    )

    for strategy in [
        "resonance_specific",
        "mass_scaled"
    ]:

        if not {
            strategy, "universal"
        }.issubset(paired.columns):
            continue

        difference = (
            paired[strategy]
            - paired["universal"]
        ).dropna().to_numpy()

        if len(difference) == 0:
            continue

        comparison_rows.append({
            "resonance": name,
            "comparison": strategy + "_minus_universal",
            "paired_repetitions": len(difference),
            "mean_difference": np.mean(difference),
            "median_difference": np.median(difference),
            "ci_95_lower": np.percentile(difference, 2.5),
            "ci_95_upper": np.percentile(difference, 97.5),
            "fraction_better_than_universal": (
                np.mean(difference > 1e-10)
            ),
            "fraction_equivalent": (
                np.mean(np.abs(difference) <= 1e-10)
            )
        })

paired_comparison = pd.DataFrame(comparison_rows)

paired_comparison.to_csv(
    RESULTS / "paired_strategy_comparison.csv",
    index=False
)

print("\nPAIRED STRATEGY COMPARISON\n")

print(
    paired_comparison.round(6).to_string(index=False)
)


# Original notebook cell 32

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

start = time.time()

momentum_columns = [
    "mass",
    "opposite_sign",
    "development_sample",
    "mu1_pt",
    "mu1_eta",
    "mu1_phi",
    "mu1_mass",
    "mu2_pt",
    "mu2_eta",
    "mu2_phi",
    "mu2_mass"
]

momentum_data = pd.concat([
    pd.read_parquet(
        path,
        columns=momentum_columns
    )
    for path in sorted(
        PAIR_OUTPUT.glob("*.parquet")
    )
], ignore_index=True)

momentum_data = momentum_data.loc[
    momentum_data["opposite_sign"]
    & momentum_data["development_sample"]
].copy()


def scaled_invariant_mass(data, epsilon):

    vectors = []

    for i in [1, 2]:

        pt = data[
            f"mu{i}_pt"
        ].to_numpy(dtype=np.float64)

        eta = data[
            f"mu{i}_eta"
        ].to_numpy(dtype=np.float64)

        phi = data[
            f"mu{i}_phi"
        ].to_numpy(dtype=np.float64)

        mass = data[
            f"mu{i}_mass"
        ].to_numpy(dtype=np.float64)

        pt = pt * (1 + epsilon)

        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)

        energy = np.sqrt(
            px**2 + py**2 + pz**2 + mass**2
        )

        vectors.append(
            (energy, px, py, pz)
        )

    E1, px1, py1, pz1 = vectors[0]
    E2, px2, py2, pz2 = vectors[1]

    mass_squared = (
        (E1 + E2)**2
        - (px1 + px2)**2
        - (py1 + py2)**2
        - (pz1 + pz2)**2
    )

    if np.any(mass_squared < -1e-8):
        raise ValueError(
            "Unphysical negative mass squared"
        )

    return np.sqrt(
        np.maximum(mass_squared, 0)
    )


# Verify reconstruction closure at zero perturbation.
reconstructed = scaled_invariant_mass(
    momentum_data, 0
)

original = momentum_data[
    "mass"
].to_numpy()

closure_error = np.max(
    np.abs(reconstructed - original)
)

print(
    "Maximum reconstruction closure error:",
    closure_error,
    "GeV"
)

np.testing.assert_allclose(
    reconstructed,
    original,
    rtol=1e-7,
    atol=1e-7
)

PERTURBATIONS = [
    -0.01,
    -0.005,
    -0.001,
    0,
    0.001,
    0.005,
    0.01
]

scale_rows = []

# Recalculate all candidate masses before
# applying the fixed resonance fit windows.
for epsilon in PERTURBATIONS:

    shifted_masses = scaled_invariant_mass(
        momentum_data,
        epsilon
    )

    for name, config in RESONANCES.items():

        low, high, ref, nbins = config

        model = PREFERRED_MODELS[name]

        result = fit_resonance(
            shifted_masses,
            config,
            model
        )

        scale_rows.append({
            "resonance": name,
            "epsilon": epsilon,
            "perturbation_percent": 100 * epsilon,
            "model": model,
            "success": result["success"],
            "boundary_hit": result["boundary_hit"],
            "fitted_mass_GeV": result["mass"],
            "observed_sigma_GeV": result["width"],
            "signal_yield": result["signal_yield"],
            "background_yield": result["background_yield"],
            "deviance_per_dof": (
                result["deviance"]
                / result["dof"]
            )
        })

    print(
        f"Completed perturbation: "
        f"{100 * epsilon:+.2f}%"
    )

scale_results = pd.DataFrame(scale_rows)

zero_mass = (
    scale_results.loc[
        scale_results["epsilon"] == 0
    ]
    .set_index("resonance")["fitted_mass_GeV"]
)

scale_results["baseline_mass_GeV"] = (
    scale_results["resonance"].map(zero_mass)
)

scale_results["mass_displacement_MeV"] = (
    1000 * (
        scale_results["fitted_mass_GeV"]
        - scale_results["baseline_mass_GeV"]
    )
)

scale_results["relative_mass_change_percent"] = (
    100 * (
        scale_results["fitted_mass_GeV"]
        / scale_results["baseline_mass_GeV"]
        - 1
    )
)

scale_results.to_csv(
    RESULTS / "momentum_scale_perturbations.csv",
    index=False
)

print("\nMOMENTUM SCALE EXPERIMENT")

print(
    scale_results.round(6)
    .to_string(index=False)
)

print(
    "\nElapsed time:",
    round(time.time() - start, 2),
    "seconds"
)


# Original notebook cell 33

response_rows = []

fig, ax = plt.subplots(figsize=(10, 7))

for name, group in scale_results.groupby(
    "resonance"
):

    group = group.sort_values(
        "perturbation_percent"
    )

    valid = group.loc[
        group["success"]
        & ~group["boundary_hit"]
    ]

    x = valid[
        "perturbation_percent"
    ].to_numpy()

    y = valid[
        "relative_mass_change_percent"
    ].to_numpy()

    ax.plot(
        x, y,
        "o-",
        label=name
    )

    if len(x) < 3:
        continue

    slope, intercept = np.polyfit(
        x, y, 1
    )

    prediction = slope * x + intercept

    residual = y - prediction

    ss_res = np.sum(residual**2)
    ss_tot = np.sum((y - y.mean())**2)

    r_squared = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else np.nan
    )

    response_rows.append({
        "resonance": name,
        "valid_configurations": len(x),
        "response_coefficient": slope,
        "intercept_percent": intercept,
        "R_squared": r_squared,
        "maximum_nonlinearity_percent": (
            np.max(np.abs(residual))
        )
    })

ax.plot(
    [-1, 1],
    [-1, 1],
    "--",
    color="gray",
    label="Ideal proportional response"
)

ax.set_xlabel(
    "Injected momentum-scale perturbation (%)"
)

ax.set_ylabel(
    "Reconstructed peak displacement (%)"
)

ax.set_title(
    "Resonance Sensitivity to Momentum-Scale Perturbations"
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIGURES / "momentum_scale_response.png",
    dpi=300
)

fig.savefig(
    FIGURES / "momentum_scale_response.pdf"
)

plt.close()

response_summary = pd.DataFrame(
    response_rows
)

response_summary.to_csv(
    RESULTS / "momentum_scale_response_summary.csv",
    index=False
)

print("\nMOMENTUM SCALE RESPONSE SUMMARY")

print(
    response_summary.round(6)
    .to_string(index=False)
)


# Original notebook cell 34

import inspect
import numpy as np
import pandas as pd

# Extend the original fitting function with diagnostics.
source = inspect.getsource(fit_resonance)

source = source.replace(
    "def fit_resonance(",
    "def fit_resonance_diagnostic(",
    1
)

source = source.replace(
    '"success": fit.success,',
    '''
        "parameters": fit.x.copy(),
        "lower_bounds": np.asarray(lower),
        "upper_bounds": np.asarray(upper),
        "active_mask": fit.active_mask.copy(),
        "optimality": fit.optimality,
        "nfev": fit.nfev,
        "success": fit.success,
    ''',
    1
)

exec(source, globals())

parameter_names = [
    "signal_normalization",
    "peak_mass",
    "observed_sigma",
    "background_log_normalization",
    "background_slope",
    "step_amplitude",
    "step_position",
    "step_width"
]

phi_config = RESONANCES["phi"]

low, high, ref, nbins = phi_config

diagnostic_rows = []

for sample_name, dataset in [
    ("development", atlas_data),
    ("validation", validation)
]:

    region = dataset.loc[
        dataset["mass"].between(low, high)
    ].copy()

    choice = final_selections.loc[
        (final_selections["resonance"] == "phi")
        & (
            final_selections["final_strategy"]
            == "universal"
        )
    ].iloc[0]

    mask = combined_mask(
        region,
        choice["muon_id"],
        choice["pt_min_GeV"],
        choice["eta_max"],
        choice["dr_max"]
    )

    for selection, selected in [
        ("baseline", region),
        ("universal", region.loc[mask])
    ]:

        result = fit_resonance_diagnostic(
            selected["mass"].to_numpy(),
            phi_config,
            "step"
        )

        for i, name in enumerate(parameter_names):

            active = result["active_mask"][i]

            diagnostic_rows.append({
                "sample": sample_name,
                "selection": selection,
                "parameter": name,
                "value": result["parameters"][i],
                "lower_bound": result["lower_bounds"][i],
                "upper_bound": result["upper_bounds"][i],
                "boundary": (
                    "lower" if active == -1
                    else "upper" if active == 1
                    else "none"
                ),
                "fit_success": result["success"],
                "optimality": result["optimality"]
            })

phi_diagnostics = pd.DataFrame(
    diagnostic_rows
)

phi_diagnostics.to_csv(
    RESULTS / "phi_parameter_diagnostics.csv",
    index=False
)

print("PHI FITTING PARAMETER DIAGNOSTICS")
print("=" * 80)

print(
    phi_diagnostics.round(7)
    .to_string(index=False)
)

print("\nPARAMETERS REACHING BOUNDARIES")

print(
    phi_diagnostics.loc[
        phi_diagnostics["boundary"] != "none"
    ].to_string(index=False)
)
