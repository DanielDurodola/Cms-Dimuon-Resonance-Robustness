# Cross-Resonance Robustness and Selection-Induced Spectral Distortions in Dimuon Reconstruction Using CMS Open Data

**Uzoeshi Chibueze & Durodola Daniel** — Department of Physics, University of Lagos, Nigeria.

Research preprint, December 2026. Not an official CMS analysis or peer-reviewed publication.

## Findings
From 1,091,587 certified events we reconstructed 1,565,793 dimuon candidates. A frozen common medium-ID selection with ΔR ≤ 0.8 improved the J/ψ model-based significance proxy by 37.09% on held-out events; the bootstrap mean improvement was 36.75% (95% percentile interval 21.65–55.54%). The fitted peak displacement was −3.40 MeV (bootstrap interval −6.55 to −0.22 MeV). Alternative selections did not demonstrate an advantage. The φ background-step width reached its lower bound in validation.

## Run locally in VS Code (Windows PowerShell)
Open the extracted repository folder. In its terminal:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/restore_data.py "C:\path\to\CMS_Research_Backup.zip"
.\.venv\Scripts\python.exe scripts/analyze.py
```

We retain the reduced event and reconstructed pair data in a separate research archive. Restore this archive to reproduce our original sample. To reconstruct pairs from restored event data, run `scripts/reconstruct.py` before analysis. Analysis writes results and figures in place; keep a copy of the original outputs. The original notebook is preserved in `notebooks/`. We reproduced the analysis from restored pair data on Windows with Python 3.13.17. All three numerical tests passed (pytest 9.2.0). The principal results agree with our Colab run to numerical precision; fresh remote acquisition and local reconstruction from event data have not yet been independently verified. Exact environment versions are in `data/provenance/research_environment.json`.

## Data provenance
CMS Open Data record [31306](https://opendata.cern.ch/record/31306), 2016 Run G DoubleMuonLowMass PFNanoAOD, 13 TeV; certification [14221](https://opendata.cern.ch/record/14221). Nine successful source files, 13 failed attempts. The acquisition manifest and file index are retained. `scripts/acquire.py` is an optional remote acquisition workflow requiring a compatible XRootD environment (prefer Linux/Colab); rerunning may select a different sample due to network failures. Do not substitute a new sample when reproducing the reported results. Large data files are excluded from Git.

## Layout
- `src/`: numerical reconstruction and fitting functions
- `scripts/`: acquisition, reconstruction, analysis and backup restoration
- `results/`, `figures/`: original experimental outputs
- `notebooks/`: original executed Colab notebook
- `manuscript/`: research preprint in Word and PDF
- `docs/`: limitations and reproducibility notes

## Interpretation
Signal yields and S/sqrt(S+B) are model-dependent proxies, not true purity, detector efficiency or discovery significance. Pair correlations are addressed with event-level resampling within each window. The ρ/ω feature is not a resolved measurement of either particle. The φ validation fits are provisional. Momentum injections are numerical sensitivity tests, not detector calibration. See manuscript for details.

## License
Proposed MIT license for original code only, subject to both authors' approval. CMS data and third-party materials retain their original terms. Cite the CMS record as well as this work.

## Research transparency
We used ChatGPT to assist with code development, debugging, documentation and manuscript drafting. We ran the experimental workflows in Colab and on Windows. Both authors should review the code, interpretations and manuscript before public release and remain responsible for the submitted work.
