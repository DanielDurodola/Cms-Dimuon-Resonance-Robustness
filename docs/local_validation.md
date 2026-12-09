# Local analysis verification

We ran `scripts/analyze.py` on Windows using restored experimental data and Python 3.13.17. All three tests passed in 1.34 s.

| Quantity | Colab | Windows |
|---|---:|---:|
| Development events | 729899 | 729899 |
| Validation events | 311117 | 311117 |
| Valid bootstrap evaluations | 12000 | 12000 |
| J/ψ response coefficient | 1.029791 | 1.029791 |
| φ response coefficient | 0.911933 | 0.911933 |
| ρ/ω response coefficient | 0.918646 | 0.918645 |
| Maximum closure error (GeV) | 0 | 5.27755e-8 |

The φ step-width boundary and −1% J/ψ mass boundary persist. These checks establish numerical agreement for the restored sample, not independent acquisition or detector validation.
