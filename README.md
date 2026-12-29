# Pricing the Batch Tier

Replication code and derived trace inputs for *"Pricing the Batch Tier: Valley Filling, Peak Shaving, and the 50% Discount in LLM Inference"*.

## Contents

- `code/` — Python scripts (`common.py` and steps `01`–`06`) computing load statistics, pricing calibrations, robustness grids, minute-level deadline simulations, window menus, and Figures 1–4.
- `data/derived/` — Derived per-minute request/token aggregates (`10,080` minutes per service) and `200,000`-request size samples from the public Azure LLM inference traces (May 2024), allowing steps `02`–`06` to run directly without downloading the 1.8 GB raw traces.
- `requirements.txt` — Python dependencies.
- `LICENSE` — MIT License for the code in this repository.

## Data Provenance and Attribution

The analysis uses the third-party **Azure LLM inference trace 2024** (two one-week traces from May 2024: code-assistant service, `16,803,695` requests, May 10–16; conversation service, `27,303,999` requests, May 12–18), released by Microsoft via the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

- **Upstream source repository:** https://github.com/Azure/AzurePublicDataset
- **Raw trace files release:** https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024
  - `AzureLLMInferenceTrace_code_1week.csv` (691,989,454 bytes; SHA-256 `71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f`)
  - `AzureLLMInferenceTrace_conv_1week.csv` (1,135,195,393 bytes; SHA-256 `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`)
- **Upstream license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Required upstream citation:** Stojkovic J, Zhang C, Goiri Í, Torrellas J, Choukse E (2025) DynamoLLM: Designing LLM inference clusters for performance and energy efficiency. *Proc. IEEE Internat. Sympos. High-Performance Comput. Architecture (HPCA)*, 1348–1362. https://doi.org/10.1109/HPCA61900.2025.00102

The raw CSV files are not included in this repository due to file size. The derived files in `data/derived/` (`code_per_minute.csv`, `conv_per_minute.csv`, `code_size_sample.csv`, `conv_size_sample.csv`) are redistributed derivatives of the Azure Public Dataset and remain subject to the upstream [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Table 1 in the paper summarizes public provider pricing documentation and does not enter the numerical scripts.

## Requirements

- Python 3.10+
- Packages listed in `requirements.txt` (`numpy>=2.0`, `scipy>=1.11`, `pandas>=2.2`, `matplotlib>=3.8`)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run from `code/`:

```bash
cd code
python 01_aggregate_traces.py /path/to/raw   # optional: rebuilds data/derived/ from raw Azure CSVs
python 02_load_statistics.py                 # Table 2, Tables EC.1–EC.2, pooling, window set W
python 03_calibration.py                     # Table 3, Tables EC.5–EC.6, Figures 3–4 data, examples
python 04_simulation.py                      # Tables EC.3–EC.4, Figure 2(b) data
python 05_windows_menus.py                   # Table 4, Tables EC.7–EC.8
python 06_figures.py                         # Figures 1–4
```

Generated tables and figures are written to `output/tables/` and `output/figures/` (created automatically at runtime; precomputed outputs are excluded from this repository).

## Exhibit-to-Script Mapping

| Exhibit | Script | Output file(s) |
|---|---|---|
| Table 2 | `code/02_load_statistics.py` | `output/tables/table2_load_statistics.csv` |
| Table 3 | `code/03_calibration.py` | `output/tables/table3_calibrated_discounts.csv` |
| Table 4 | `code/05_windows_menus.py` | `output/tables/table4_window_menu.csv` |
| Figure 1 | `code/06_figures.py` | `output/figures/fig1_load_curves.png` |
| Figure 2 | `code/02_load_statistics.py`, `code/04_simulation.py`, `code/06_figures.py` | `output/figures/fig2_window_feasibility.png` |
| Figure 3 | `code/03_calibration.py`, `code/06_figures.py` | `output/figures/fig3_optimal_discount.png` |
| Figure 4 | `code/03_calibration.py`, `code/06_figures.py` | `output/figures/fig4_discount_map.png` |
| Tables EC.1–EC.2 | `code/02_load_statistics.py` | `tableEC1_pmr_by_work_measure.csv`, `tableEC2_usable_valley_by_window.csv` |
| Tables EC.3–EC.4 | `code/04_simulation.py` | `tableEC3_simulation.csv`, `tableEC4_threshold_experiment.csv`, `sim_runs.csv`, `sim_thresholds.csv` |
| Tables EC.5–EC.6 | `code/03_calibration.py` | `tableEC5_grid_summary.csv`, `tableEC6_flat_discounts.csv`, `tableEC6_by_elasticity.csv`, `grid_robustness_all.csv` |
| Tables EC.7–EC.8 | `code/05_windows_menus.py` | `tableEC7_single_window.csv`, `table4_window_menu.csv` |

## License

- **Code (`code/`):** MIT License (see [LICENSE](LICENSE)).
- **Derived trace datasets (`data/derived/`):** Derived from the third-party [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
