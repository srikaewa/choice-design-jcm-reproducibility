# Multi-Agent Optimization for Transportation Choice Experimental Designs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Research code and reproducibility materials** for *A Multi-Agent AI Framework for Robust Multi-Objective Transportation Choice Experimental Designs*, prepared for submission to the *Journal of Choice Modelling*.

This repository is a **public, versioned research artifact**, not an announcement of journal acceptance. The computational algorithms use numerical optimization and multinomial-logit simulations; the "multi-agent AI" studied here does not rely on generative language-model outputs for its search evaluations.

## Start here

See **[REPRODUCE_JCM.md](REPRODUCE_JCM.md)** for the Python setup, tests, scenario definitions, seed blocks, reproducibility scripts, and descriptions of the results folders. The source code is under `src/choice_design/` with configurations under `config/` and runners under `scripts/`.

For a quick verification:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider
```

## Research materials

- `results_snm/`: main multi-objective method comparisons for scenarios A and B.
- `results_snm_c/`: Swissmetro-calibrated simulation scenario C.
- `results_rivals_tuned/`: independently validated tuned-rival comparisons; tuned MOEA/D outperforms SNM-MAS in the principal Pareto-front benchmark.
- `results_jcm_revision/`: objective-conditioned message selection, VOT coordinate exchange, and five- versus six-objective comparisons (360 saved search outputs).
- `results_snm_v1_seeds3000/`, `results_snm_v2_seeds4000/`: earlier development runs retained for transparency.
- `results_strengthened/` and `historical_results_snapshot_2026_11_29.json`: historical experiments and provenance record; see `PROVENANCE_AUDIT.md`.
- `paper_jcm/`: manuscript source and prepublication PDF, figures, tables, highlights, and supplementary algorithm-development history.

The manuscript is a **prepublication submission draft** and may differ from the final published article. The ICMC2026 work was presented, not published as conference proceedings.

## Licensing and data

The authors approve release of the **original software code** under the [MIT License](LICENSE). Bibliographic citations, manuscript text, third-party materials, and dataset rights remain governed by their respective rights holders and applicable terms; the MIT licence does not grant rights to redistribute externally sourced respondent-level data.

No original Swissmetro respondent-level dataset is distributed in this repository. Scenario C uses calibrated prior parameters and attribute ranges derived from a previously published dataset; study designs, simulations and evaluation outputs are provided for reproducibility.

The study has multiple experimental phases and historical code versions. For detailed provenance, see [REPRODUCE_JCM.md](REPRODUCE_JCM.md), Supplementary Material S1 under `paper_jcm/supplementary/`, and [PROVENANCE_AUDIT.md](PROVENANCE_AUDIT.md).

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). Cite the associated paper when published and identify the exact software release/tag when reusing the implementation. No journal publication DOI is claimed for this repository at the time of this release.
