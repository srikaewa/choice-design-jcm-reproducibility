# Journal of Choice Modelling — reproducibility package

**Manuscript:** *A Multi-Agent AI Framework for Robust Multi-Objective Transportation Choice Experimental Designs*

**Package:** JCM six-objective computational study, release candidate v1 (2026-11-30).

This guide describes the current **SNM-MAS / six-objective** journal study. The repository `README.md` provides an overview and records the requirement for coauthor approval before any public release.

## Contents

- `src/choice_design/`: implementation of the MNL-based objectives, SNM-MAS, benchmark algorithms, and statistical evaluation.
- `config/` and `requirements.txt`: experiment specifications and Python dependencies.
- `scripts/`: experimental runners and table/figure regeneration.
- `tests/`: numerical and regression tests.
- `results_pilot/`: fixed reporting bounds and tuning results.
- `results_snm/`: main comparison for scenarios A and B (evaluation seeds 5000–5023).
- `results_snm_c/`: Swissmetro-calibrated scenario C (evaluation seeds 7000–7023).
- `results_rivals_tuned/`: tuned-baseline validation (evaluation seeds 8000–8023).
- `results_jcm_revision/`: objective-conditioned message-selection, VOT coordinate exchange and five/six-objective comparisons (seeds 9000–9023).
- `results_snm_v1_seeds3000/` and `results_snm_v2_seeds4000/`: preserved earlier algorithm-development results, discussed in Supplementary Material S1.
- `paper_jcm/`: manuscript source, generated figures and tables, and Supplementary Material S1.

The package supplies simulated designs, estimated outcomes, algorithm outputs and scripts, **not** original Swissmetro respondent-level records. Scenario C uses parameter estimates and attribute ranges calibrated from the previously published Swissmetro dataset.

## Inspect and verify the supplied results

From the extracted package root, in a supported Python environment:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider
```

Inspect the CSV summaries and compressed NPZ selected-design/archive files in the `results_*` directories. To regenerate the additional comparison tables and numerical VOT cap diagnostic from the preserved outputs, run:

```bash
python scripts/make_jcm_extension_assets.py
```

This script writes derived tables to `paper_jcm/tables/` and the cap diagnostic to `results_jcm_revision/`. Run it on a **copy** of the package if you wish to compare exact archived files byte-for-byte.

## Full experiment reruns

The simulations require substantially more compute than the unit tests; the supplied run-level outputs allow examination without rerunning every search. Runners may overwrite results in their default output directories, so work on a copy.

- A/B SNM-MAS and comparators: `python scripts/run_snm_experiments.py`.
- Scenario C: `python scripts/run_scenario_c.py`.
- Re-tune baselines: `python scripts/tune_rivals.py` (uses independent tuning seeds 2000–2009).
- Tuned-baseline validation: `python scripts/run_rivals_tuned.py`.
- Additional independent comparisons: `python scripts/run_jcm_extension.py --seed-count 24 --seed-start 9000 --budget 1200`.

The additional-comparison runner uses the frozen tuned MOEA/D configuration from `results_pilot/rivals_tuned.json`. It evaluates three scenarios with five methods each; the default simulation uses five estimation replications per seed. Do not interpret separate independent search runs as identical numerical traces on different compute configurations without checking the stated random-seed, numerical-library and worker settings.

## Research transparency and provenance

Development and tuning blocks are separate from the final evaluation blocks. The earlier experimental outputs are retained rather than replaced. Supplementary Material S1 documents two algorithm changes after preliminary results, the tuned MOEA/D result unfavorable to SNM-MAS, and a corrected **scoring** pass with unchanged search runs.

Historical development code versions are identified in the paper as commits `121366e` and `a544a7a`; this standalone archive includes the reported historical output directories but does **not** embed a full Git history. The associated research manuscript cites the ICMC 2026 **presentation**, not a published proceedings paper.

## Version status and sharing

This repository is released under a fixed GitHub tag, **v1.0.0-jcm-submission**, at `https://github.com/srikaewa/choice-design-jcm-reproducibility`. The GitHub tag identifies the exact public release; a Zenodo archival DOI should be cited only after its registration and verification. The manuscript remains a prepublication submission draft, not an accepted journal article.

The authors approve the original software code under the MIT licence (`LICENSE`). Third-party data and materials retain their own rights. No original Swissmetro respondent-level data are bundled.
