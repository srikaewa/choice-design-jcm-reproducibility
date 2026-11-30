"""Submission-source and frozen-results checks; author approvals remain manual."""
from pathlib import Path
import hashlib
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_jcm"
TITLE = "A Multi-Agent AI Framework for Robust Multi-Objective Transportation Choice Experimental Designs"


def test_exact_conference_title_and_abstract_limit():
    tex = (PAPER / "main.tex").read_text()
    match = re.search(r"\\title\{\\large\\bfseries ([^{}]+)\}", tex)
    assert match and match.group(1) == TITLE
    abstract = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", tex)
    assert abstract, "Unclosed or missing abstract"
    words = re.sub(r"\\[A-Za-z]+", " ", abstract.group(1)).split()
    assert len(words) <= 250
    keywords = re.search(r"\\noindent\\textbf\{Keywords:\} ([^\n]+)", tex)
    assert keywords and 1 <= len(keywords.group(1).split(";")) <= 7


def test_conference_presentation_is_cited_without_overlap_table():
    tex = (PAPER / "main.tex").read_text()
    assert r"\citep{charoentham2026icmc}" in tex
    assert "Relation to the conference paper." not in tex
    assert r"\label{tab:overlap}" not in tex
    assert r"\ref{tab:overlap}" not in tex
    assert "Conference paper versus this article." not in tex
    bib = (PAPER / "references.bib").read_text()
    assert "@misc{charoentham2026icmc," in bib
    assert "Presentation at the International Choice Modelling Conference" in bib


def test_highlights_within_journal_limits():
    rows = (PAPER / "highlights.txt").read_text().strip().splitlines()
    assert 3 <= len(rows) <= 5
    assert all(0 < len(row) <= 85 for row in rows)
    assert all(row.startswith("- ") for row in rows), "JCM highlights must be bullets"


def test_jcm_title_page_affiliations_and_public_sanitization():
    tex = (PAPER / "main.tex").read_text()
    assert "\\textsuperscript{a}" in tex
    assert "\\textsuperscript{b}" in tex
    assert "\\textsuperscript{1}" not in tex
    assert "\\textsuperscript{2,*}" not in tex
    assert "CRediT author statement" in tex
    assert not (PAPER / "AUTHOR_APPROVAL_REQUIRED.md").exists(), "Do not publish internal coauthor approval files"
    assert not (ROOT / "PUBLICATION_APPROVAL.md").exists(), "Public release must exclude internal approval records"


def test_citations_and_generated_extension_tables_resolve():
    tex = (PAPER / "main.tex").read_text()
    bib = (PAPER / "references.bib").read_text()
    entries = set(re.findall(r"@\w+\{\s*([^,]+)\s*,", bib))
    cites = re.findall(r"\\cite(?:t|p)?(?:\[[^\]]*\])?\{([^{}]+)\}", tex)
    cited = {key.strip() for block in cites for key in block.split(",")}
    assert cited - entries == set(), f"Missing bibliography entries: {cited-entries}"
    for suffix in ("hv", "vot_precision", "vot_error"):
        assert (PAPER / "tables" / f"jcm_extension_{suffix}.tex").is_file()


def test_new_results_have_full_paired_1200_eval_protocol():
    expected = {"SNM_Specialist", "SNM_Identical", "MOEAD_5", "MOEAD_6", "VOTCE"}
    for tag in "abc":
        results = ROOT / "results_jcm_revision"
        quality = pd.read_csv(results / f"quality_{tag}.csv")
        est = pd.read_csv(results / f"estimation_{tag}.csv")
        assert len(quality) == 24 * 5
        assert quality["method"].unique().size == 5
        assert set(quality.method) == expected
        assert set(quality.seed) == set(range(9000, 9024))
        assert (quality.evaluations == 1200).all()
        assert len(est) == 24 * 5 * 5
        assert est.converged.all()
        assert (est.vot_sign_reversed == 0).all()


def test_historical_results_predate_this_revision():
    """Check preserved July results against the dated November provenance snapshot.

    The original July-14 ledger was stale for 80/175 results. Filesystem mtimes
    change when copies are unpacked, so check recorded original modified_utc
    values and archived content digests rather than copied-file mtimes.
    This does not independently authenticate when July changes occurred.
    """
    from datetime import datetime, timezone

    manifest = json.loads((ROOT / "strengthened_results_manifest.json").read_text())
    original_paths = {r["path"] for r in manifest["files"] if r["path"].startswith("results_strengthened/")}
    assert len(original_paths) == 175

    snapshot = json.loads((ROOT / "historical_results_snapshot_2026_11_29.json").read_text())
    assert snapshot["file_count"] == 175
    assert snapshot["original_ledger_mismatch_count"] == 80
    assert {entry["path"] for entry in snapshot["files"]} == original_paths
    cutoff = datetime(2026, 11, 29, tzinfo=timezone.utc)
    for entry in snapshot["files"]:
        path = ROOT / entry["path"]
        assert path.is_file(), f"Missing historical provenance file: {path}"
        assert datetime.fromisoformat(entry["modified_utc"]) < cutoff, entry["path"]
        assert path.stat().st_size == entry["bytes"], entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
