"""Phase-3 per-cell statistical significance of condition vs baseline.

For each (condition, benchmark, data, instr) cell this writes one row of
significance.tsv with two groups of columns.

Paired columns (per-example outcomes; the paper-grade ones)
-----------------------------------------------------------

The condition and the baseline answer the same test items, so the tests
below compare them item by item. Per-example outcomes are recomputed from
the per-row ``_results_template*.json`` files with the refined extractor
(reparse_results.py), and every run is checked against the accuracy in
vs_baseline_cells.tsv before it is used.

  paired_delta_pp      : accuracy delta in percentage points. Each item's
                         difference is averaged over the cell's (seed,
                         template) runs, each run paired with the baseline
                         run of the same template; the delta is the mean
                         over items.
  paired_ci_lo_pp /    : 95% percentile interval from a paired bootstrap
  paired_ci_hi_pp        over items. An item is resampled together with all
                         of its seed and template outcomes, so runs of the
                         same item are never treated as independent.
  paired_boot_p        : two-sided bootstrap p-value for a zero delta.
  paired_p_holm        : paired_boot_p after Holm's correction within the
                         cell's benchmark x instruction-language family.
  paired_p_bh          : paired_boot_p after the Benjamini-Hochberg
                         correction across every cell in the table.
  sig_holm_paired /    : ``*`` where the adjusted p-value is below 0.05.
  sig_bh_paired
  cohens_h             : effect size for the two pooled accuracies,
                         2*asin(sqrt(cond)) - 2*asin(sqrt(baseline)).
  mcnemar_*            : exact McNemar test for each (seed, template) run,
                         as a check that does not depend on the resampling:
                         the number of runs, the discordant items summed
                         over runs (condition-only correct, baseline-only
                         correct), the smallest and largest per-run p-value,
                         and the number of runs significant at 0.05 in the
                         direction of the cell delta. The per-run rows are
                         in significance_paired_runs.tsv.
  per_seed_delta_pp    : the paired delta of each seed, ``seed=value`` pairs.
  seed_signs_agree     : ``yes`` when every seed's delta has the same sign,
                         ``no`` otherwise, ``one-seed`` for a single seed.
  evidence_label       : ``preliminary`` for a cell with one seed,
                         ``replicated`` otherwise.
  provisional          : ``no``, or the seeds of the cell whose session
                         matches a ``--provisional`` pattern (same meaning
                         as in cross-seed-variance.tsv).
  xnli_*               : XNLI cells only. XNLI gold is balanced over three
                         labels, so an answer that ignores the item scores
                         parsed_share / 3, where parsed_share is the share
                         of rows the extractor resolves. edge = accuracy -
                         parsed_share / 3 (analysis/phase-3/xnli-label-bias.md)
                         is what is left. The columns give the parsed share
                         and the edge of both arms, the part of the delta
                         that is parse rate (xnli_parse_term_pp, the change
                         in parsed_share / 3) and the part that is edge
                         (xnli_edge_delta_pp, with its own paired interval
                         and p-value). The two parts sum to paired_delta_pp.
                         An XNLI delta that is significant while its edge
                         interval includes zero is a change in how often
                         the model emits a label, not in how well it tells
                         the labels apart.

Which column supports a paper-grade claim: ``paired_delta_pp`` with its
interval, significant under ``sig_holm_paired``, on a cell whose
``evidence_label`` is ``replicated``, whose ``provisional`` is ``no`` and
whose ``seed_signs_agree`` is ``yes``. ``sig_bh_paired`` is the more lenient
table-wide reading. A ``preliminary`` or provisional cell can be reported,
but not as a final result.

What the interval does and does not cover: it measures uncertainty from the
finite set of test items, given the seeds that were trained. It is not an
interval over fine-tuning seeds. Two or three seeds cannot support one, so
seed-to-seed variation is shown by ``per_seed_delta_pp`` and
``seed_signs_agree`` (and by cross-seed-variance.tsv).

Per-cell columns (kept for existing readers; directional evidence only)
-----------------------------------------------------------------------

These three tests work from per-cell accuracies, not per-example outcomes.

  one_sample_p : One-sample t-test of the condition's per-seed accuracies
                 against baseline_mean as a fixed null. Multi-seed
                 conditions only (empty for a single seed).

  welch_p      : Welch's two-sample t-test on (seed, template) observations:
                 the condition's observations against the baseline's two
                 (1 seed x 2 templates). Low power on few observations.

  prop_z_p     : Binomial proportion z-test pooled across seeds x
                 templates, with n = items x seeds x templates. It is
                 wrong in two directions at once: it ignores that the two
                 arms score the same items (which costs power), and it
                 counts every run of an item as a new item (which
                 overstates n). The paired columns above replace it for
                 any claim.

The TSV also includes seed_sigma_pp (std across seeds, with templates
averaged within each seed).

Output: significance.tsv and significance_paired_runs.tsv at
        PHASE3_ANALYSIS_TABLES_DIR (default /tmp/phase3_analysis_output/),
        picked up by upload_analysis_tables.py for the standard HF upload.

Input: phase3/analysis/refined-tables/vs_baseline_cells.tsv on HF (the
       canonical per-cell delta TSV, regenerated by build_vs_baseline.py),
       or the copy under PHASE3_TABLES_DIR when that is set; and the
       per-row results files of every session that table lists, from HF
       (about 1.9 GB, cached by huggingface_hub) or from a local directory
       laid out like ``phase3/conditions`` (``--results-root`` or
       PHASE3_RESULTS_ROOT). A session or cell the table lists and the
       results do not carry is an error, never a dropped row.

Reproducibility: the bootstrap is seeded per cell (``--boot-seed`` and the
cell's own key), so a cell's interval does not depend on which other cells
are in the table. Bootstrap columns are stable for a given numpy version;
another version may move the last digit.

scipy is needed only for the two t-tests and is imported when they run.

Usage:
    python expedition-tiny-aya/evaluation/scripts/build_significance.py

    # Mark the later-batch sessions provisional (same patterns as
    # refresh_seed_results.py and build_cross_seed_variance.py):
    python build_significance.py \
        --provisional '*-20k/seed123' 'condition-3-*/seed123' 'condition-5-*/seed123'

    # Override the output directory:
    PHASE3_ANALYSIS_TABLES_DIR=/some/path python build_significance.py

    # Score a local rebuild instead of HF main:
    PHASE3_TABLES_DIR=/tmp/phase3_refresh/tables python build_significance.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from refresh_seed_results import is_provisional, session_paths
from reparse_results import _load_extractors

HF_REPO_ID = "legesher/language-decoded-experiments"
HF_REPO_TYPE = "dataset"
HF_CONDITIONS_ROOT = "phase3/conditions"
HF_VS_BASELINE_CELLS = "phase3/analysis/refined-tables/vs_baseline_cells.tsv"

OUT_DIR = Path(os.environ.get("PHASE3_ANALYSIS_TABLES_DIR",
                              "/tmp/phase3_analysis_output"))
OUT_NAME = "significance.tsv"
RUNS_NAME = "significance_paired_runs.tsv"

# Per-benchmark item counts (constant per cell across all conditions): the
# number of rows in each cell of the per-row results files. XNLI is the
# full 5,010-item test split. A results cell with a different count is
# refused, so this table cannot drift from the data it describes.
N_EXAMPLES = {"sib200": 204, "xnli": 5010, "csqa": 1000, "belebele": 900}

BENCH_ORDER = ["sib200", "xnli", "csqa", "belebele"]

BASELINE = "baseline"
BASELINE_SEED = "none"

# The input fields that identify an item, per benchmark. Results rows carry
# no item id, so two runs are joined by position and the join is verified
# on these fields plus the gold label, compared as exact strings.
ITEM_ID_FIELDS = {
    "xnli": ("premise", "hypothesis"),
    "sib200": ("text",),
    "csqa": ("stem",),
    "belebele": ("passage", "question"),
}

ALPHA = 0.05
N_BOOT = 100_000
BOOT_SEED = 20261130

# vs_baseline_cells.tsv carries accuracies at four decimals.
ACC_TOLERANCE = 5e-5 + 1e-9
# delta_pp is computed from those rounded accuracies, the paired delta from
# the per-example rows; both are then rounded to two decimals.
DELTA_TOLERANCE_PP = 0.025

CELL_KEYS = ["condition", "benchmark", "data", "instr"]
PAIRED_COLUMNS = [
    "paired_n_items",
    "paired_delta_pp",
    "paired_ci_lo_pp",
    "paired_ci_hi_pp",
    "paired_boot_p",
    "paired_p_holm",
    "paired_p_bh",
    "sig_holm_paired",
    "sig_bh_paired",
    "cohens_h",
    "mcnemar_n_runs",
    "mcnemar_cond_only",
    "mcnemar_base_only",
    "mcnemar_p_min",
    "mcnemar_p_max",
    "mcnemar_n_sig_05",
    "per_seed_delta_pp",
    "seed_signs_agree",
    "evidence_label",
    "provisional",
]
XNLI_COLUMNS = [
    "xnli_parsed_share_base",
    "xnli_parsed_share_cond",
    "xnli_parse_term_pp",
    "xnli_edge_base",
    "xnli_edge_cond",
    "xnli_edge_delta_pp",
    "xnli_edge_ci_lo_pp",
    "xnli_edge_ci_hi_pp",
    "xnli_edge_boot_p",
]
RUN_COLUMNS = [
    "condition",
    "seed",
    "template",
    "benchmark",
    "data",
    "instr",
    "n_items",
    "baseline_acc",
    "cond_acc",
    "delta_pp",
    "n_cond_only",
    "n_base_only",
    "mcnemar_p",
    "provisional",
]


class ItemJoinError(ValueError):
    """A condition run and the baseline run do not carry the same items."""


def _scipy_stats():
    """scipy.stats, imported on first use: only the two t-tests need it, so
    the module and the paired statistics work without scipy installed."""
    from scipy import stats

    return stats


def load_cells(path: Path | None = None) -> pd.DataFrame:
    """Load vs_baseline_cells.tsv (``path`` if given, else PHASE3_TABLES_DIR
    if set, else HF) and coerce delta columns to float."""
    local_dir = os.environ.get("PHASE3_TABLES_DIR")
    if path is not None:
        cached = Path(path)
        if not cached.exists():
            raise FileNotFoundError(f"{cached} not found")
    elif local_dir:
        cached = Path(local_dir) / "vs_baseline_cells.tsv"
        if not cached.exists():
            raise FileNotFoundError(f"vs_baseline_cells.tsv not found under {local_dir}")
    else:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            filename=HF_VS_BASELINE_CELLS,
        )
    df = pd.read_csv(cached, sep="\t", dtype={"seed": str})
    for c in ("delta_orig", "delta_rep"):
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].str.replace("+", "", regex=False).astype(float)
    return df


def compute_row(cond: str, benchmark: str, data: str, instr: str,
                cond_obs: np.ndarray, base_obs: np.ndarray,
                per_seed_vals: np.ndarray, n_per_example: int) -> dict:
    st = _scipy_stats()
    cond_mean = float(cond_obs.mean())
    base_mean = float(base_obs.mean())
    delta = cond_mean - base_mean

    # (1) One-sample t-test on per-seed values vs baseline_mean
    if len(per_seed_vals) >= 2:
        t1, p1 = st.ttest_1samp(per_seed_vals, popmean=base_mean)
        os_df = len(per_seed_vals) - 1
    else:
        t1, p1, os_df = float("nan"), float("nan"), 0

    # (2) Welch's two-sample t-test on (seed, template) observations
    if len(cond_obs) >= 2 and len(base_obs) >= 2:
        t2, p2 = st.ttest_ind(cond_obs, base_obs, equal_var=False)
        s1, s2 = cond_obs.var(ddof=1), base_obs.var(ddof=1)
        n1, n2 = len(cond_obs), len(base_obs)
        if s1 == 0 and s2 == 0:
            welch_df = float("inf")
        else:
            welch_df = ((s1 / n1 + s2 / n2) ** 2 /
                        ((s1 / n1) ** 2 / (n1 - 1) + (s2 / n2) ** 2 / (n2 - 1)))
    else:
        t2, p2, welch_df = float("nan"), float("nan"), float("nan")

    # (3) Binomial proportion z-test pooled across seeds × templates
    #
    # n_correct is derived directly from cond_obs.sum() × n_per_example
    # rather than from (mean × total), which would round-trip through an
    # intermediate division. The two forms are algebraically identical, but
    # the .sum()-then-multiply path skips a float division (cond_obs.sum() /
    # len(cond_obs)) and the subsequent re-multiplication, avoiding FP error
    # that could nudge counts by 1 near threshold p-values. Each entry in
    # cond_obs is already an accuracy proportion (correct / n_per_example
    # for one (seed, template) cell), so cond_obs.sum() × n_per_example
    # gives the integer total successes across all observations.
    n_cond_total = n_per_example * len(cond_obs)
    n_base_total = n_per_example * len(base_obs)
    n_cond_correct = int(round(float(cond_obs.sum()) * n_per_example))
    n_base_correct = int(round(float(base_obs.sum()) * n_per_example))
    p_pool = (n_cond_correct + n_base_correct) / (n_cond_total + n_base_total)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_cond_total + 1 / n_base_total))
    if se > 0:
        z = delta / se
        p_z = 2 * (1 - st.norm.cdf(abs(z)))
    else:
        z, p_z = float("nan"), float("nan")

    seed_sigma = float(per_seed_vals.std(ddof=1)) if len(per_seed_vals) > 1 else float("nan")

    # Missing numeric values are emitted as np.nan (not the empty string)
    # so that pandas keeps the columns float-dtyped. to_csv renders NaN as
    # empty by default, so the TSV display is identical to the old code.
    # Keeping float dtype matters for downstream comparisons (the
    # significance-marker lambdas below) and for re-reading the TSV into
    # pandas without object-dtype surprises.
    def _round_or_nan(x: float, ndigits: int) -> float:
        return round(x, ndigits) if not pd.isna(x) else float("nan")

    return {
        "condition": cond,
        "benchmark": benchmark,
        "data": data,
        "instr": instr,
        "n_seeds": len(per_seed_vals),
        "n_examples_cond": n_cond_total,
        "n_examples_base": n_base_total,
        "baseline_acc": _round_or_nan(base_mean, 4),
        "cond_acc": _round_or_nan(cond_mean, 4),
        "delta_pp": _round_or_nan(delta * 100, 2),
        "seed_sigma_pp": _round_or_nan(seed_sigma * 100, 2),
        "one_sample_t": _round_or_nan(t1, 3),
        "one_sample_df": os_df,
        "one_sample_p": _round_or_nan(p1, 5),
        "welch_t": _round_or_nan(t2, 3),
        "welch_df": _round_or_nan(welch_df, 2),
        "welch_p": _round_or_nan(p2, 5),
        "z_prop": _round_or_nan(z, 3),
        "prop_z_p": _round_or_nan(p_z, 5),
    }


def legacy_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The per-cell-accuracy tests (one-sample t, Welch t, pooled z), one
    row per (condition, benchmark, data, instr), with their two marker
    columns. Needs scipy."""
    rows = []
    for cond in sorted(df.condition.unique()):
        if cond == BASELINE:
            continue
        cond_df = df[df.condition == cond]
        for benchmark in BENCH_ORDER:
            n_ex = N_EXAMPLES[benchmark]
            cond_b = cond_df[cond_df.benchmark == benchmark]
            for instr in cond_b.instr.unique():
                for data in cond_b[cond_b.instr == instr].data.unique():
                    cell = cond_b[(cond_b.data == data) & (cond_b.instr == instr)]
                    if len(cell) == 0:
                        continue
                    cond_obs = cell["cond_rep"].values
                    base_obs = cell.drop_duplicates(subset="template")["baseline_rep"].values
                    per_seed = cell.groupby("seed")["cond_rep"].mean().values
                    rows.append(compute_row(
                        cond, benchmark, data, instr,
                        cond_obs, base_obs, per_seed, n_ex,
                    ))

    out = pd.DataFrame(rows)
    bonferroni_threshold = ALPHA / len(out)
    # Significance markers follow academic-stats convention:
    #   *   p < 0.05   (uncorrected)
    #   **  p < 0.01   (uncorrected)
    #   *** p < Bonferroni-adjusted (family-wise error 0.05; tightest)
    # We compute both columns rather than a single "best marker" column so a
    # reader can choose their preferred correction without reverse-engineering
    # the p-value back out of the marker. NaN p-values (no test possible)
    # render to an empty marker via pd.notna; comparing NaN < threshold
    # returns False which would also work, but pd.notna is explicit.
    out["sig_uncorrected_prop_z"] = out["prop_z_p"].apply(
        lambda p: "**" if pd.notna(p) and p < 0.01
        else ("*" if pd.notna(p) and p < 0.05 else "")
    )
    out["sig_bonferroni_prop_z"] = out["prop_z_p"].apply(
        lambda p: "***" if pd.notna(p) and p < bonferroni_threshold else ""
    )
    return out


# ─── Paired statistics on per-example outcomes ───────────────────────────────


def mcnemar_exact(n_cond_only: int, n_base_only: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts: the
    items only the condition answers correctly and the items only the
    baseline does. Under the null each discordant item is a fair coin, so
    the p-value is the exact binomial tail, computed in integers."""
    n = n_cond_only + n_base_only
    k = min(n_cond_only, n_base_only)
    if n == 0 or n_cond_only == n_base_only:
        return 1.0
    term, tail = 1, 0
    for i in range(k + 1):
        tail += term
        term = term * (n - i) // (i + 1)
    return min(1.0, 2 * tail / 2**n)


def cohens_h(p_cond: float, p_base: float) -> float:
    """Cohen's h for two proportions; positive when the condition is higher."""
    return 2 * math.asin(math.sqrt(p_cond)) - 2 * math.asin(math.sqrt(p_base))


def _finite_p(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    if np.isnan(p).any():
        raise ValueError("missing p-value: every cell must carry a paired p-value before correction")
    return p


def holm_adjust(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, in the order given. Controls the
    chance of any false positive in the family."""
    p = _finite_p(pvals)
    m = len(p)
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(stepped, 1.0)
    return out


def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values, in the order given.
    Controls the expected share of false positives among the cells flagged."""
    p = _finite_p(pvals)
    m = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / (np.arange(m) + 1)
    stepped = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(stepped, 1.0)
    return out


def paired_bootstrap(
    diffs: np.ndarray, n_boot: int, rng: np.random.Generator, alpha: float = ALPHA
) -> tuple[float, float, float]:
    """Percentile interval and two-sided p-value for the mean of per-item
    paired differences, resampling items with replacement.

    ``diffs`` holds one value per item: the condition-minus-baseline
    difference averaged over that item's (seed, template) runs. Resampling
    the value resamples the item with all of its runs.

    The differences take few distinct values, so drawing ``len(diffs)``
    items with replacement is the same as drawing the count of each
    distinct value from a multinomial. That is what is done here; it gives
    the distribution of direct index resampling without building an
    ``n_boot x n_items`` index array.

    The p-value is twice the smaller tail share of resampled means at or
    beyond zero, with the usual +1 so it is never exactly zero. Its floor
    is 2 / (n_boot + 1)."""
    values, counts = np.unique(np.asarray(diffs, dtype=float), return_counts=True)
    n = int(counts.sum())
    draws = rng.multinomial(n, counts / n, size=n_boot)
    means = draws @ values / n
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    tail = min(int(np.count_nonzero(means <= 0)), int(np.count_nonzero(means >= 0)))
    p = min(1.0, 2 * (tail + 1) / (n_boot + 1))
    return float(lo), float(hi), float(p)


def cell_rng(boot_seed: int, *cell: str) -> np.random.Generator:
    """A generator seeded by the bootstrap seed and the cell's own key, so a
    cell's interval is the same whatever other cells are in the table."""
    return np.random.default_rng([boot_seed, zlib.crc32("|".join(cell).encode("utf-8"))])


def add_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """Add the multiple-comparison columns for ``paired_boot_p``: Holm
    within each benchmark x instruction-language family, Benjamini-Hochberg
    across every row, and a ``*`` marker where each is below 0.05."""
    out = df.copy()
    out["paired_p_holm"] = np.nan
    for _, idx in out.groupby(["benchmark", "instr"], sort=False).groups.items():
        out.loc[idx, "paired_p_holm"] = _sig6(holm_adjust(out.loc[idx, "paired_boot_p"]))
    out["paired_p_bh"] = _sig6(bh_adjust(out["paired_boot_p"]))
    out["sig_holm_paired"] = np.where(out["paired_p_holm"] < ALPHA, "*", "")
    out["sig_bh_paired"] = np.where(out["paired_p_bh"] < ALPHA, "*", "")
    return out


def _sig6(values) -> np.ndarray:
    """Round to six significant digits (removes float noise from products)."""
    return np.array([float(f"{v:.6g}") for v in values])


def _sig4(x: float) -> float:
    return float(f"{x:.4g}")


def _nz(x: float) -> float:
    """Normalise negative zero."""
    return 0.0 if x == 0 else x


def _seed_sort_key(seed: str) -> tuple[int, int | str]:
    return (0, int(seed)) if seed.isdigit() else (1, seed)


# ─── Per-example outcomes ────────────────────────────────────────────────────


def results_remote_path(cond: str, seed: str, template: int) -> str:
    """Path of one session's per-row results file on the Hub."""
    suffix = f"_results_template{template}.json"
    for path in session_paths(cond, seed)["results"]:
        if path.endswith(suffix):
            return path
    raise ValueError(f"{cond}/seed{seed}: no results file is defined for template {template}")


def fetch_results(remote: str, results_root: Path | None) -> Path:
    """Local path of a results file: under ``results_root`` (laid out like
    ``phase3/conditions``) when given, else downloaded from the Hub."""
    if results_root is not None:
        local = Path(results_root).joinpath(*remote.split("/")[len(HF_CONDITIONS_ROOT.split("/")):])
        if not local.exists():
            raise FileNotFoundError(f"per-example results not found: {local}")
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_REPO_ID, repo_type=HF_REPO_TYPE, filename=remote))


def load_session_cells(path: Path) -> dict[str, list[dict]]:
    """The per-row lists of one results file, keyed by cell."""
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if isinstance(v, list)}


def item_keys(items: list[dict], benchmark: str) -> list[tuple]:
    """What identifies each row's item: its input fields and gold label."""
    fields = ITEM_ID_FIELDS[benchmark]
    return [tuple(row[f] for f in fields) + (row["gold"],) for row in items]


def refined_outcomes(items: list[dict], benchmark: str, extractors: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-row (correct, parsed) under the refined extractor: the same
    scoring as reparse_results.reparse_file, kept per row. ``parsed`` is
    true where the extractor resolves an answer at all."""
    extract = extractors[benchmark]
    preds = [extract(row["raw_output"]) for row in items]
    parsed = np.fromiter((p is not None for p in preds), dtype=bool, count=len(items))
    correct = np.fromiter(
        (p is not None and p == row["gold"] for p, row in zip(preds, items)), dtype=bool, count=len(items)
    )
    return correct, parsed


def check_item_join(keys: list[tuple], ref_keys: list[tuple], what: str, ref_what: str) -> None:
    """Raise unless the two runs carry the same items in the same order."""
    if len(keys) != len(ref_keys):
        raise ItemJoinError(f"{what}: {len(keys)} items, but {ref_what} has {len(ref_keys)}")
    if keys == ref_keys:
        return
    row = next(i for i, (a, b) in enumerate(zip(keys, ref_keys)) if a != b)
    raise ItemJoinError(
        f"{what}: row {row} is not the item {ref_what} has at row {row} (its inputs or its gold label differ)"
    )


def _template_number(value) -> int:
    return int(str(value).removeprefix("template"))


def _cell_key(template: int, benchmark: str, data: str, instr: str) -> str:
    return f"template{template}_{benchmark}_data={data}_instr={instr}"


def _load_run(
    session: str,
    loaded: dict[str, list[dict]],
    template: int,
    benchmark: str,
    data: str,
    instr: str,
    expected_acc: float,
    n_examples: dict | None,
    extractors: dict,
) -> tuple[list[tuple], np.ndarray, np.ndarray]:
    """One (session, cell): its item keys and per-row outcomes, after
    checking the cell exists, has the benchmark's item count, and reproduces
    the accuracy vs_baseline_cells.tsv carries for it."""
    key = _cell_key(template, benchmark, data, instr)
    items = loaded.get(key)
    if items is None:
        raise ItemJoinError(f"{session} has no {key}, which vs_baseline_cells.tsv lists")
    if n_examples is not None and len(items) != n_examples[benchmark]:
        raise ValueError(
            f"{session} {key}: {len(items)} items, but {benchmark} has {n_examples[benchmark]} per cell"
        )
    keys = item_keys(items, benchmark)
    if benchmark == "xnli":
        golds = [k[-1] for k in keys]
        if len({golds.count(g) for g in set(golds)}) != 1 or len(set(golds)) != 3:
            raise ValueError(
                f"{session} {key}: xnli gold labels are not balanced over three labels, which the edge "
                "(accuracy - parsed share / 3) assumes"
            )
    correct, parsed = refined_outcomes(items, benchmark, extractors)
    acc = float(correct.mean())
    if abs(acc - expected_acc) > ACC_TOLERANCE:
        raise ValueError(
            f"{session} {key}: refined accuracy recomputed from the per-example rows is {acc:.4f}, "
            f"but vs_baseline_cells.tsv has {expected_acc:.4f}"
        )
    return keys, correct, parsed


def build_paired(
    cells: pd.DataFrame,
    results_root: Path | None = None,
    *,
    n_examples: dict | None = N_EXAMPLES,
    provisional=(),
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired statistics for every cell of ``cells`` (the rows of
    vs_baseline_cells.tsv).

    Returns ``(cell_table, run_table)``: one row per (condition, benchmark,
    data, instr) with CELL_KEYS + PAIRED_COLUMNS + XNLI_COLUMNS, and one row
    per (condition, seed, template, cell) with RUN_COLUMNS.

    Per-row results are read from ``results_root`` or the Hub. Anything the
    cells table lists that the results do not carry, or carry differently
    (a missing file or cell, another item count, different items, another
    accuracy), raises. ``n_examples=None`` skips the item-count check."""
    extractors = _load_extractors()
    patterns = set(provisional)
    df = cells[cells.condition != BASELINE].copy()
    df["seed"] = df["seed"].astype(str)
    df["template"] = df["template"].map(_template_number)

    # Baseline: one run per template, shared by every condition.
    base_session = f"{BASELINE}/seed{BASELINE_SEED}"
    base: dict[tuple, tuple] = {}
    for template, sub in df.groupby("template", sort=True):
        loaded = load_session_cells(
            fetch_results(results_remote_path(BASELINE, BASELINE_SEED, template), results_root)
        )
        for r in sub.drop_duplicates(["benchmark", "data", "instr"]).itertuples(index=False):
            base[(template, r.benchmark, r.data, r.instr)] = _load_run(
                base_session, loaded, template, r.benchmark, r.data, r.instr,
                float(r.baseline_rep), n_examples, extractors,
            )  # fmt: skip
    # An item's outcomes are averaged across templates, so the templates
    # must carry the same items in the same order.
    first_template: dict[tuple, int] = {}
    for (template, *cell), (keys, _, _) in sorted(base.items()):
        ref = first_template.setdefault(tuple(cell), template)
        if template != ref:
            check_item_join(
                keys, base[(ref, *cell)][0],
                f"{base_session} {_cell_key(template, *cell)}", f"template{ref}",
            )  # fmt: skip

    # Condition runs, joined to the baseline run of the same template.
    runs: dict[tuple, list[tuple]] = {}
    for (cond, seed, template), sub in df.groupby(["condition", "seed", "template"], sort=True):
        session = f"{cond}/seed{seed}"
        loaded = load_session_cells(fetch_results(results_remote_path(cond, seed, template), results_root))
        for r in sub.itertuples(index=False):
            keys, correct, parsed = _load_run(
                session, loaded, template, r.benchmark, r.data, r.instr,
                float(r.cond_rep), n_examples, extractors,
            )  # fmt: skip
            base_keys, base_correct, base_parsed = base[(template, r.benchmark, r.data, r.instr)]
            check_item_join(
                keys, base_keys, f"{session} {_cell_key(template, r.benchmark, r.data, r.instr)}", base_session
            )
            runs.setdefault((cond, r.benchmark, r.data, r.instr), []).append(
                (seed, template, correct, parsed, base_correct, base_parsed)
            )

    cell_rows, run_rows = [], []
    for (cond, benchmark, data, instr), cell_runs in sorted(runs.items()):
        cell_rows.append(
            _paired_cell(cond, benchmark, data, instr, cell_runs, patterns, n_boot, boot_seed, run_rows)
        )
    cell_table = add_corrections(pd.DataFrame(cell_rows))[CELL_KEYS + PAIRED_COLUMNS + XNLI_COLUMNS]
    return cell_table, pd.DataFrame(run_rows, columns=RUN_COLUMNS)


def _paired_cell(
    cond: str,
    benchmark: str,
    data: str,
    instr: str,
    cell_runs: list[tuple],
    patterns: set[str],
    n_boot: int,
    boot_seed: int,
    run_rows: list[dict],
) -> dict:
    """Paired statistics for one cell from its (seed, template) runs; the
    per-run McNemar rows are appended to ``run_rows``."""
    where = f"{cond} {benchmark} data={data} instr={instr}"
    seeds = sorted({r[0] for r in cell_runs}, key=_seed_sort_key)
    templates_of = {s: sorted(r[1] for r in cell_runs if r[0] == s) for s in seeds}
    for s in seeds[1:]:
        if templates_of[s] != templates_of[seeds[0]]:
            raise ValueError(
                f"{where}: seed {s} has templates {templates_of[s]}, seed {seeds[0]} has "
                f"{templates_of[seeds[0]]}; the paired difference needs the same templates for every seed"
            )
    cell_runs = sorted(cell_runs, key=lambda r: (_seed_sort_key(r[0]), r[1]))
    n_runs = len(cell_runs)
    n_items = len(cell_runs[0][2])

    # Integer sums over runs keep the per-item differences exact: the
    # accuracy difference in units of 1/n_runs, the edge difference
    # (3 * correct - parsed) in units of 1/(3 * n_runs).
    acc_sum = np.zeros(n_items, dtype=np.int64)
    edge_sum = np.zeros(n_items, dtype=np.int64)
    per_seed: dict[str, list[float]] = {s: [] for s in seeds}
    cond_accs, base_accs, cond_parsed, base_parsed_shares, run_ps = [], [], [], [], []
    n_cond_only_total = n_base_only_total = 0
    run_stats = []
    for seed, template, correct, parsed, base_correct, base_parsed in cell_runs:
        c, b = correct.astype(np.int64), base_correct.astype(np.int64)
        acc_sum += c - b
        edge_sum += (3 * c - parsed.astype(np.int64)) - (3 * b - base_parsed.astype(np.int64))
        n_cond_only = int(np.count_nonzero(correct & ~base_correct))
        n_base_only = int(np.count_nonzero(~correct & base_correct))
        p_run = mcnemar_exact(n_cond_only, n_base_only)
        cond_acc, base_acc = float(correct.mean()), float(base_correct.mean())
        per_seed[seed].append(cond_acc - base_acc)
        cond_accs.append(cond_acc)
        base_accs.append(base_acc)
        cond_parsed.append(float(parsed.mean()))
        base_parsed_shares.append(float(base_parsed.mean()))
        run_ps.append(p_run)
        n_cond_only_total += n_cond_only
        n_base_only_total += n_base_only
        run_stats.append((seed, template, base_acc, cond_acc, n_cond_only, n_base_only, p_run))

    diffs = acc_sum / n_runs
    delta = float(diffs.mean())
    lo, hi, p_boot = paired_bootstrap(diffs, n_boot, cell_rng(boot_seed, cond, benchmark, data, instr))
    cond_acc, base_acc = float(np.mean(cond_accs)), float(np.mean(base_accs))
    seed_delta = {s: float(np.mean(v)) for s, v in per_seed.items()}
    if len(seeds) == 1:
        signs_agree = "one-seed"
    elif all(v > 0 for v in seed_delta.values()) or all(v < 0 for v in seed_delta.values()):
        signs_agree = "yes"
    else:
        signs_agree = "no"
    prov = [s for s in seeds if is_provisional(cond, s, patterns)]
    direction = np.sign(delta)
    n_sig = sum(
        1
        for (_, _, _, _, n_c, n_b, p_run) in run_stats
        if p_run < ALPHA and direction != 0 and np.sign(n_c - n_b) == direction
    )
    for seed, template, b_acc, c_acc, n_c, n_b, p_run in run_stats:
        run_rows.append(
            {
                "condition": cond,
                "seed": seed,
                "template": template,
                "benchmark": benchmark,
                "data": data,
                "instr": instr,
                "n_items": n_items,
                "baseline_acc": round(b_acc, 4),
                "cond_acc": round(c_acc, 4),
                "delta_pp": _nz(round((c_acc - b_acc) * 100, 2)),
                "n_cond_only": n_c,
                "n_base_only": n_b,
                "mcnemar_p": _sig4(p_run),
                "provisional": "yes" if seed in prov else "no",
            }
        )

    row = {
        "condition": cond,
        "benchmark": benchmark,
        "data": data,
        "instr": instr,
        "paired_n_items": n_items,
        "paired_delta_pp": _nz(round(delta * 100, 2)),
        "paired_ci_lo_pp": _nz(round(lo * 100, 2)),
        "paired_ci_hi_pp": _nz(round(hi * 100, 2)),
        "paired_boot_p": _sig4(p_boot),
        "cohens_h": _nz(round(cohens_h(cond_acc, base_acc), 4)),
        "mcnemar_n_runs": n_runs,
        "mcnemar_cond_only": n_cond_only_total,
        "mcnemar_base_only": n_base_only_total,
        "mcnemar_p_min": _sig4(min(run_ps)),
        "mcnemar_p_max": _sig4(max(run_ps)),
        "mcnemar_n_sig_05": n_sig,
        "per_seed_delta_pp": ";".join(f"{s}={_nz(round(v * 100, 2)):+.2f}" for s, v in seed_delta.items()),
        "seed_signs_agree": signs_agree,
        "evidence_label": "preliminary" if len(seeds) == 1 else "replicated",
        "provisional": ",".join(prov) if prov else "no",
        **{c: np.nan for c in XNLI_COLUMNS},
    }
    if benchmark == "xnli":
        # edge = accuracy - parsed_share / 3 (analysis/phase-3/xnli-label-bias.md):
        # with balanced gold, an answer that ignores the item scores
        # parsed_share / 3, so the accuracy delta splits into a parse-rate
        # term and an edge term. The edge delta gets its own paired interval.
        share_c, share_b = float(np.mean(cond_parsed)), float(np.mean(base_parsed_shares))
        edge_diffs = edge_sum / (3 * n_runs)
        e_lo, e_hi, e_p = paired_bootstrap(
            edge_diffs, n_boot, cell_rng(boot_seed, cond, benchmark, data, instr, "edge")
        )
        row.update(
            xnli_parsed_share_base=round(share_b, 4),
            xnli_parsed_share_cond=round(share_c, 4),
            xnli_parse_term_pp=_nz(round((share_c - share_b) / 3 * 100, 2)),
            xnli_edge_base=_nz(round(base_acc - share_b / 3, 4)),
            xnli_edge_cond=_nz(round(cond_acc - share_c / 3, 4)),
            xnli_edge_delta_pp=_nz(round(float(edge_diffs.mean()) * 100, 2)),
            xnli_edge_ci_lo_pp=_nz(round(e_lo * 100, 2)),
            xnli_edge_ci_hi_pp=_nz(round(e_hi * 100, 2)),
            xnli_edge_boot_p=_sig4(e_p),
        )
    return row


def build_table(
    cells: pd.DataFrame,
    results_root: Path | None = None,
    *,
    provisional=(),
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """significance.tsv and significance_paired_runs.tsv as data frames:
    the per-cell-accuracy columns followed by the paired columns."""
    legacy = legacy_rows(cells)
    paired, runs = build_paired(
        cells, results_root, provisional=provisional, n_boot=n_boot, boot_seed=boot_seed
    )
    out = legacy.merge(paired, on=CELL_KEYS, how="left", validate="one_to_one")
    missing = out[out["paired_n_items"].isna()]
    if len(missing) or len(out) != len(paired):
        raise ValueError(
            f"paired statistics cover {len(paired)} cells but the per-cell table has {len(out)}; "
            f"first cell without them: {missing[CELL_KEYS].head(1).to_dict('records')}"
        )
    off = out[(out["paired_delta_pp"] - out["delta_pp"]).abs() > DELTA_TOLERANCE_PP]
    if len(off):
        raise ValueError(
            "paired delta disagrees with delta_pp for "
            f"{off[CELL_KEYS + ['delta_pp', 'paired_delta_pp']].head(3).to_dict('records')}"
        )
    for col in ("paired_n_items", "mcnemar_n_runs", "mcnemar_cond_only", "mcnemar_base_only", "mcnemar_n_sig_05"):
        out[col] = out[col].astype(int)
    return out, runs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cells",
        type=Path,
        default=None,
        help="Local vs_baseline_cells.tsv (default: PHASE3_TABLES_DIR if set, else Hugging Face main).",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(os.environ["PHASE3_RESULTS_ROOT"]) if os.environ.get("PHASE3_RESULTS_ROOT") else None,
        help="Directory laid out like phase3/conditions holding the per-row results files "
        "(default: PHASE3_RESULTS_ROOT if set, else download from Hugging Face).",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--provisional",
        nargs="*",
        default=[],
        metavar="COND/SEED",
        help="Sessions (condition/seedN, shell wildcards allowed) whose results are provisional.",
    )
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="Bootstrap resamples per cell.")
    parser.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    args = parser.parse_args(argv)

    df = load_cells(args.cells)
    out, runs = build_table(
        df, args.results_root, provisional=args.provisional, n_boot=args.n_boot, boot_seed=args.boot_seed
    )
    n_comparisons = len(out)
    bonferroni_threshold = ALPHA / n_comparisons

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file, runs_file = args.out_dir / OUT_NAME, args.out_dir / RUNS_NAME
    out.to_csv(out_file, sep="\t", index=False)
    runs.to_csv(runs_file, sep="\t", index=False)
    print(f"Wrote {out_file}  ({len(out)} cells)")
    print(f"Wrote {runs_file}  ({len(runs)} runs)")
    print(f"Bonferroni threshold (n={n_comparisons}): p < {bonferroni_threshold:.2e}")
    print(f"Paired bootstrap: {args.n_boot} resamples per cell, seed {args.boot_seed}")
    print(f"Provisional patterns: {sorted(args.provisional) or 'none'}")
    print()
    print("Summary by benchmark:")
    summary = out.groupby("benchmark").apply(
        lambda g: pd.Series({
            "n_cells": len(g),
            "n_sig_05_prop_z": (g["prop_z_p"] < 0.05).sum(),
            "n_sig_bonferroni_prop_z": (g["prop_z_p"] < bonferroni_threshold).sum(),
            "n_sig_one_sample_05": (g["one_sample_p"] < 0.05).sum(),
            "n_sig_05_paired": (g["paired_boot_p"] < ALPHA).sum(),
            "n_sig_holm_paired": (g["sig_holm_paired"] == "*").sum(),
            "n_sig_bh_paired": (g["sig_bh_paired"] == "*").sum(),
            "n_preliminary": (g["evidence_label"] == "preliminary").sum(),
            "n_provisional": (g["provisional"] != "no").sum(),
        }),
        include_groups=False,
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
