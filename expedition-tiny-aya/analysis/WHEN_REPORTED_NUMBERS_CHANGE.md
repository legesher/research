# When reported numbers change — Phase 3 paper-prep reconciliation

If a Phase 3 SIB-200 (or X-CSQA / XNLI / Belebele / MGSM) number disagrees across two sources, read this first.

## The two extractors

Phase 3 was scored twice:

1. **Inference-time extractor** — frozen inside [`evaluation/scripts/evaluate.ipynb`](../evaluation/scripts/evaluate.ipynb) cell 3, run during each evaluation pass. Strict; doesn't accept native-script answers (e.g., it refused `سائنس` / `科学` / `ciencia` when gold was `science`).
2. **Refined post-hoc extractor** — [`evaluation/scripts/reparse_results.py`](../evaluation/scripts/reparse_results.py), sha256-pinned (`reparse_metadata.extractor_provenance.content_sha256` is embedded in every reparsed summary). Adds native-label / multi-term-hedge / CJK-glued / native-prose tiers; re-scores existing `_results_*.json` files.

Both extractors run over the same model outputs. They differ only in **what counts as a correct answer**. The notebook stays frozen for Phase 3 reproducibility; the refined extractor is the canonical scorer for paper claims. See [`phase-3/phase3-refined-evaluation.md`](phase-3/phase3-refined-evaluation.md) §2–§3 for the recipe and [`phase-3/refined-decision-ledger.md`](phase-3/refined-decision-ledger.md) for what each tier accepts.

## What flipped — sign changes between extractors

Source: [`vs_baseline_by_cond_x_bench.tsv`](https://huggingface.co/datasets/legesher/language-decoded-experiments/resolve/main/phase3/analysis/refined-tables/vs_baseline_by_cond_x_bench.tsv) on Hugging Face, at 37 sessions (December 2026). Five (condition × benchmark) means flip from a gain to a loss against baseline once the extractor is corrected:

| Condition         | Benchmark | Δ (original) | Δ (refined) | Verdict change             |
| ----------------- | --------- | ------------ | ----------- | -------------------------- |
| cond-2-es-5k      | SIB-200   | +0.013       | −0.027      | sign flips                 |
| cond-2-es-20k     | SIB-200   | +0.007       | −0.035      | sign flips                 |
| cond-2-ur-20k     | SIB-200   | +0.131       | −0.027      | sign flips                 |
| cond-2-zh-20k     | SIB-200   | +0.020       | −0.006      | sign flips                 |
| cond-3-zh-5k      | SIB-200   | +0.029       | −0.003      | sign flips                 |

The same five flipped at the 21 sessions of May 2026 (§8.3 of [`phase3-refined-evaluation.md`](phase-3/phase3-refined-evaluation.md), with the values of that date). One XNLI mean also changes sign at a magnitude that is noise: cond-5-ur-5k (+0.003 to −0.001). In May it was cond-5-zh-5k XNLI (−0.016 to +0.003), which no longer changes sign.

The canonical full flip catalogue is [`conclusion_flips.tsv`](https://huggingface.co/datasets/legesher/language-decoded-experiments/resolve/main/phase3/analysis/refined-tables/conclusion_flips.tsv) on Hugging Face: **76 cells flip** out of 2,688 condition-vs-baseline comparisons (2.8%); 70 of those are SIB-200 (55 gain to loss, 15 loss to gain) and 6 are XNLI (all loss to gain, template 2, Chinese instructions); all flipped cells have `instr ≠ en`. At the 21 sessions of May 2026 the catalogue held 48 of 1,536 (43 SIB-200, 5 XNLI); that state is at dataset revision [`05796342a4`](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/05796342a4a885addce9e6cd30a0447e12acb054/phase3/analysis/refined-tables).

## What didn't flip but moved

The most consequential non-flip is **cond-2-ur-5k SIB-200**: +0.205 under the original extractor → **+0.047 under the refined extractor, a 4.4× deflation** that stays positive. Under Urdu instructions, over all four benchmarks, the same condition shows +0.134 → +0.056 (2.4×; `vs_baseline_by_cond_x_instr.tsv`). The headline "Urdu keyword-swap helps SIB-200" survives in sign but loses most of its magnitude. If a paper figure quotes "+0.2" for cond-2-ur-5k SIB-200, that number is wrong post-refinement.

The mechanism: the first extractor's Rule A credited any answer beginning `science/` as science/technology. The two Urdu reserved-word conditions answer `science/health` often under Urdu instructions (185 to 345 answers per session, of 1,632), and the refined extractor reads a two-category answer as no label, so that credit goes away. The baseline gives `science/health` under Urdu instructions in none of its 1,632 answers, so the cond-vs-baseline delta shrinks or flips. The first extractor's second over-credit, `سیاست/تکنالوجی → science/technology`, is a baseline pattern (74 answers) that neither Urdu reserved-word condition produces at any seed; §4 and §8.4 of the writeup attribute the Urdu drop to it, and the correction note at the top of that page says so. The effect is concentrated on SIB-200; XNLI deflations are smaller, and the one XNLI mean that changes sign does so at noise level.

## Authoritative source — which number wins where

| Artefact                                                                                                                                                | What it says                                            | Canonical?                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------- |
| `_summary_reparsed_*.json` on HF (`phase3/conditions/*/seed*/`)                                                                                          | Refined-extractor per-template-seed accuracy + count    | **Yes** — cite for cell-level paper claims              |
| `phase3/analysis/refined-tables/cells.tsv` on HF                                                                                                         | Refined-extractor cross-session pivot                   | **Yes** — cite for paper tables                         |
| `phase3/analysis/refined-tables/conclusion_flips.tsv` on HF                                                                                              | The flip catalogue (76 cells at 37 sessions)            | **Yes**: cite when discussing flipped cells             |
| `_summary_*.json` on HF (no `reparsed`)                                                                                                                  | Inference-time extractor accuracy                       | No — retained for provenance only                       |
| Phase 3 writeup ([`phase-3/phase3-refined-evaluation.md`](phase-3/phase3-refined-evaluation.md))                                                          | Both readings side-by-side with narrative               | Narrative for the 21 sessions of May 2026; its numbers are that state, not HF `main` |
| Anything in this repo dated before 2026-05-19 that quotes Phase 3 SIB-200                                                                                | Probably original-extractor                             | Re-check against `cells.tsv` / `conclusion_flips.tsv`   |
| `analysis/phase-3/cross-seed-variance.tsv` and `cross-seed-variance-by-condition.md` (generated from `vs_baseline_cells.tsv`)                            | Per-seed values, n_seeds, mean/std/min/max per aggregate | **Yes** for seed-count and spread claims; rows marked `provisional` are not final |
| `phase3/analysis/refined-tables/significance.tsv` on HF (`paired_*`, `sig_holm_paired`, `cohens_h`, `xnli_*`)   | Paired per-example tests, intervals, effect sizes       | **Yes** for significance claims; `preliminary` and provisional cells are not final |
| External (slides, Linear, drafts) quoting Phase 3 SIB-200 from `_summary_*.json`                                                                         | Original-extractor numbers — likely wrong post-refinement | Update against refined siblings                        |

## Significance: which column supports a claim

`significance.tsv` (generated by [`evaluation/scripts/build_significance.py`](../evaluation/scripts/build_significance.py)) carries two groups of columns.

- **Paired columns, for claims.** `paired_delta_pp` with `paired_ci_lo_pp` / `paired_ci_hi_pp` is the accuracy delta and its 95% interval from a paired bootstrap over test items; `sig_holm_paired` marks the cells that stay significant after Holm's correction within their benchmark x instruction-language family, and `sig_bh_paired` after Benjamini-Hochberg across the whole table. `cohens_h` is the effect size. The per-run exact McNemar tests are summarised in the `mcnemar_*` columns and listed in `significance_paired_runs.tsv`.
- **Per-cell columns, directional only.** `one_sample_p`, `welch_p` and `prop_z_p` work from per-cell accuracies and are kept for existing readers. Do not cite them for a claim.

Three labels qualify a significant cell. `evidence_label = preliminary` means one seed. `provisional` names seeds evaluated in the later software environment. `seed_signs_agree = no` means the seeds do not all move the same way (a seed at exactly zero counts as not agreeing). A final claim needs a `replicated`, non-provisional cell whose seeds agree. Two more columns show spread the interval does not cover: `template_signs_agree = no` means the two prompt templates moved in opposite directions, and `mcnemar_n_sig_05_against` above zero means at least one run is significant against the pooled delta (every significant run counts as against a delta of exactly zero). Report such a cell with its `per_seed_delta_pp` and `per_template_delta_pp`.

The interval covers the finite test set, given the trained seeds and the two templates. It is not an interval over fine-tuning seeds or prompt wordings, which two or three seeds and two templates cannot support. A significant cell is a statement about these trained adapters on these items; seeds agreeing in sign is weak evidence about the training recipe (two seeds agree by chance half the time). Bounds are rounded to 0.01 pp, so read significance from the p-value or the marker. `paired_delta_pp` can differ from `delta_pp` by 0.01 (0.02 at a rounding boundary), because `delta_pp` is computed from four-decimal accuracies.

For XNLI, read `xnli_parse_term_pp` and `xnli_edge_delta_pp` before citing a delta. They split it into the change in how often the model emits a label at all and the change in edge (accuracy minus a third of the parsed share, defined in [`phase-3/xnli-label-bias.md`](phase-3/xnli-label-bias.md)). Where an XNLI delta is significant and its edge interval includes zero, a change in answer format is shown and a change in inference is not. `xnli_edge_boot_p` is not corrected for multiple comparisons, and the two terms sum to the delta up to rounding.

**XNLI item count corrected (November 2026).** The pooled z-test counted 2,505 items per XNLI cell; the cell has 5,010. `n_examples_cond`, `n_examples_base`, `z_prop`, `prop_z_p` and the two `sig_*_prop_z` markers change on XNLI rows only; every other row of those columns reproduces byte for byte. If a draft quotes a count of significant XNLI cells from the pooled z-test, it is stale; use the paired columns.

## Rule for paper-prep

For any Phase 3 cell-level claim, cite `_summary_reparsed_*.json` (or `cells.tsv`) — not `_summary_*.json`. The inference-time numbers are retained on HF for reproducibility of the notebook scoring, **not** for citation.

If a number you have in a draft was sourced from a `_summary_*.json` file, find the matching `_summary_reparsed_*.json` (same condition / seed / template) and replace it. If the cell appears in `conclusion_flips.tsv`, flag it in the draft as a known flip and re-verify the surrounding claim still holds.

## Pointers

- Refined extractor implementation: [`evaluation/scripts/reparse_results.py`](../evaluation/scripts/reparse_results.py) (sha256-pinned via `_extractor_provenance`)
- Inference-time extractor (frozen): [`evaluation/scripts/evaluate.ipynb`](../evaluation/scripts/evaluate.ipynb) cell 3
- Phase 3 writeup: [`phase-3/phase3-refined-evaluation.md`](phase-3/phase3-refined-evaluation.md)
- Decision ledger (what each tier accepts/rejects): [`phase-3/refined-decision-ledger.md`](phase-3/refined-decision-ledger.md)
- Methodology narrative: [`phase-3/sib200-parser-methodology.md`](phase-3/sib200-parser-methodology.md)
- Conclusion flips (HF): [`conclusion_flips.tsv`](https://huggingface.co/datasets/legesher/language-decoded-experiments/resolve/main/phase3/analysis/refined-tables/conclusion_flips.tsv)
- Cross-session cells pivot (HF): [`cells.tsv`](https://huggingface.co/datasets/legesher/language-decoded-experiments/resolve/main/phase3/analysis/refined-tables/cells.tsv)
- HF dataset card banner: [`legesher/language-decoded-experiments`](https://huggingface.co/datasets/legesher/language-decoded-experiments)

## Seed counts

A condition's seed count is whatever `vs_baseline_cells.tsv` holds, never a fixed list: `build_phase3_tables.py` derives the `$n_s$` column and the header accounting from it, and `build_cross_seed_variance.py` derives `n_seeds`. When a new (condition, seed) session lands, run `evaluation/scripts/refresh_seed_results.py` (see `phase-3/data-refresh-cookbook.md`). The seed-123 sessions of the 20k, cond-3 and cond-5 conditions (October 2026) were evaluated in a later software environment than the May 2026 sessions and are labelled provisional in every generated output until the evaluation drift between the environments has been measured; a provisional number may be prepared for the paper but not presented as final. The seed-456 sessions of the same conditions (November 2026) also come from a later environment and carry no label in the generated outputs. The dataset card describes both environments and uses no label.

## Pages that are snapshots

The tables on Hugging Face `main` hold every published session (37 since 1 December 2026). These pages were written from an earlier set and keep their numbers; each carries a dated note saying which sessions it covers: [`phase-3/phase3-refined-evaluation.md`](phase-3/phase3-refined-evaluation.md) and [`phase-3/captions.md`](phase-3/captions.md) (21 sessions, May 2026), [`phase-3/correct-via-constant-findings.md`](phase-3/correct-via-constant-findings.md) (21 sessions), [`phase-3/cross-seed-variance.md`](phase-3/cross-seed-variance.md) §1 to §4 (July 2026), [`phase-3/xnli-label-bias.md`](phase-3/xnli-label-bias.md) and [`phase-3/sib200-category-breakdown.md`](phase-3/sib200-category-breakdown.md) (July 2026). Two files under `refined-tables/` on Hugging Face are in the same position: `correct-via-constant-rates.tsv` and `overall_stats.json` were last built from the 21 sessions.

_Last updated: 2026-12-01._
