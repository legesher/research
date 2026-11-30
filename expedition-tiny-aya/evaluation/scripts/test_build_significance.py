"""Unit tests for build_significance.py.

Stdlib unittest; no network. Per-example results files are written to a
temporary directory in the layout of ``phase3/conditions`` on Hugging Face
and read back through the script's own loader, so the UTF-8 read, the item
join and the refined extractor are all the real ones. Item texts use
combining-mark scripts (Devanagari, Sinhala with ZWJ, pointed Hebrew,
vocalised Arabic, Thai, CJK), because an item join that only ever sees
Latin text proves nothing about the inputs the benchmarks carry.

What is pinned:

* the exact McNemar p-value, the paired bootstrap interval, Cohen's h, and
  the Holm and Benjamini-Hochberg adjustments, each against a value worked
  out by hand or by an independent method;
* pairing: the condition and the baseline are compared item by item within
  the same template, and a join that does not line up raises instead of
  dropping rows;
* a single-seed cell is labelled preliminary and gets no seed-variance test;
* the per-benchmark item counts, and that a results file with a different
  count is refused;
* for XNLI, the split of the accuracy delta into a parse-rate term and the
  edge defined in analysis/phase-3/xnli-label-bias.md;
* the existing columns keep their names and order.

The end-to-end cases are parametrized from the eval ladder in
evaluate.ipynb (read through refresh_seed_results.load_eval_matrix), not
from a frozen list of conditions or languages.

The two legacy t-tests call scipy, which the default test install does not
carry. The script imports scipy lazily, and these tests replace it with a
stand-in: what is guarded here is which tests run and what is passed to
them, not scipy's own arithmetic.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_significance as sig  # noqa: E402
import refresh_seed_results as rsr  # noqa: E402
import reparse_results  # noqa: E402

# Answer sets the refined extractor resolves, per benchmark.
GOLDS = {
    "xnli": tuple(reparse_results.XNLI_LABELS),
    "sib200": tuple(reparse_results.SIB200_CATEGORIES),
    "csqa": tuple("ABCDE"),
    "belebele": tuple("ABCD"),
}

# Item texts in combining-mark scripts. The index is appended so every item
# in a cell is distinct.
TEXTS = (
    "विज्ञान की किताब",  # Devanagari
    "ශ්‍රී ලංකා",  # Sinhala with ZWJ
    "שָׁלוֹם עוֹלָם",  # pointed Hebrew
    "العَرَبِيَّةُ",  # vocalised Arabic
    "ภาษาไทยที่นี่",  # Thai
    "科学技术与旅行",  # CJK
)


# A model output none of the four extractors resolves to an answer.
UNPARSED = "???"


def _text(i: int) -> str:
    return f"{TEXTS[i % len(TEXTS)]} {i}"


def make_items(bench: str, correct, template: str = "template1", instr: str = "en") -> list[dict]:
    """One results row per entry of ``correct``; the raw output is the gold
    answer when the entry is true, a different valid answer when it is
    false, and text no extractor resolves when it is None."""
    golds = GOLDS[bench]
    rows = []
    for i, ok in enumerate(correct):
        gold = golds[i % len(golds)]
        wrong = golds[(i + 1) % len(golds)]
        row = {f: f"{f}: {_text(i)}" for f in sig.ITEM_ID_FIELDS[bench]}
        row.update(
            template=template,
            instruction_lang=instr,
            raw_output=UNPARSED if ok is None else (gold if ok else wrong),
            pred=None,
            gold=gold,
            correct=bool(ok),
        )
        rows.append(row)
    return rows


def cell_key(template: int, bench: str, data: str, instr: str) -> str:
    return f"template{template}_{bench}_data={data}_instr={instr}"


class Fixture:
    """Builds results files under a temporary root and the matching
    vs_baseline_cells frame.

    ``outcomes`` maps (condition, seed, template, bench, data, instr) to a
    sequence of per-item booleans. The baseline is condition ``baseline``,
    seed ``none``.
    """

    def __init__(self, root: Path, outcomes: dict[tuple, list[bool]]):
        self.root = root
        self.outcomes = outcomes
        files: dict[tuple, dict] = {}
        for (cond, seed, t, bench, data, instr), correct in outcomes.items():
            body = files.setdefault((cond, seed, t), {"summary": {}, "parse_failure_rates": {}})
            body[cell_key(t, bench, data, instr)] = make_items(bench, correct, f"template{t}", instr)
        self.files = files
        self.write()

    def path(self, cond: str, seed: str, t: int) -> Path:
        return self.root / cond / f"seed{seed}" / f"{cond}_seed{seed}_results_template{t}.json"

    def write(self) -> None:
        for (cond, seed, t), body in self.files.items():
            p = self.path(cond, seed, t)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")

    def cells(self) -> pd.DataFrame:
        """The vs_baseline_cells.tsv rows these outcomes would produce, with
        accuracies rounded to four decimals as the published file is."""
        rows = []
        for (cond, seed, t, bench, data, instr), correct in self.outcomes.items():
            if cond == sig.BASELINE:
                continue
            base = self.outcomes[(sig.BASELINE, sig.BASELINE_SEED, t, bench, data, instr)]
            rows.append(
                {
                    "condition": cond,
                    "seed": seed,
                    "template": t,
                    "benchmark": bench,
                    "data": data,
                    "instr": instr,
                    "baseline_rep": round(sum(map(bool, base)) / len(base), 4),
                    "cond_rep": round(sum(map(bool, correct)) / len(correct), 4),
                }
            )
        return pd.DataFrame(rows)


def paired(fx: Fixture, cells: pd.DataFrame | None = None, **kw):
    kw.setdefault("n_boot", 2000)
    kw.setdefault("n_examples", None)
    return sig.build_paired(fx.cells() if cells is None else cells, results_root=fx.root, **kw)


def one(df: pd.DataFrame, **where) -> pd.Series:
    m = np.ones(len(df), dtype=bool)
    for k, v in where.items():
        m &= (df[k] == v).to_numpy()
    assert m.sum() == 1, f"expected one row for {where}, found {int(m.sum())}"
    return df[m].iloc[0]


def _first(n_true: int, n: int) -> list[bool]:
    return [i < n_true for i in range(n)]


BASE = (sig.BASELINE, sig.BASELINE_SEED)


class TempRoot(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)


# ─── Pure statistics ──────────────────────────────────────────────────────────


class McNemarTests(unittest.TestCase):
    def test_eight_against_two_discordant_items(self):
        # Two-sided exact binomial on 10 discordant items: 2 * (1 + 10 + 45) / 2**10.
        self.assertAlmostEqual(sig.mcnemar_exact(8, 2), 112 / 1024, places=12)

    def test_five_against_none(self):
        self.assertAlmostEqual(sig.mcnemar_exact(5, 0), 2 / 32, places=12)

    def test_is_symmetric_in_the_two_arms(self):
        self.assertEqual(sig.mcnemar_exact(2, 8), sig.mcnemar_exact(8, 2))

    def test_equal_discordant_counts_give_one(self):
        self.assertEqual(sig.mcnemar_exact(7, 7), 1.0)

    def test_no_discordant_items_gives_one(self):
        self.assertEqual(sig.mcnemar_exact(0, 0), 1.0)

    def test_large_counts_stay_finite_and_small(self):
        p = sig.mcnemar_exact(1500, 1000)
        self.assertTrue(0.0 < p < 1e-20, p)


class CohensHTests(unittest.TestCase):
    def test_equal_proportions_give_zero(self):
        self.assertEqual(sig.cohens_h(0.5, 0.5), 0.0)

    def test_sixty_against_fifty_percent(self):
        expected = 2 * math.asin(math.sqrt(0.6)) - 2 * math.asin(math.sqrt(0.5))
        self.assertAlmostEqual(sig.cohens_h(0.6, 0.5), expected, places=12)
        self.assertAlmostEqual(sig.cohens_h(0.6, 0.5), 0.2014, places=4)

    def test_sign_follows_condition_minus_baseline(self):
        self.assertLess(sig.cohens_h(0.4, 0.5), 0)
        self.assertAlmostEqual(sig.cohens_h(1.0, 0.0), math.pi, places=12)


class CorrectionTests(unittest.TestCase):
    def test_holm_adjusts_step_down_and_keeps_input_order(self):
        # Sorted: .01*3, .03*2, .04*1 -> .03, .06, max(.06, .04) = .06
        np.testing.assert_allclose(sig.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_holm_is_capped_at_one_and_never_below_the_raw_p(self):
        raw = [0.5, 0.9, 0.02]
        adj = sig.holm_adjust(raw)
        np.testing.assert_allclose(adj, [1.0, 1.0, 0.06])
        self.assertTrue(all(a >= r for a, r in zip(adj, raw)))

    def test_benjamini_hochberg_adjusts_step_up_and_keeps_input_order(self):
        # Sorted: .01*3/1, .03*3/2, .04*3/3 -> .03, .045, .04; running min from the top -> .03, .04, .04
        np.testing.assert_allclose(sig.bh_adjust([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])

    def test_a_single_p_value_is_unchanged_by_either(self):
        np.testing.assert_allclose(sig.holm_adjust([0.03]), [0.03])
        np.testing.assert_allclose(sig.bh_adjust([0.03]), [0.03])

    def test_a_missing_p_value_is_refused(self):
        for fn in (sig.holm_adjust, sig.bh_adjust):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(ValueError, "missing p-value"):
                fn([0.01, float("nan")])

    def test_holm_runs_within_each_benchmark_and_instruction_language_and_bh_across_all(self):
        df = pd.DataFrame(
            {
                "benchmark": ["xnli", "xnli", "xnli"],
                "instr": ["ur", "ur", "zh"],
                "paired_boot_p": [0.01, 0.04, 0.03],
            }
        )
        out = sig.add_corrections(df)
        # Holm: the ur family has two cells (.01*2, .04*1); the zh family has one.
        np.testing.assert_allclose(out["paired_p_holm"], [0.02, 0.04, 0.03])
        # Benjamini-Hochberg runs over all three cells together.
        np.testing.assert_allclose(out["paired_p_bh"], [0.03, 0.04, 0.04])
        self.assertEqual(list(out["sig_holm_paired"]), ["*", "*", "*"])

    def test_the_two_markers_are_read_from_their_own_columns(self):
        # Holm: .03*2 and max(.06, .04) = .06, .06. Benjamini-Hochberg:
        # .03*2/1 = .06 and .04*2/2 = .04, running minimum .04, .04.
        df = pd.DataFrame(
            {"benchmark": ["csqa", "csqa"], "instr": ["es", "es"], "paired_boot_p": [0.03, 0.04]}
        )
        out = sig.add_corrections(df)
        np.testing.assert_allclose(out["paired_p_holm"], [0.06, 0.06])
        np.testing.assert_allclose(out["paired_p_bh"], [0.04, 0.04])
        self.assertEqual(list(out["sig_holm_paired"]), ["", ""])
        self.assertEqual(list(out["sig_bh_paired"]), ["*", "*"])

    def test_markers_are_set_only_below_the_five_percent_level(self):
        df = pd.DataFrame(
            {"benchmark": ["csqa", "csqa"], "instr": ["es", "es"], "paired_boot_p": [0.03, 0.2]}
        )
        out = sig.add_corrections(df)
        np.testing.assert_allclose(out["paired_p_holm"], [0.06, 0.2])
        self.assertEqual(list(out["sig_holm_paired"]), ["", ""])
        self.assertEqual(list(out["sig_bh_paired"]), ["", ""])


class PairedBootstrapTests(unittest.TestCase):
    """``sums`` are per-item integer sums of the paired differences over the
    item's runs; ``denom`` turns a sum into the item's mean difference."""

    def _run(self, sums, denom=1, n_boot=20000, seed=7):
        return sig.paired_bootstrap(np.asarray(sums), n_boot, np.random.default_rng(seed), denom=denom)

    def test_a_constant_difference_has_a_zero_width_interval_and_the_smallest_p(self):
        lo, hi, p = self._run([1] * 50)
        self.assertEqual((lo, hi), (1.0, 1.0))
        # No resampled mean is at or below zero, so the tail is the +1 alone.
        self.assertEqual(p, 2 / 20001)

    def test_no_difference_anywhere_gives_zero_interval_and_p_of_one(self):
        self.assertEqual(self._run([0] * 50), (0.0, 0.0, 1.0))

    def test_the_divisor_scales_the_interval_and_not_the_p_value(self):
        lo, hi, p = self._run([3] * 50, denom=6)
        self.assertEqual((lo, hi), (0.5, 0.5))
        self.assertEqual(p, 2 / 20001)

    def test_interval_matches_the_normal_approximation_for_a_known_spread(self):
        # 1,000 items: 300 at +1, 200 at -1, 500 at 0. Mean 0.1, variance
        # 0.5 - 0.01 = 0.49, standard error 0.7 / sqrt(1000) = 0.02214, so the
        # 95% interval is 0.1 -/+ 1.96 * 0.02214 = [0.0566, 0.1434].
        lo, hi, p = self._run([1] * 300 + [-1] * 200 + [0] * 500)
        self.assertAlmostEqual(lo, 0.0566, delta=0.002)
        self.assertAlmostEqual(hi, 0.1434, delta=0.002)
        self.assertLess(p, 0.001)

    def test_matches_resampling_the_items_directly(self):
        # Independent oracle: draw item indices with replacement and average.
        gen = np.random.default_rng(11)
        sums = gen.choice([-2, -1, 0, 1, 2], size=300, p=[0.1, 0.1, 0.5, 0.15, 0.15])
        lo, hi, _ = self._run(sums, denom=2)
        idx = np.random.default_rng(99).integers(0, len(sums), size=(20000, len(sums)))
        direct = (sums / 2)[idx].mean(axis=1)
        d_lo, d_hi = np.percentile(direct, [2.5, 97.5])
        tol = 0.05 * (d_hi - d_lo)
        self.assertAlmostEqual(lo, d_lo, delta=tol)
        self.assertAlmostEqual(hi, d_hi, delta=tol)

    def test_the_p_value_is_twice_the_smaller_tail(self):
        # Two items, sums 1 and 0. A resample of two has total 0 with
        # probability 1/4, so the lower tail is 1/4 and the two-sided p is
        # 1/2. A one-sided p-value would be 1/4.
        _, _, p = self._run([1, 0])
        self.assertAlmostEqual(p, 0.5, delta=0.02)

    def test_a_resample_that_sums_to_exactly_zero_counts_in_both_tails(self):
        # Six items in sixths (3 seeds x 2 templates): five at +1/6, one at
        # -5/6. A resample holds k copies of the -5 item with k ~ Bin(6, 1/6)
        # and totals 6 - 6k: positive for k = 0 (0.335), exactly zero for
        # k = 1 (0.402), negative otherwise (0.263). The zero belongs to both
        # tails, so the smaller tail is 0.665 and p is 1. Held as floats,
        # 5 * (1/6) - 5/6 is -1.1e-16, the zero falls in one tail only, the
        # smaller tail becomes 0.335 and p drops to 0.67.
        self.assertNotEqual(5 * (1 / 6) - 5 / 6, 0.0)
        for seed in range(3):
            with self.subTest(seed=seed):
                lo, hi, p = self._run([1] * 5 + [-5], denom=6, seed=seed)
                self.assertEqual(p, 1.0)
                self.assertLess(lo, 0)
                self.assertGreater(hi, 0)

    def test_fractional_differences_are_refused(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            self._run([0.5, 1.0, 0.0])

    def test_same_seed_gives_the_same_interval(self):
        sums = [1] * 30 + [-1] * 20 + [0] * 50
        self.assertEqual(self._run(sums, seed=3), self._run(sums, seed=3))

    def test_an_interval_that_straddles_zero_is_not_significant(self):
        lo, hi, p = self._run([1] * 26 + [-1] * 24 + [0] * 50)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertGreater(p, 0.05)

    def test_the_p_value_and_the_interval_agree_about_zero(self):
        # p < 0.05 exactly when the 95% interval excludes zero.
        for n_pos in (45, 40, 30, 24):
            with self.subTest(n_pos=n_pos):
                lo, hi, p = self._run([1] * n_pos + [-1] * 20 + [0] * (80 - n_pos))
                self.assertEqual(p < 0.05, lo > 0 or hi < 0, (lo, hi, p))


# ─── Item join ────────────────────────────────────────────────────────────────


class ItemJoinTests(TempRoot):
    N = 12

    def _fixture(self) -> Fixture:
        cell = ("sib200", "ur", "ur")
        return Fixture(
            self.root,
            {
                (*BASE, 1, *cell): _first(6, self.N),
                ("condition-2-ur-5k", "42", 1, *cell): _first(8, self.N),
            },
        )

    def _rewrite(self, fx: Fixture, cond: str, seed: str, mutate) -> None:
        body = fx.files[(cond, seed, 1)]
        mutate(body[cell_key(1, "sib200", "ur", "ur")], body)
        fx.write()

    def test_matching_items_join(self):
        cells, runs = paired(self._fixture())
        self.assertEqual(one(cells, condition="condition-2-ur-5k")["paired_n_items"], self.N)
        self.assertEqual(len(runs), 1)

    def test_a_dropped_row_raises_and_names_the_cell(self):
        fx = self._fixture()
        self._rewrite(fx, "condition-2-ur-5k", "42", lambda items, _: items.pop())
        cells = fx.cells()
        cells["cond_rep"] = round(8 / 11, 4)
        with self.assertRaisesRegex(sig.ItemJoinError, r"sib200_data=ur_instr=ur.*11 .*12"):
            paired(fx, cells)

    def test_reordered_rows_raise_and_name_the_first_row(self):
        fx = self._fixture()

        def swap(items, _):
            items[3], items[4] = items[4], items[3]

        self._rewrite(fx, "condition-2-ur-5k", "42", swap)
        with self.assertRaisesRegex(sig.ItemJoinError, r"condition-2-ur-5k/seed42.*row 3"):
            paired(fx)

    def test_a_changed_gold_label_raises(self):
        fx = self._fixture()

        def regold(items, _):
            items[5]["gold"] = GOLDS["sib200"][0] if items[5]["gold"] != GOLDS["sib200"][0] else GOLDS["sib200"][1]
            items[5]["raw_output"] = "no answer"

        self._rewrite(fx, "condition-2-ur-5k", "42", regold)
        cells = fx.cells()
        cells["cond_rep"] = round(7 / 12, 4)
        with self.assertRaisesRegex(sig.ItemJoinError, r"row 5"):
            paired(fx, cells)

    def test_a_text_that_differs_only_in_its_combining_sequence_raises(self):
        # The same Devanagari letter precomposed (U+0958) and as base plus
        # nukta (U+0915 U+093C): equal to a reader, different input bytes.
        composed, decomposed = "क़िताब", "क़िताब"
        self.assertEqual(unicodedata.normalize("NFD", composed), unicodedata.normalize("NFD", decomposed))
        fx = self._fixture()
        self._rewrite(fx, *BASE, lambda items, _: items[2].update(text=composed))
        self._rewrite(fx, "condition-2-ur-5k", "42", lambda items, _: items[2].update(text=decomposed))
        with self.assertRaisesRegex(sig.ItemJoinError, r"row 2"):
            paired(fx)

    def test_a_dropped_zero_width_joiner_raises(self):
        fx = self._fixture()
        self._rewrite(fx, *BASE, lambda items, _: items[1].update(text="ශ්‍රී ලංකා"))
        self._rewrite(fx, "condition-2-ur-5k", "42", lambda items, _: items[1].update(text="ශ්රී ලංකා"))
        with self.assertRaisesRegex(sig.ItemJoinError, r"row 1"):
            paired(fx)

    def test_every_identity_field_of_every_registered_benchmark_is_checked(self):
        for bench in rsr.BENCHMARKS:
            for field in sig.ITEM_ID_FIELDS[bench]:
                with self.subTest(benchmark=bench, field=field), tempfile.TemporaryDirectory() as d:
                    cell = (bench, "ur", "ur")
                    fx = Fixture(
                        Path(d),
                        {
                            (*BASE, 1, *cell): _first(6, self.N),
                            ("condition-2-ur-5k", "42", 1, *cell): _first(8, self.N),
                        },
                    )
                    items = fx.files[("condition-2-ur-5k", "42", 1)][cell_key(1, *cell)]
                    # One combining mark more on one field of one row.
                    items[4][field] += "\u0651"
                    fx.write()
                    with self.assertRaisesRegex(sig.ItemJoinError, r"row 4"):
                        paired(fx)

    def test_the_fixture_texts_still_carry_their_joiner_and_marks(self):
        # Guards the fixtures themselves against an editor that normalises
        # or strips invisible characters.
        self.assertIn("\u200d", TEXTS[1])
        self.assertIn("\u05b8", TEXTS[2])
        self.assertIn("\u0651", TEXTS[3])
        for text in TEXTS:
            with self.subTest(text=text):
                self.assertFalse(text.isascii())

    def test_a_table_row_listed_twice_is_refused(self):
        fx = self._fixture()
        cells = pd.concat([fx.cells(), fx.cells()], ignore_index=True)
        with self.assertRaisesRegex(ValueError, r"listed more than once.*condition-2-ur-5k"):
            paired(fx, cells)

    def test_an_accuracy_that_is_missing_from_the_cells_table_raises(self):
        fx = self._fixture()
        for col in ("cond_rep", "baseline_rep"):
            with self.subTest(column=col):
                cells = fx.cells()
                cells[col] = float("nan")
                with self.assertRaisesRegex(ValueError, r"refined accuracy"):
                    paired(fx, cells)

    def test_an_accuracy_one_item_off_at_xnli_size_raises(self):
        n = sig.N_EXAMPLES["xnli"]
        cell = ("xnli", "ur", "ur")
        fx = Fixture(
            self.root,
            {
                (*BASE, 1, *cell): _first(2000, n),
                ("condition-2-ur-5k", "42", 1, *cell): _first(2100, n),
            },
        )
        cells = fx.cells()
        self.assertEqual(len(paired(fx, cells, n_examples=sig.N_EXAMPLES)[0]), 1)
        cells["cond_rep"] = round(2101 / n, 4)
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k/seed42.*refined accuracy"):
            paired(fx, cells, n_examples=sig.N_EXAMPLES)

    def test_parse_failure_rates_in_the_table_are_checked_when_present(self):
        cell = ("xnli", "ur", "ur")
        base = [True] * 4 + [False] * 5 + [None] * 3
        cond = [True] * 6 + [False] * 5 + [None] * 1
        fx = Fixture(self.root, {(*BASE, 1, *cell): base, ("condition-2-ur-5k", "42", 1, *cell): cond})
        cells = fx.cells()
        cells["baseline_pf_rep"] = 0.25
        cells["cond_pf_rep"] = round(1 / 12, 4)
        self.assertEqual(len(paired(fx, cells)[0]), 1)
        wrong = cells.assign(cond_pf_rep=0.25)
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k/seed42.*parse-failure rate.*0\.0833.*0\.25"):
            paired(fx, wrong)
        wrong = cells.assign(baseline_pf_rep=float("nan"))
        with self.assertRaisesRegex(ValueError, r"baseline/seednone.*parse-failure rate"):
            paired(fx, wrong)
        # Either column is checked when it is there, without needing the other.
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k/seed42.*parse-failure rate"):
            paired(fx, cells.assign(cond_pf_rep=0.25).drop(columns="baseline_pf_rep"))
        with self.assertRaisesRegex(ValueError, r"baseline/seednone.*parse-failure rate"):
            paired(fx, cells.assign(baseline_pf_rep=0.5).drop(columns="cond_pf_rep"))

    def test_template_names_written_as_template1_are_accepted(self):
        fx = self._fixture()
        cells = fx.cells()
        cells["template"] = "template1"
        self.assertEqual(one(paired(fx, cells)[0], condition="condition-2-ur-5k")["mcnemar_n_runs"], 1)

    def test_a_cell_missing_a_template_the_table_carries_is_refused(self):
        # Both cells have one seed. One lacks template 2, which the other has.
        a, b = ("sib200", "ur", "ur"), ("csqa", "ur", "ur")
        outcomes = {}
        for t in (1, 2):
            for cell in (a, b):
                outcomes[(*BASE, t, *cell)] = _first(6, self.N)
                outcomes[("condition-2-ur-5k", "42", t, *cell)] = _first(8, self.N)
        fx = Fixture(self.root, outcomes)
        cells = fx.cells()
        cells = cells[~((cells.benchmark == "csqa") & (cells.template == 2))]
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k csqa.*templates \[1\].*\[1, 2\]"):
            paired(fx, cells)

    def test_cells_in_a_results_file_that_the_table_does_not_list_are_reported(self):
        a, b = ("sib200", "ur", "ur"), ("csqa", "ur", "ur")
        outcomes = {}
        for cell in (a, b):
            outcomes[(*BASE, 1, *cell)] = _first(6, self.N)
            outcomes[("condition-2-ur-5k", "42", 1, *cell)] = _first(8, self.N)
        fx = Fixture(self.root, outcomes)
        cells = fx.cells()
        notes: list[str] = []
        self.assertEqual(len(paired(fx, cells, notes=notes)[0]), 2)
        self.assertEqual(notes, [])
        self.assertEqual(len(paired(fx, cells[cells.benchmark == "sib200"], notes=notes)[0]), 1)
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], r"condition-2-ur-5k/seed42.*1 cell.*template1_csqa_data=ur_instr=ur")

    def test_a_provisional_pattern_that_matches_no_session_is_reported(self):
        fx = self._fixture()
        notes: list[str] = []
        paired(fx, provisional=["condition-2-ur-5k/seed42", "*-20k/seed123"], notes=notes)
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], r"\*-20k/seed123.*no session")

    def test_a_single_pattern_given_as_a_string_is_one_pattern(self):
        fx = self._fixture()
        cells, _ = paired(fx, provisional="condition-2-ur-20k/seed42")
        self.assertEqual(cells.iloc[0]["provisional"], "no")
        cells, _ = paired(fx, provisional="condition-2-ur-5k/seed42")
        self.assertEqual(cells.iloc[0]["provisional"], "42")

    def test_a_cell_the_results_file_lacks_raises_instead_of_dropping_the_row(self):
        fx = self._fixture()
        self._rewrite(fx, "condition-2-ur-5k", "42", lambda _, body: body.pop(cell_key(1, "sib200", "ur", "ur")))
        with self.assertRaisesRegex(sig.ItemJoinError, r"condition-2-ur-5k/seed42.*template1_sib200_data=ur_instr=ur"):
            paired(fx)

    def test_a_cell_the_baseline_lacks_raises(self):
        fx = self._fixture()
        self._rewrite(fx, *BASE, lambda _, body: body.pop(cell_key(1, "sib200", "ur", "ur")))
        with self.assertRaisesRegex(sig.ItemJoinError, r"baseline/seednone.*template1_sib200_data=ur_instr=ur"):
            paired(fx)

    def test_a_pinned_revision_is_used_for_every_results_file(self):
        fx = self._fixture()
        revisions = []

        def fake_download(repo_id, filename, repo_type=None, revision=None, **_):
            revisions.append(revision)
            return str(fx.root.joinpath(*filename.split("/")[2:]))

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
            sig.build_paired(fx.cells(), results_root=None, n_examples=None, n_boot=200, revision="abc123")
        self.assertEqual(revisions, ["abc123", "abc123"])

    def test_a_missing_results_file_raises_and_names_the_session(self):
        fx = self._fixture()
        fx.path("condition-2-ur-5k", "42", 1).unlink()
        with self.assertRaisesRegex(FileNotFoundError, r"condition-2-ur-5k_seed42_results_template1\.json"):
            paired(fx)

    def test_an_accuracy_that_disagrees_with_the_cells_table_raises(self):
        fx = self._fixture()
        cells = fx.cells()
        cells["cond_rep"] = 0.5
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k/seed42.*0\.6667.*0\.5"):
            paired(fx, cells)

    def test_a_baseline_accuracy_that_disagrees_with_the_cells_table_raises(self):
        fx = self._fixture()
        cells = fx.cells()
        cells["baseline_rep"] = 0.75
        with self.assertRaisesRegex(ValueError, r"baseline/seednone.*0\.5.*0\.75"):
            paired(fx, cells)

    def test_baseline_values_that_differ_between_rows_of_one_cell_raise(self):
        # Two conditions share the cell. The baseline run is checked against
        # the table once per cell, so every row of the cell has to state the
        # same baseline; the row that disagrees here is not the first one.
        cell = ("sib200", "ur", "ur")
        fx = Fixture(
            self.root,
            {
                (*BASE, 1, *cell): _first(6, self.N),
                ("condition-2-ur-5k", "42", 1, *cell): _first(8, self.N),
                ("condition-5-ur-5k", "42", 1, *cell): _first(7, self.N),
            },
        )
        cells = fx.cells().assign(baseline_pf_rep=0.0)
        self.assertEqual(len(paired(fx, cells)[0]), 2)
        last = cells.index[-1]
        self.assertEqual(cells.loc[last, "condition"], "condition-5-ur-5k")
        for col, value in (("baseline_rep", 0.75), ("baseline_pf_rep", 0.25), ("baseline_rep", float("nan"))):
            with self.subTest(column=col, value=value):
                wrong = cells.copy()
                wrong.loc[last, col] = value
                with self.assertRaisesRegex(
                    ValueError, rf"more than one {col} for template1_sib200_data=ur_instr=ur.*{value}"
                ):
                    paired(fx, wrong)

    def test_rows_labelled_with_another_instruction_language_raise(self):
        # Cells that share a data language carry the same items, so the
        # item join cannot tell them apart; the rows' own labels can.
        fx = self._fixture()

        def relabel(items, body):
            for row in items:
                row["instruction_lang"] = "en"

        self._rewrite(fx, "condition-2-ur-5k", "42", relabel)
        with self.assertRaisesRegex(
            sig.ItemJoinError,
            r"condition-2-ur-5k/seed42 template1_sib200_data=ur_instr=ur: row 0 is labelled instruction_lang='en'",
        ):
            paired(fx)

    def test_a_row_labelled_with_another_template_raises(self):
        fx = self._fixture()

        def relabel(items, body):
            items[-1]["template"] = "template2"

        self._rewrite(fx, *BASE, relabel)
        with self.assertRaisesRegex(
            sig.ItemJoinError,
            rf"baseline/seednone template1_sib200_data=ur_instr=ur: row {self.N - 1} is labelled template='template2'",
        ):
            paired(fx)

    def test_a_row_without_its_cell_labels_raises(self):
        for field in ("instruction_lang", "template"):
            with self.subTest(field=field):
                fx = self._fixture()

                def drop(items, body, field=field):
                    del items[3][field]

                self._rewrite(fx, "condition-2-ur-5k", "42", drop)
                with self.assertRaisesRegex(sig.ItemJoinError, rf"row 3 is labelled {field}=None"):
                    paired(fx)

    def test_an_item_count_that_differs_from_the_benchmark_size_raises(self):
        fx = self._fixture()
        with self.assertRaisesRegex(ValueError, r"sib200.*12 items.*204"):
            paired(fx, n_examples=sig.N_EXAMPLES)

    def test_baseline_templates_that_carry_different_items_raise(self):
        cell = ("sib200", "ur", "ur")
        fx = Fixture(
            self.root,
            {
                (*BASE, 1, *cell): _first(6, self.N),
                (*BASE, 2, *cell): _first(6, self.N),
                ("condition-2-ur-5k", "42", 1, *cell): _first(8, self.N),
                ("condition-2-ur-5k", "42", 2, *cell): _first(8, self.N),
            },
        )
        for key in ((*BASE, 2), ("condition-2-ur-5k", "42", 2)):
            items = fx.files[key][cell_key(2, *cell)]
            items[0], items[6] = items[6], items[0]
        fx.write()
        with self.assertRaisesRegex(sig.ItemJoinError, r"template2.*template1.*row 0"):
            paired(fx)

    def test_without_a_local_root_the_file_is_fetched_from_the_hub_by_session_path(self):
        fx = self._fixture()
        seen = []

        revisions = []

        def fake_download(repo_id, filename, repo_type=None, revision=None, **_):
            seen.append((repo_id, filename, repo_type))
            revisions.append(revision)
            parts = filename.split("/")
            return str(fx.root.joinpath(*parts[2:]))

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
            cells, _ = sig.build_paired(fx.cells(), results_root=None, n_examples=None, n_boot=200)
        self.assertEqual(len(cells), 1)
        self.assertEqual(revisions, [None, None])
        self.assertIn(
            (
                "legesher/language-decoded-experiments",
                "phase3/conditions/condition-2-ur-5k/seed42/condition-2-ur-5k_seed42_results_template1.json",
                "dataset",
            ),
            seen,
        )
        self.assertIn(
            "phase3/conditions/baseline/seednone/baseline_seednone_results_template1.json",
            [f for _, f, _ in seen],
        )


# ─── Paired cell statistics ───────────────────────────────────────────────────


class PairedCellTests(TempRoot):
    COND = "condition-2-ur-5k"

    def test_pairing_gives_a_tight_interval_where_an_unpaired_test_would_not(self):
        # X-CSQA at its real size. The baseline answers the first 500 items;
        # the condition answers those and 30 more: +3.0 pp, with every
        # discordant item in the condition's favour. An unpaired interval on
        # 50% against 53% of 1,000 is about +/- 4.4 pp and includes zero.
        n = sig.N_EXAMPLES["csqa"]
        cell = ("csqa", "ur", "ur")
        outcomes = {}
        for t in (1, 2):
            outcomes[(*BASE, t, *cell)] = _first(500, n)
            for seed in ("42", "123"):
                outcomes[(self.COND, seed, t, *cell)] = _first(530, n)
        cells, runs = paired(Fixture(self.root, outcomes), n_examples=sig.N_EXAMPLES, n_boot=20000)
        row = one(cells, condition=self.COND)
        self.assertEqual(row["paired_n_items"], 1000)
        self.assertEqual(row["paired_delta_pp"], 3.0)
        self.assertGreater(row["paired_ci_lo_pp"], 1.5)
        self.assertLess(row["paired_ci_hi_pp"], 4.5)
        self.assertLess(row["paired_boot_p"], 0.001)
        self.assertEqual((row["mcnemar_n_runs"], row["mcnemar_n_sig_05"]), (4, 4))
        self.assertEqual((row["mcnemar_cond_only"], row["mcnemar_base_only"]), (120, 0))
        self.assertAlmostEqual(row["mcnemar_p_max"], 2 * 0.5**30, delta=1e-12)
        self.assertEqual(len(runs), 4)
        self.assertEqual(set(runs["n_cond_only"]), {30})
        self.assertEqual(set(runs["n_base_only"]), {0})

    def test_each_run_is_paired_with_the_baseline_of_its_own_template(self):
        # The baseline answers different items under the two templates and
        # the condition copies it exactly: no item is discordant. Pairing
        # template 1 against template 2 would report discordant items.
        cell = ("belebele", "zh", "zh")
        t1 = [i % 2 == 0 for i in range(40)]
        t2 = [i % 2 == 1 for i in range(40)]
        outcomes = {
            (*BASE, 1, *cell): t1,
            (*BASE, 2, *cell): t2,
            ("condition-2-zh-5k", "42", 1, *cell): t1,
            ("condition-2-zh-5k", "42", 2, *cell): t2,
        }
        cells, runs = paired(Fixture(self.root, outcomes))
        row = one(cells, condition="condition-2-zh-5k")
        self.assertEqual(row["paired_delta_pp"], 0.0)
        self.assertEqual((row["paired_ci_lo_pp"], row["paired_ci_hi_pp"]), (0.0, 0.0))
        self.assertEqual(row["paired_boot_p"], 1.0)
        self.assertEqual((row["mcnemar_cond_only"], row["mcnemar_base_only"]), (0, 0))
        self.assertEqual(set(runs["mcnemar_p"]), {1.0})

    def test_an_item_keeps_its_seeds_and_templates_together(self):
        # Four runs (2 seeds x 2 templates) on 10 items. Item 0 is gained in
        # every run, item 1 in one run of four, item 2 is lost in two runs.
        # Per-item mean differences: +1, +0.25, -0.5, then zeros; the cell
        # delta is their mean, (1 + 0.25 - 0.5) / 10 = +7.5 pp.
        cell = ("csqa", "es", "es")
        base = [False, False, True] + [True] * 7
        outcomes = {(*BASE, 1, *cell): base, (*BASE, 2, *cell): base}

        def run(gain1: bool, lose2: bool) -> list[bool]:
            return [True, gain1, not lose2] + [True] * 7

        outcomes[("condition-2-es-5k", "42", 1, *cell)] = run(True, True)
        outcomes[("condition-2-es-5k", "42", 2, *cell)] = run(False, True)
        outcomes[("condition-2-es-5k", "123", 1, *cell)] = run(False, False)
        outcomes[("condition-2-es-5k", "123", 2, *cell)] = run(False, False)
        cells, runs = paired(Fixture(self.root, outcomes))
        row = one(cells, condition="condition-2-es-5k")
        self.assertEqual(row["paired_delta_pp"], 7.5)
        self.assertEqual(row["per_seed_delta_pp"], "42=+5.00;123=+10.00")
        self.assertEqual(row["seed_signs_agree"], "yes")
        self.assertAlmostEqual(row["paired_delta_pp"], runs["delta_pp"].mean(), places=9)
        r = one(runs, seed="42", template=1)
        self.assertEqual((r["n_cond_only"], r["n_base_only"]), (2, 1))

    def test_seeds_that_disagree_in_sign_are_flagged(self):
        cell = ("sib200", "en", "es")
        outcomes = {
            (*BASE, 1, *cell): _first(10, 20),
            ("condition-2-es-5k", "42", 1, *cell): _first(13, 20),
            ("condition-2-es-5k", "123", 1, *cell): _first(9, 20),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition="condition-2-es-5k")
        self.assertEqual(row["per_seed_delta_pp"], "42=+15.00;123=-5.00")
        self.assertEqual(row["seed_signs_agree"], "no")
        self.assertEqual(row["evidence_label"], "replicated")
        # The effect size pools both runs: 11 of 20 against 10 of 20.
        self.assertAlmostEqual(row["cohens_h"], sig.cohens_h(0.55, 0.5), places=4)

    def test_a_seed_with_no_difference_does_not_count_as_agreeing(self):
        cell = ("sib200", "en", "es")
        outcomes = {
            (*BASE, 1, *cell): _first(10, 20),
            ("condition-2-es-5k", "42", 1, *cell): _first(13, 20),
            ("condition-2-es-5k", "123", 1, *cell): _first(10, 20),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition="condition-2-es-5k")
        self.assertEqual(row["seed_signs_agree"], "no")

    def test_templates_that_disagree_in_sign_are_flagged_and_listed(self):
        # Template 1 gains 8 of 40 items, template 2 loses 2: the pooled
        # delta is positive, but only one template carries it.
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(20, 40),
            (*BASE, 2, *cell): _first(20, 40),
            (self.COND, "42", 1, *cell): _first(28, 40),
            (self.COND, "42", 2, *cell): _first(18, 40),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["paired_delta_pp"], 7.5)
        self.assertEqual(row["per_template_delta_pp"], "1=+20.00;2=-5.00")
        self.assertEqual(row["template_signs_agree"], "no")

    def test_templates_that_agree_in_sign_are_marked_so(self):
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(20, 40),
            (*BASE, 2, *cell): _first(20, 40),
            (self.COND, "42", 1, *cell): _first(28, 40),
            (self.COND, "42", 2, *cell): _first(24, 40),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["per_template_delta_pp"], "1=+20.00;2=+10.00")
        self.assertEqual(row["template_signs_agree"], "yes")

    def test_a_single_template_cell_has_no_template_agreement(self):
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(20, 40),
            (self.COND, "42", 1, *cell): _first(28, 40),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["per_template_delta_pp"], "1=+20.00")
        self.assertEqual(row["template_signs_agree"], "one-template")

    def test_a_run_significant_against_the_cell_delta_is_counted(self):
        # Seed 42 loses 10 of 100 items; seeds 123 and 456 gain 30 each. The
        # pooled delta is (-10 + 30 + 30) / 300 = +16.67 pp. Two runs are
        # significant with it (30 against 0 discordant) and one against it
        # (0 against 10, p = 2 / 2**10). The first run is the one against,
        # so the direction cannot be taken from it.
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(50, 100),
            (self.COND, "42", 1, *cell): _first(40, 100),
            (self.COND, "123", 1, *cell): _first(80, 100),
            (self.COND, "456", 1, *cell): _first(80, 100),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["paired_delta_pp"], 16.67)
        self.assertEqual((row["mcnemar_n_sig_05"], row["mcnemar_n_sig_05_against"]), (2, 1))
        self.assertEqual(row["seed_signs_agree"], "no")
        self.assertAlmostEqual(row["mcnemar_p_min"], 2 * 0.5**30, delta=1e-12)
        self.assertAlmostEqual(row["mcnemar_p_max"], 2 * 0.5**10, delta=1e-6)

    def test_runs_that_all_point_one_way_count_none_against(self):
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(50, 100),
            (self.COND, "42", 1, *cell): _first(80, 100),
            (self.COND, "123", 1, *cell): _first(70, 100),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual((row["mcnemar_n_sig_05"], row["mcnemar_n_sig_05_against"]), (2, 0))

    def test_significant_runs_under_a_pooled_delta_of_exactly_zero_count_as_against_it(self):
        # Template 1 gains 30 of 100 items and template 2 loses 30. Each run
        # is significant on its own and the pooled delta is exactly zero, so
        # there is no direction to agree with: both runs count against.
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(50, 100),
            (*BASE, 2, *cell): _first(50, 100),
            (self.COND, "42", 1, *cell): _first(80, 100),
            (self.COND, "42", 2, *cell): _first(20, 100),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["paired_delta_pp"], 0.0)
        self.assertEqual((row["mcnemar_n_sig_05"], row["mcnemar_n_sig_05_against"]), (0, 2))
        self.assertEqual(row["template_signs_agree"], "no")

    def test_a_seed_whose_templates_cancel_exactly_does_not_count_as_agreeing(self):
        # Seed 42 gains 5 items under template 1 and loses 5 under template 2:
        # its delta is exactly zero. Seed 123 gains under both.
        cell = ("belebele", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(450, 900),
            (*BASE, 2, *cell): _first(450, 900),
            (self.COND, "42", 1, *cell): _first(455, 900),
            (self.COND, "42", 2, *cell): _first(445, 900),
            (self.COND, "123", 1, *cell): _first(460, 900),
            (self.COND, "123", 2, *cell): _first(455, 900),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["per_seed_delta_pp"], "42=+0.00;123=+0.83")
        self.assertEqual(row["seed_signs_agree"], "no")

    def test_a_six_run_cell_with_no_net_difference_has_a_p_of_one(self):
        # 3 seeds x 2 templates, 60 items. Every run moves 6 items, half up
        # and half down, on a different set of items per run, so the pooled
        # delta is exactly zero and no run is significant. End to end only:
        # the per-item sums here are -1, 0 and +1, so the exact-tie
        # arithmetic is pinned in PairedBootstrapTests, not here.
        cell = ("belebele", "ur", "ur")
        n = 60
        base = [i % 2 == 0 for i in range(n)]
        outcomes = {(*BASE, 1, *cell): base, (*BASE, 2, *cell): base}
        k = 0
        for seed in ("42", "123", "456"):
            for t in (1, 2):
                run = list(base)
                for j in range(6):
                    i = (k * 6 + j) % n
                    run[i] = not run[i]
                outcomes[(self.COND, seed, t, *cell)] = run
                k += 1
        row = one(paired(Fixture(self.root, outcomes), n_boot=5000)[0], condition=self.COND)
        self.assertEqual(row["paired_delta_pp"], 0.0)
        self.assertEqual(row["paired_boot_p"], 1.0)
        self.assertEqual(row["mcnemar_n_sig_05"], 0)
        self.assertEqual(row["mcnemar_n_sig_05_against"], 0)

    def test_a_single_seed_cell_is_preliminary_and_has_no_seed_agreement(self):
        cell = ("sib200", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(10, 20),
            (self.COND, "42", 1, *cell): _first(14, 20),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertEqual(row["evidence_label"], "preliminary")
        self.assertEqual(row["seed_signs_agree"], "one-seed")
        self.assertEqual(row["per_seed_delta_pp"], "42=+20.00")

    def test_effect_size_is_cohens_h_of_the_pooled_accuracies(self):
        cell = ("sib200", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(10, 20),
            (self.COND, "42", 1, *cell): _first(14, 20),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        self.assertAlmostEqual(row["cohens_h"], sig.cohens_h(0.7, 0.5), places=4)

    def test_provisional_sessions_are_named_per_cell(self):
        cell = ("sib200", "ur", "ur")
        outcomes = {(*BASE, 1, *cell): _first(10, 20)}
        for cond in ("condition-2-ur-5k", "condition-2-ur-20k"):
            for seed in ("42", "123"):
                outcomes[(cond, seed, 1, *cell)] = _first(12, 20)
        cells, runs = paired(Fixture(self.root, outcomes), provisional=["*-20k/seed123"])
        self.assertEqual(one(cells, condition="condition-2-ur-20k")["provisional"], "123")
        self.assertEqual(one(cells, condition="condition-2-ur-5k")["provisional"], "no")
        self.assertEqual(one(runs, condition="condition-2-ur-20k", seed="123")["provisional"], "yes")
        self.assertEqual(one(runs, condition="condition-2-ur-20k", seed="42")["provisional"], "no")

    def test_seeds_with_different_templates_are_refused(self):
        cell = ("sib200", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): _first(10, 20),
            (*BASE, 2, *cell): _first(10, 20),
            (self.COND, "42", 1, *cell): _first(12, 20),
            (self.COND, "42", 2, *cell): _first(12, 20),
            (self.COND, "123", 1, *cell): _first(12, 20),
        }
        with self.assertRaisesRegex(ValueError, r"condition-2-ur-5k.*seed 123.*templates"):
            paired(Fixture(self.root, outcomes))

    def test_a_cell_gets_the_same_interval_whatever_else_is_in_the_table(self):
        gen = np.random.default_rng(5)
        a, b = ("xnli", "ur", "ur"), ("csqa", "en", "ur")
        outcomes = {}
        for cell in (a, b):
            outcomes[(*BASE, 1, *cell)] = list(gen.random(120) < 0.5)
            outcomes[(self.COND, "42", 1, *cell)] = list(gen.random(120) < 0.6)
        both = paired(Fixture(self.root / "both", outcomes))[0]
        only_a = paired(Fixture(self.root / "a", {k: v for k, v in outcomes.items() if k[3:] == a}))[0]
        cols = ["paired_delta_pp", "paired_ci_lo_pp", "paired_ci_hi_pp", "paired_boot_p"]
        self.assertEqual(
            list(one(both, benchmark="xnli")[cols]),
            list(one(only_a, benchmark="xnli")[cols]),
        )

    def test_a_different_bootstrap_seed_moves_the_interval(self):
        gen = np.random.default_rng(5)
        cell = ("csqa", "ur", "ur")
        outcomes = {
            (*BASE, 1, *cell): list(gen.random(500) < 0.5),
            (self.COND, "42", 1, *cell): list(gen.random(500) < 0.6),
        }
        fx = Fixture(self.root, outcomes)
        # Few resamples, so two seeds cannot land on the same percentiles.
        cols = ["paired_ci_lo_pp", "paired_ci_hi_pp"]
        first = list(paired(fx, boot_seed=1, n_boot=40)[0].iloc[0][cols])
        again = list(paired(fx, boot_seed=1, n_boot=40)[0].iloc[0][cols])
        other = list(paired(fx, boot_seed=2, n_boot=40)[0].iloc[0][cols])
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)


# ─── XNLI: parse rate and edge ────────────────────────────────────────────────


class XnliEdgeTests(TempRoot):
    """edge = accuracy - parsed_share / 3 (xnli-label-bias.md): the accuracy
    left after subtracting what a gold-independent answer would score."""

    COND = "condition-2-zh-5k"
    CELL = ("xnli", "zh", "zh")

    def _row(self, base, cond, seeds=("42",)) -> pd.Series:
        outcomes = {(*BASE, 1, *self.CELL): base}
        for seed in seeds:
            outcomes[(self.COND, seed, 1, *self.CELL)] = cond
        cells, self.runs = paired(Fixture(self.root, outcomes))
        return one(cells, condition=self.COND)

    def test_a_gain_that_is_all_parse_recovery_leaves_the_edge_where_it_was(self):
        # 12 items, gold balanced. Baseline: 6 parsed, 2 correct: accuracy
        # 2/12, parsed share 0.5, edge 2/12 - 0.5/3 = 0. Condition: all 12
        # parsed, 4 correct: accuracy 4/12, parsed share 1, edge 0. The
        # +16.67 pp is the parse-rate term, (1 - 0.5) / 3; the edge is flat.
        base = [True, True, False, False, False, False] + [None] * 6
        cond = [True, True, True, True] + [False] * 8
        row = self._row(base, cond)
        self.assertEqual(row["paired_delta_pp"], 16.67)
        self.assertEqual((row["xnli_parsed_share_base"], row["xnli_parsed_share_cond"]), (0.5, 1.0))
        self.assertEqual(row["xnli_parse_term_pp"], 16.67)
        run = self.runs.iloc[0]
        self.assertEqual((run["baseline_parsed_share"], run["cond_parsed_share"]), (0.5, 1.0))
        self.assertEqual((row["xnli_edge_base"], row["xnli_edge_cond"]), (0.0, 0.0))
        self.assertEqual(row["xnli_edge_delta_pp"], 0.0)
        self.assertLess(row["xnli_edge_ci_lo_pp"], 0)
        self.assertGreater(row["xnli_edge_ci_hi_pp"], 0)
        self.assertGreater(row["xnli_edge_boot_p"], 0.05)

    def test_a_gain_with_no_change_in_parse_rate_is_all_edge(self):
        base = [True] * 12 + [False] * 24
        cond = [True] * 21 + [False] * 15
        row = self._row(base, cond)
        self.assertEqual((row["xnli_parsed_share_base"], row["xnli_parsed_share_cond"]), (1.0, 1.0))
        self.assertEqual(row["xnli_parse_term_pp"], 0.0)
        self.assertEqual(row["xnli_edge_delta_pp"], row["paired_delta_pp"])
        self.assertEqual(row["paired_delta_pp"], 25.0)
        self.assertGreater(row["xnli_edge_ci_lo_pp"], 0)

    def test_the_parse_term_and_the_edge_delta_add_up_to_the_accuracy_delta(self):
        gen = np.random.default_rng(3)
        choices = np.array([True, False, None], dtype=object)
        base = list(gen.choice(choices, size=300, p=[0.3, 0.4, 0.3]))
        cond = list(gen.choice(choices, size=300, p=[0.4, 0.5, 0.1]))
        row = self._row(base, cond, seeds=("42", "123"))
        self.assertAlmostEqual(
            row["xnli_parse_term_pp"] + row["xnli_edge_delta_pp"], row["paired_delta_pp"], delta=0.016
        )
        self.assertAlmostEqual(
            row["xnli_edge_cond"] - row["xnli_edge_base"], row["xnli_edge_delta_pp"] / 100, delta=2e-4
        )
        self.assertLessEqual(row["xnli_edge_ci_lo_pp"], row["xnli_edge_delta_pp"])
        self.assertLessEqual(row["xnli_edge_delta_pp"], row["xnli_edge_ci_hi_pp"])

    def test_other_benchmarks_leave_the_xnli_columns_empty(self):
        cell = ("belebele", "zh", "zh")
        outcomes = {
            (*BASE, 1, *cell): _first(6, 12),
            (self.COND, "42", 1, *cell): _first(8, 12),
        }
        row = one(paired(Fixture(self.root, outcomes))[0], condition=self.COND)
        for col in sig.XNLI_COLUMNS:
            with self.subTest(column=col):
                self.assertTrue(pd.isna(row[col]), row[col])

    def test_unbalanced_gold_labels_are_refused_because_the_edge_assumes_balance(self):
        # 10 items cannot split evenly over three labels.
        with self.assertRaisesRegex(ValueError, r"xnli.*gold labels.*balanced"):
            self._row(_first(4, 10), _first(6, 10))


# ─── Eval ladder ──────────────────────────────────────────────────────────────


class EvalLadderTests(TempRoot):
    """End to end over every condition, seed, benchmark and language pair
    the eval notebook registers."""

    N = 6

    @classmethod
    def setUpClass(cls):
        cls.matrix = rsr.load_eval_matrix()
        cls.conditions = {c: e for c, e in cls.matrix.items() if c != sig.BASELINE}

    def _outcomes(self, seeds_of) -> dict:
        gen = np.random.default_rng(1)
        outcomes = {}
        base = self.matrix[sig.BASELINE]
        for t, _ in enumerate(rsr.TEMPLATES, start=1):
            for bench in rsr.BENCHMARKS:
                for d in base["dataset_langs"]:
                    for i in base["instruction_langs"]:
                        outcomes[(*BASE, t, bench, d, i)] = list(gen.random(self.N) < 0.5)
        for cond, entry in self.conditions.items():
            for seed in seeds_of(entry):
                for t, _ in enumerate(rsr.TEMPLATES, start=1):
                    for bench in rsr.BENCHMARKS:
                        for d in entry["dataset_langs"]:
                            for i in entry["instruction_langs"]:
                                outcomes[(cond, seed, t, bench, d, i)] = list(gen.random(self.N) < 0.6)
        return outcomes

    def test_the_ladder_names_the_baseline_session_this_script_pairs_against(self):
        self.assertEqual(self.matrix[sig.BASELINE]["seeds"], [sig.BASELINE_SEED])
        self.assertTrue(self.conditions)

    def test_every_registered_cell_gets_one_row_and_every_run_one_line(self):
        fx = Fixture(self.root, self._outcomes(lambda e: e["seeds"]))
        cells, runs = paired(fx, n_boot=200)
        expected = {
            (cond, bench, d, i)
            for cond, e in self.conditions.items()
            for bench in rsr.BENCHMARKS
            for d in e["dataset_langs"]
            for i in e["instruction_langs"]
        }
        got = set(zip(cells.condition, cells.benchmark, cells.data, cells.instr))
        self.assertEqual(got, expected)
        self.assertEqual(len(cells), len(expected))
        n_runs = sum(
            len(e["seeds"]) * len(rsr.TEMPLATES) * len(rsr.BENCHMARKS) * len(e["dataset_langs"]) * len(e["instruction_langs"])
            for e in self.conditions.values()
        )
        self.assertEqual(len(runs), n_runs)
        for cond, e in self.conditions.items():
            with self.subTest(condition=cond):
                sub = cells[cells.condition == cond]
                self.assertEqual(set(sub["per_seed_delta_pp"].str.count("=")), {len(e["seeds"])})
                self.assertEqual(set(sub["mcnemar_n_runs"]), {len(e["seeds"]) * len(rsr.TEMPLATES)})
                self.assertEqual(set(sub["paired_n_items"]), {self.N})
                self.assertTrue((sub["paired_ci_lo_pp"] <= sub["paired_delta_pp"]).all())
                self.assertTrue((sub["paired_delta_pp"] <= sub["paired_ci_hi_pp"]).all())
                for col in ("paired_boot_p", "paired_p_holm", "paired_p_bh", "mcnemar_p_min", "mcnemar_p_max"):
                    self.assertTrue(sub[col].between(0, 1).all(), col)
                self.assertTrue((sub["paired_p_holm"] >= sub["paired_boot_p"]).all())

    def test_holm_families_are_the_registered_benchmark_and_instruction_language_pairs(self):
        fx = Fixture(self.root, self._outcomes(lambda e: e["seeds"][:1]))
        cells, _ = paired(fx, n_boot=200)
        instrs = {i for e in self.conditions.values() for i in e["instruction_langs"]}
        for bench in rsr.BENCHMARKS:
            for instr in sorted(instrs):
                with self.subTest(benchmark=bench, instr=instr):
                    fam = cells[(cells.benchmark == bench) & (cells.instr == instr)]
                    self.assertGreater(len(fam), 0)
                    np.testing.assert_allclose(
                        fam["paired_p_holm"], sig.holm_adjust(fam["paired_boot_p"]), rtol=1e-5
                    )
        np.testing.assert_allclose(cells["paired_p_bh"], sig.bh_adjust(cells["paired_boot_p"]), rtol=1e-5)

    def test_with_one_seed_per_condition_every_cell_is_preliminary(self):
        fx = Fixture(self.root, self._outcomes(lambda e: e["seeds"][:1]))
        cells, _ = paired(fx, n_boot=200)
        for cond in self.conditions:
            with self.subTest(condition=cond):
                sub = cells[cells.condition == cond]
                self.assertEqual(set(sub["evidence_label"]), {"preliminary"})
                self.assertEqual(set(sub["seed_signs_agree"]), {"one-seed"})

    def test_the_last_registered_seed_can_be_marked_provisional_for_every_condition(self):
        fx = Fixture(self.root, self._outcomes(lambda e: e["seeds"]))
        patterns = [f"{c}/seed{e['seeds'][-1]}" for c, e in self.conditions.items()]
        cells, _ = paired(fx, n_boot=200, provisional=patterns)
        for cond, e in self.conditions.items():
            with self.subTest(condition=cond):
                self.assertEqual(set(cells[cells.condition == cond]["provisional"]), {e["seeds"][-1]})


# ─── Legacy columns and the written table ─────────────────────────────────────


LEGACY_COLUMNS = [
    "condition", "benchmark", "data", "instr", "n_seeds", "n_examples_cond", "n_examples_base",
    "baseline_acc", "cond_acc", "delta_pp", "seed_sigma_pp", "one_sample_t", "one_sample_df",
    "one_sample_p", "welch_t", "welch_df", "welch_p", "z_prop", "prop_z_p",
    "sig_uncorrected_prop_z", "sig_bonferroni_prop_z",
]  # fmt: skip


def fake_stats():
    """Stand-in for scipy.stats: records which tests are called."""
    calls = {"ttest_1samp": 0, "ttest_ind": 0}

    def ttest_1samp(vals, popmean):
        calls["ttest_1samp"] += 1
        return 2.0, 0.2

    def ttest_ind(a, b, equal_var):
        calls["ttest_ind"] += 1
        return 1.0, 0.4

    norm = SimpleNamespace(cdf=lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return SimpleNamespace(ttest_1samp=ttest_1samp, ttest_ind=ttest_ind, norm=norm, calls=calls)


class ItemCountTests(unittest.TestCase):
    def test_item_counts_are_the_per_cell_sizes_of_the_four_benchmarks(self):
        # XNLI carries 5,010 items per cell (the full test split), not 2,505.
        self.assertEqual(sig.N_EXAMPLES, {"sib200": 204, "xnli": 5010, "csqa": 1000, "belebele": 900})

    def test_every_registered_benchmark_has_a_count_and_item_identity_fields(self):
        for bench in rsr.BENCHMARKS:
            with self.subTest(benchmark=bench):
                self.assertIn(bench, sig.N_EXAMPLES)
                self.assertIn(bench, sig.ITEM_ID_FIELDS)
        self.assertEqual(set(sig.BENCH_ORDER), set(rsr.BENCHMARKS))


class LegacyRowTests(unittest.TestCase):
    def _cells(self, seeds, bench="xnli") -> pd.DataFrame:
        rows = []
        for s, acc in zip(seeds, (0.52, 0.54, 0.53)):
            for t in (1, 2):
                rows.append(
                    {"condition": "condition-2-ur-5k", "seed": s, "template": t, "benchmark": bench,
                     "data": "ur", "instr": "ur", "baseline_rep": 0.50, "cond_rep": acc}
                )  # fmt: skip
        return pd.DataFrame(rows)

    def test_the_pooled_test_counts_every_xnli_item(self):
        stats = fake_stats()
        with mock.patch.object(sig, "_scipy_stats", return_value=stats):
            row = sig.legacy_rows(self._cells(["42", "123"])).iloc[0]
        self.assertEqual(row["n_examples_cond"], sig.N_EXAMPLES["xnli"] * 4)
        self.assertEqual(row["n_examples_base"], sig.N_EXAMPLES["xnli"] * 2)
        self.assertEqual(row["n_examples_cond"], 20040)

    def test_a_single_seed_cell_gets_no_seed_variance_test(self):
        stats = fake_stats()
        with mock.patch.object(sig, "_scipy_stats", return_value=stats):
            row = sig.legacy_rows(self._cells(["42"])).iloc[0]
        self.assertEqual(stats.calls["ttest_1samp"], 0)
        self.assertEqual(row["n_seeds"], 1)
        self.assertTrue(math.isnan(row["one_sample_p"]))
        self.assertTrue(math.isnan(row["one_sample_t"]))
        self.assertTrue(math.isnan(row["seed_sigma_pp"]))

    def test_a_multi_seed_cell_gets_the_seed_variance_test(self):
        stats = fake_stats()
        with mock.patch.object(sig, "_scipy_stats", return_value=stats):
            row = sig.legacy_rows(self._cells(["42", "123", "456"])).iloc[0]
        self.assertEqual(stats.calls["ttest_1samp"], 1)
        self.assertEqual(row["one_sample_p"], 0.2)
        self.assertEqual(row["n_seeds"], 3)

    def test_the_module_imports_without_scipy(self):
        # A fresh copy of the script, loaded with scipy made unimportable.
        spec = importlib.util.spec_from_file_location("build_significance_no_scipy", sig.__file__)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.stats": None}):
            spec.loader.exec_module(module)
            self.assertEqual(module.N_EXAMPLES, sig.N_EXAMPLES)
            with self.assertRaises(ImportError):
                module._scipy_stats()


class WrittenTableTests(TempRoot):
    def _run_main(self, seeds=("42", "123"), extra=(), n=None, templates=(1, 2), capture=False):
        cell = ("sib200", "ur", "ur")
        n = sig.N_EXAMPLES["sib200"] if n is None else n
        outcomes = {}
        for t in templates:
            outcomes[(*BASE, t, *cell)] = _first(n // 2, n)
            for k, seed in enumerate(seeds):
                outcomes[("condition-2-ur-5k", seed, t, *cell)] = _first(n // 2 + 20 + 4 * k, n)
        fx = Fixture(self.root / "results", outcomes)
        tables = self.root / "tables"
        tables.mkdir()
        fx.cells().to_csv(tables / "vs_baseline_cells.tsv", sep="\t", index=False)
        out = self.root / "out"
        argv = ["--cells", str(tables / "vs_baseline_cells.tsv"), "--results-root", str(fx.root),
                "--out-dir", str(out), "--n-boot", "500", *extra]  # fmt: skip
        with mock.patch.object(sig, "_scipy_stats", return_value=fake_stats()), \
             mock.patch("builtins.print") as printed:
            sig.main(argv)
        if capture:
            return "\n".join(" ".join(str(a) for a in call.args) for call in printed.call_args_list)
        return out

    def test_existing_columns_keep_their_names_and_order_and_the_new_ones_follow(self):
        out = self._run_main()
        table = pd.read_csv(out / "significance.tsv", sep="\t", dtype={"provisional": str})
        self.assertEqual(list(table.columns[: len(LEGACY_COLUMNS)]), LEGACY_COLUMNS)
        self.assertEqual(list(table.columns[len(LEGACY_COLUMNS) :]), sig.PAIRED_COLUMNS + sig.XNLI_COLUMNS)
        row = table.iloc[0]
        self.assertEqual(row["n_examples_cond"], 204 * 4)
        self.assertEqual(row["paired_n_items"], 204)
        self.assertAlmostEqual(row["paired_delta_pp"], row["delta_pp"], places=2)
        self.assertEqual(row["evidence_label"], "replicated")

    def test_the_per_run_table_is_written_beside_it(self):
        out = self._run_main(extra=["--provisional", "condition-2-ur-5k/seed123"])
        runs = pd.read_csv(out / "significance_paired_runs.tsv", sep="\t", dtype={"seed": str})
        self.assertEqual(list(runs.columns), sig.RUN_COLUMNS)
        self.assertEqual(len(runs), 4)
        self.assertEqual(sorted(set(runs["seed"])), ["123", "42"])
        self.assertEqual(set(runs[runs.seed == "123"]["provisional"]), {"yes"})
        table = pd.read_csv(out / "significance.tsv", sep="\t", dtype={"provisional": str})
        self.assertEqual(table.iloc[0]["provisional"], "123")

    def test_a_single_seed_run_writes_the_preliminary_label(self):
        out = self._run_main(seeds=("42",))
        table = pd.read_csv(out / "significance.tsv", sep="\t", dtype={"provisional": str}, keep_default_na=False)
        self.assertEqual(table.iloc[0]["evidence_label"], "preliminary")
        self.assertEqual(table.iloc[0]["seed_signs_agree"], "one-seed")
        self.assertEqual(table.iloc[0]["one_sample_p"], "")

    def test_a_paired_delta_that_disagrees_with_the_per_cell_delta_is_refused(self):
        keys = {"condition": ["condition-2-ur-5k"], "benchmark": ["sib200"], "data": ["ur"], "instr": ["ur"]}
        agree = pd.DataFrame({**keys, "delta_pp": [10.78], "paired_delta_pp": [10.79]})
        sig.check_paired_against_per_cell(agree)
        differ = pd.DataFrame({**keys, "delta_pp": [10.78], "paired_delta_pp": [11.28]})
        with self.assertRaisesRegex(ValueError, r"paired delta.*condition-2-ur-5k.*10\.78.*11\.28"):
            sig.check_paired_against_per_cell(differ)

    def test_the_delta_check_runs_on_the_merged_table(self):
        with mock.patch.object(sig, "check_paired_against_per_cell") as check:
            self._run_main()
        check.assert_called_once()
        merged = check.call_args.args[0]
        self.assertIn("delta_pp", merged.columns)
        self.assertIn("paired_delta_pp", merged.columns)

    def test_a_per_cell_row_without_paired_statistics_is_refused(self):
        real = sig.build_paired

        def drop_all_rows(*args, **kw):
            cells, runs = real(*args, **kw)
            return cells.iloc[:0], runs

        with mock.patch.object(sig, "build_paired", side_effect=drop_all_rows), \
             self.assertRaisesRegex(ValueError, r"paired statistics cover 0 cells but the per-cell table has 1"):
            self._run_main()

    def test_main_passes_the_pinned_revision_to_every_hub_read(self):
        cell = ("sib200", "ur", "ur")
        n = sig.N_EXAMPLES["sib200"]
        outcomes = {}
        for t in (1, 2):
            outcomes[(*BASE, t, *cell)] = _first(100, n)
            outcomes[("condition-2-ur-5k", "42", t, *cell)] = _first(120, n)
        fx = Fixture(self.root / "results", outcomes)
        table = self.root / "vs_baseline_cells.tsv"
        fx.cells().to_csv(table, sep="\t", index=False)
        seen = []

        def fake_download(repo_id, filename, repo_type=None, revision=None, **_):
            seen.append((filename.rsplit("/", 1)[-1], revision))
            if filename.endswith("vs_baseline_cells.tsv"):
                return str(table)
            return str(fx.root.joinpath(*filename.split("/")[2:]))

        argv = ["--revision", "abc123", "--out-dir", str(self.root / "out"), "--n-boot", "200"]
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download), \
             mock.patch.dict("os.environ", {}, clear=False), mock.patch.object(sig, "_scipy_stats", return_value=fake_stats()), \
             mock.patch("builtins.print"):
            import os

            # Either variable would turn a Hub read into a local one.
            os.environ.pop("PHASE3_TABLES_DIR", None)
            os.environ.pop("PHASE3_RESULTS_ROOT", None)
            sig.main(argv)
        self.assertEqual(len(seen), 5)
        self.assertEqual({rev for _, rev in seen}, {"abc123"})
        self.assertIn("vs_baseline_cells.tsv", [name for name, _ in seen])

    def test_the_item_count_is_checked_when_the_table_is_built(self):
        with self.assertRaisesRegex(ValueError, r"sib200.*100 items.*204"):
            self._run_main(n=100)

    def test_a_table_without_both_registered_templates_is_refused(self):
        with self.assertRaisesRegex(ValueError, r"templates \[1\].*\[1, 2\]"):
            self._run_main(templates=(1,))

    def test_notes_are_printed(self):
        out = self._run_main(extra=["--provisional", "*-20k/seed123"], capture=True)
        self.assertRegex(out, r"note: .*\*-20k/seed123.*no session")


if __name__ == "__main__":
    unittest.main()
