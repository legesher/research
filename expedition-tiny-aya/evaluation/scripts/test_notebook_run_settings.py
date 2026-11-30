"""Unit tests for the per-run settings in the training and evaluation notebooks.

Stdlib unittest; no network, no GPU. Each notebook has two values that must
change for every run (training: ``CONDITION_NAME`` and ``TRAIN_SEEDS``;
evaluation: ``CONDITION`` and ``SEED``). They ship empty, with examples in
comments, and the cell that holds them is the first code cell, so a notebook
run as it is stops within seconds instead of installing packages, training for
hours and uploading a run nobody asked for. These pin: the settings cell comes
before the install cell, it raises while either value is unset, and it runs
once both are filled in.

The second half pins the environment. Every install line in the three
notebooks names exact versions and never upgrades, the versions it names are
the ones the notebook then checks before it spends any GPU time, each
evaluation result file records the environment and the input cache it was
computed from, and a session stops when its input cache holds different token
ids from the one the published sessions read. The evaluation notebook
downloads that cache from one fixed revision of the experiments dataset and
verifies every file, and the README names the same revision.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING = ROOT / "training" / "scripts" / "qlora.ipynb"
EVALUATION = ROOT / "evaluation" / "scripts" / "evaluate.ipynb"
PREPROCESS = ROOT / "evaluation" / "scripts" / "preprocess.ipynb"
NOTEBOOKS = {"training": TRAINING, "evaluation": EVALUATION, "preprocess": PREPROCESS}

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]


def _run(src: str) -> dict:
    ns: dict = {}
    with mock.patch.dict(os.environ, {}, clear=False):
        exec(compile(src, "<settings cell>", "exec"), ns)
    return ns


class RunSettingsTests(unittest.TestCase):
    def _settings(self, path: Path, marker: str) -> tuple[int, int, str]:
        cells = _code_cells(path)
        settings = next(i for i, s in enumerate(cells) if marker in s)
        install = next(i for i, s in enumerate(cells) if s.lstrip().startswith("!pip install"))
        return settings, install, cells[settings]

    def test_training_settings_come_first_and_stop_an_unedited_run(self):
        settings, install, src = self._settings(TRAINING, "CONDITION_NAME = ")
        self.assertEqual(settings, 0, "the training settings cell must be the first code cell")
        self.assertLess(settings, install)
        with self.assertRaisesRegex(ValueError, "CONDITION_NAME is not set"):
            _run(src)
        only_condition = src.replace("CONDITION_NAME = None\n", 'CONDITION_NAME = "condition-2-ur-20k"\n', 1)
        self.assertNotEqual(only_condition, src)
        with self.assertRaisesRegex(ValueError, "TRAIN_SEEDS is not set"):
            _run(only_condition)
        filled = only_condition.replace("TRAIN_SEEDS = []\n", "TRAIN_SEEDS = [456]\n", 1)
        self.assertNotEqual(filled, only_condition)
        with mock.patch("builtins.print"):
            ns = _run(filled)
        self.assertEqual(ns["CONDITION_NAME"], "condition-2-ur-20k")
        self.assertEqual(ns["TRAIN_SEED"], 456)

    def test_training_seeds_must_be_integers(self):
        _, _, src = self._settings(TRAINING, "CONDITION_NAME = ")
        named = src.replace("CONDITION_NAME = None\n", 'CONDITION_NAME = "condition-3-zh-5k"\n', 1)
        for bad in ('["456"]', "[True]", "[]"):
            with self.subTest(seeds=bad), self.assertRaisesRegex(ValueError, "TRAIN_SEEDS is not set"):
                _run(named.replace("TRAIN_SEEDS = []\n", f"TRAIN_SEEDS = {bad}\n", 1))

    def test_evaluation_settings_come_first_and_stop_an_unedited_run(self):
        settings, install, src = self._settings(EVALUATION, "CONDITION = ")
        self.assertEqual(settings, 0, "the evaluation picker cell must be the first code cell")
        self.assertLess(settings, install)
        with self.assertRaisesRegex(ValueError, "CONDITION is not set"):
            _run(src)
        only_condition = src.replace("CONDITION = None\n", 'CONDITION = "condition-3-zh-5k"\n', 1)
        self.assertNotEqual(only_condition, src)
        with self.assertRaisesRegex(ValueError, "SEED is not set"):
            _run(only_condition)
        for seed in ("123", '"none"'):
            with self.subTest(seed=seed):
                ns = _run(only_condition.replace("SEED = None\n", f"SEED = {seed}\n", 1))
                self.assertEqual(ns["CONDITION"], "condition-3-zh-5k")


# ---------------------------------------------------------------------------
# Pinned environment
# ---------------------------------------------------------------------------

INSTALL_RE = re.compile(r"^\s*[!%]?\s*(?:python3?\s+-m\s+)?pip3?\s+install\b(?P<args>.*)$")
EXACT_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[0-9][0-9A-Za-z.+!-]*)$")
UPGRADE_FLAGS = {"-U", "--upgrade", "--pre", "--upgrade-strategy"}
# The packages whose versions every result file has to state.
RECORDED_PACKAGES = {
    "torch", "transformers", "unsloth", "unsloth_zoo", "peft", "bitsandbytes",
    "accelerate", "datasets", "huggingface_hub",
}
# Combining marks, joiners and scripts without spaces: a writer that mangles
# any of these would pass a Latin-only check.
UNICODE_OUTPUTS = [
    "विज्ञान/प्रौद्योगिकी",  # Devanagari with viramas
    "ශ්‍රී ලංකා",  # Sinhala with ZWJ
    "בְּרֵאשִׁית",  # pointed Hebrew
    "الْعَرَبِيَّةُ",  # vocalised Arabic
    "วิทยาศาสตร์",  # Thai
    "科学/技术",  # CJK
]


def _install_lines(path: Path) -> list[str]:
    """Every pip install line in a notebook's code cells, comments excluded."""
    out = []
    for src in _code_cells(path):
        for line in src.splitlines():
            if line.lstrip().startswith("#"):
                continue
            if INSTALL_RE.match(line):
                out.append(line.strip())
    return out


def _install_pins(line: str) -> tuple[dict[str, str], list[str], list[str]]:
    """Split one install line into ({package: version}, flags, unpinned)."""
    match = INSTALL_RE.match(line)
    assert match is not None, line
    pins: dict[str, str] = {}
    flags, unpinned = [], []
    for token in match.group("args").split():
        token = token.strip("'\"")
        if token.startswith("-"):
            flags.append(token)
            continue
        pin = EXACT_PIN_RE.match(token)
        if pin is None or "*" in token:
            unpinned.append(token)
        else:
            pins[pin.group("name")] = pin.group("version")
    return pins, flags, unpinned


def _script(path: Path, name: str) -> str:
    """The body of a ``%%writefile <name>`` cell."""
    for src in _code_cells(path):
        first, _, rest = src.partition("\n")
        if first.strip() == f"%%writefile {name}":
            return rest
    raise AssertionError(f"no %%writefile {name} cell in {path.name}")


def _plain_cells(path: Path) -> str:
    """Every code cell that is plain Python (no cell or line magics), joined."""
    cells = []
    for src in _code_cells(path):
        if src.lstrip().startswith("%%") or any(INSTALL_RE.match(line) for line in src.splitlines()):
            continue
        cells.append(src)
    return "\n\n".join(cells)


def _literal(src: str, name: str):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not assigned a literal")


def _functions(src: str, *names: str) -> str:
    """The source of the named top-level functions, in file order."""
    tree = ast.parse(src)
    found = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [n for n in names if n not in found]
    assert not missing, f"missing function(s): {missing}"
    return "\n\n\n".join(found[n] or "" for n in names)


# Where each notebook keeps the code that checks its environment.
ENVIRONMENT_SOURCES = {
    "training": lambda: _script(TRAINING, "train.py"),
    "evaluation": lambda: _script(EVALUATION, "/kaggle/working/run_eval_single.py"),
    "preprocess": lambda: _plain_cells(PREPROCESS),
}


class _Versions:
    """Stand-in for ``importlib.metadata`` that reports a fixed set."""

    PackageNotFoundError = importlib.metadata.PackageNotFoundError

    def __init__(self, versions: dict[str, str]):
        self.versions = dict(versions)

    def version(self, name: str) -> str:
        if name not in self.versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return self.versions[name]


class InstallPinTests(unittest.TestCase):
    def test_every_install_line_names_exact_versions_and_never_upgrades(self):
        for label, path in NOTEBOOKS.items():
            lines = _install_lines(path)
            self.assertTrue(lines, f"{label}: no pip install line found")
            for line in lines:
                with self.subTest(notebook=label, line=line):
                    pins, flags, unpinned = _install_pins(line)
                    self.assertFalse(UPGRADE_FLAGS & set(flags), f"{label}: install line upgrades: {line}")
                    self.assertFalse(unpinned, f"{label}: unpinned requirement(s) {unpinned} in: {line}")
                    self.assertTrue(pins, f"{label}: install line pins nothing: {line}")

    def test_pin_helper_rejects_what_the_guard_exists_to_catch(self):
        for bad in (
            "!pip install -U unsloth==1.0",
            "!pip install --upgrade unsloth==1.0",
            "!pip install unsloth",
            "!pip install unsloth>=1.0",
            "!pip install unsloth==1.*",
            "!pip install unsloth~=1.0 transformers==5.17.0",
            "%pip install --pre unsloth==1.0",
        ):
            with self.subTest(line=bad):
                _, flags, unpinned = _install_pins(bad)
                self.assertTrue(unpinned or (UPGRADE_FLAGS & set(flags)), bad)
        pins, flags, unpinned = _install_pins("!pip install unsloth==2026.11.12 torch==2.11.0+cu130")
        self.assertEqual((pins, flags, unpinned), ({"unsloth": "2026.11.12", "torch": "2.11.0+cu130"}, [], []))

    def test_the_installed_versions_are_the_checked_versions(self):
        for label, source in ENVIRONMENT_SOURCES.items():
            with self.subTest(notebook=label):
                installed: dict[str, str] = {}
                for line in _install_lines(NOTEBOOKS[label]):
                    installed.update(_install_pins(line)[0])
                src = source()
                self.assertEqual(_literal(src, "PINNED_PACKAGES"), installed, f"{label}: PINNED_PACKAGES and the install line disagree")
                image = _literal(src, "IMAGE_PACKAGES")
                self.assertFalse(set(image) & set(installed), f"{label}: a package is both installed and expected from the image")
                for version in image.values():
                    self.assertRegex(version, r"^[0-9][0-9A-Za-z.+!-]*$")

    def test_gpu_notebooks_check_every_package_the_results_must_record(self):
        for label in ("training", "evaluation"):
            with self.subTest(notebook=label):
                src = ENVIRONMENT_SOURCES[label]()
                checked = set(_literal(src, "PINNED_PACKAGES")) | set(_literal(src, "IMAGE_PACKAGES"))
                self.assertFalse(RECORDED_PACKAGES - checked, f"{label}: not pinned or checked: {sorted(RECORDED_PACKAGES - checked)}")

    def test_check_environment_passes_on_the_pins_and_names_every_mismatch(self):
        for label, source in ENVIRONMENT_SOURCES.items():
            src = source()
            expected = {**_literal(src, "PINNED_PACKAGES"), **_literal(src, "IMAGE_PACKAGES")}
            ns = {
                "PINNED_PACKAGES": _literal(src, "PINNED_PACKAGES"),
                "IMAGE_PACKAGES": _literal(src, "IMAGE_PACKAGES"),
                "importlib": types.SimpleNamespace(metadata=_Versions(expected)),
            }
            exec(_functions(src, "package_versions", "check_environment"), ns)
            with self.subTest(notebook=label, case="pinned"):
                ns["check_environment"]()
            for name in expected:
                with self.subTest(notebook=label, case="moved", package=name):
                    ns["importlib"] = types.SimpleNamespace(metadata=_Versions({**expected, name: "0.0.0"}))
                    with self.assertRaisesRegex(RuntimeError, re.escape(f"{name}: expected {expected[name]}, installed 0.0.0")):
                        ns["check_environment"]()
                with self.subTest(notebook=label, case="missing", package=name):
                    ns["importlib"] = types.SimpleNamespace(metadata=_Versions({k: v for k, v in expected.items() if k != name}))
                    with self.assertRaisesRegex(RuntimeError, re.escape(f"{name}: expected {expected[name]}, installed None")):
                        ns["check_environment"]()

    def test_check_environment_runs_before_any_gpu_work(self):
        for label, landmark in (("training", "FastModel.from_pretrained"), ("evaluation", "load_model()")):
            with self.subTest(notebook=label):
                src = ENVIRONMENT_SOURCES[label]()
                main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
                body = ast.get_source_segment(src, main) or ""
                self.assertIn("check_environment()", body)
                self.assertIn(landmark, body)
                self.assertLess(body.index("check_environment()"), body.index(landmark))
        cells = _code_cells(PREPROCESS)
        check = next(i for i, s in enumerate(cells) if re.search(r"^check_environment\(\)", s, re.M))
        tokenizer = next(i for i, s in enumerate(cells) if "AutoTokenizer.from_pretrained(" in s)
        self.assertLess(check, tokenizer)


class EvaluationProvenanceTests(unittest.TestCase):
    def setUp(self):
        import pandas as pd

        self.pd = pd
        self.src = ENVIRONMENT_SOURCES["evaluation"]()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _rows(self):
        return self.pd.DataFrame(
            [{"text": t, "raw_output": t, "pred": None, "gold": "travel", "correct": False} for t in UNICODE_OUTPUTS]
        )

    def _namespace(self, *functions: str, **extra) -> dict:
        ns = {"json": json, "Path": Path, "pd": self.pd, "hashlib": hashlib, "platform": platform, **extra}
        exec(_functions(self.src, *functions), ns)
        return ns

    def test_summary_and_results_files_both_carry_the_provenance_block(self):
        ns = self._namespace("_atomic_write_json", "save_results")
        marker = {"environment": {"packages": {"torch": "x"}}, "eval_cache": {"files": {}}}
        results = {"summary": {"template1_sib200_data=ur_instr=ur_acc": 0.0}, "parse_failure_rates": {}, "template1_sib200_data=ur_instr=ur": self._rows()}
        summary_path, full_path = self.dir / "s.json", self.dir / "r.json"
        ns["save_results"](results, summary_path, full_path, marker)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        full = json.loads(full_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["provenance"], marker)
        self.assertEqual(full["provenance"], marker)
        self.assertEqual(set(summary), {"provenance", "summary", "parse_failure_rates"})
        self.assertEqual([r["raw_output"] for r in full["template1_sib200_data=ur_instr=ur"]], UNICODE_OUTPUTS)
        for text in UNICODE_OUTPUTS:
            self.assertIn(text, full_path.read_text(encoding="utf-8"), "non-ASCII output must be written as itself, not escaped")

    def test_the_checkpoint_carries_the_provenance_block_too(self):
        rows = self._rows()
        ns = self._namespace(
            "_atomic_write_json", "run_suite",
            BENCHMARKS=["sib200"], EVALUATORS={"sib200": lambda *a, **k: (0.0, rows)},
        )
        marker = {"environment": {"packages": {}}, "eval_cache": {"files": {}}}
        checkpoint = self.dir / "partial.json"
        with mock.patch("builtins.print"):
            results = ns["run_suite"](
                None, None, {"sib200_ur": rows}, ["ur"], ["ur"], ["template1"],
                checkpoint_path=checkpoint, run_provenance=marker,
            )
        self.assertEqual(json.loads(checkpoint.read_text(encoding="utf-8"))["provenance"], marker)
        self.assertIn("template1_sib200_data=ur_instr=ur", results)

    def test_every_json_writer_in_the_script_is_given_the_provenance(self):
        tree = ast.parse(self.src)
        writers = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_atomic_write_json"]
        self.assertGreaterEqual(len(writers), 3, "summary, results and checkpoint writers expected")
        for call in writers:
            with self.subTest(line=call.lineno):
                self.assertIn("run_provenance", ast.unparse(call.args[1]), "a result writer omits the provenance block")
        saves = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"save_results", "run_suite"}]
        self.assertEqual({n.func.id for n in saves}, {"save_results", "run_suite"})  # type: ignore[union-attr]
        for call in saves:
            passed = [ast.unparse(a) for a in call.args] + [ast.unparse(k.value) for k in call.keywords]
            self.assertIn("run_provenance", passed, f"{call.func.id} is called without the provenance")  # type: ignore[union-attr]
        main = ast.get_source_segment(self.src, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")) or ""
        self.assertRegex(main, r"run_provenance = provenance\(")

    def test_provenance_records_the_environment_and_hashes_the_cache_files_read(self):
        cache = self.dir / "datasets"
        cache.mkdir()
        contents = {}
        for i, name in enumerate(("xnli_ur", "csqa_ur", "sib200_ur", "belebele_ur")):
            body = ("\n".join(UNICODE_OUTPUTS[: i + 2]) + "\n").encode("utf-8")
            (cache / f"{name}.jsonl").write_bytes(body)
            contents[f"{name}.jsonl"] = body
        self.assertEqual({n.split("_")[0] for n in contents}, set(_literal(self.src, "BENCHMARKS")))
        (cache / "xnli_en.jsonl").write_bytes(b"not read by this session\n")
        pinned, image = _literal(self.src, "PINNED_PACKAGES"), _literal(self.src, "IMAGE_PACKAGES")
        hub = types.ModuleType("huggingface_hub")
        asked = []

        class HfApi:
            def __init__(self, token=None):
                asked.append(token)

            def model_info(self, repo):
                asked.append(repo)
                if repo == "missing/repo":
                    raise OSError("offline")
                return types.SimpleNamespace(sha="c" * 40)

        hub.HfApi = HfApi
        torch = types.SimpleNamespace(
            version=types.SimpleNamespace(cuda="13.0"),
            cuda=types.SimpleNamespace(get_device_name=lambda index: "Tesla T4"),
        )
        ns = self._namespace(
            "package_versions", "environment", "base_model_revision", "file_sha256", "eval_cache_provenance", "provenance",
            PINNED_PACKAGES=pinned, IMAGE_PACKAGES=image, torch=torch, os=os,
            importlib=types.SimpleNamespace(metadata=_Versions({**pinned, **image})),
            BENCHMARKS=_literal(self.src, "BENCHMARKS"), DATASET_INPUT_DIR=cache,
            ADAPTER_REPO="legesher/language-decoded-lora", ADAPTER_SUBFOLDER="tiny-aya-base/condition-2-ur-5k-seed42",
            BASE_MODEL_REPO="CohereLabs/tiny-aya-base", token="hf_test",
        )
        image_id = "gcr.io/kaggle-gpu-images/python@sha256:" + "a" * 64
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}), mock.patch.dict(os.environ, {"KAGGLE_DOCKER_IMAGE": image_id}):
            block = ns["provenance"](["ur"], "/root/.cache/snapshots/abc/tiny-aya-base/condition-2-ur-5k-seed42")
            ns["BASE_MODEL_REPO"] = "missing/repo"
            self.assertEqual(ns["base_model_revision"](), "unknown (OSError)", "a failed lookup must not cost the session")
            ns["BASE_MODEL_REPO"] = "CohereLabs/tiny-aya-base"
        self.assertEqual(set(block), {"environment", "eval_cache", "model"})
        self.assertEqual(set(block["environment"]), {"python", "cuda", "gpu", "image", "packages"})
        self.assertEqual(block["environment"]["image"], image_id)
        self.assertEqual(block["model"]["base_model"], "CohereLabs/tiny-aya-base")
        self.assertEqual(block["model"]["base_model_revision"], "c" * 40)
        self.assertEqual(asked[:2], ["hf_test", "CohereLabs/tiny-aya-base"])
        self.assertEqual(block["environment"]["packages"], {**pinned, **image})
        self.assertFalse(RECORDED_PACKAGES - set(block["environment"]["packages"]))
        self.assertEqual(block["environment"]["cuda"], "13.0")
        self.assertEqual(block["environment"]["gpu"], "Tesla T4")
        self.assertEqual(block["eval_cache"]["path"], str(cache))
        self.assertEqual(
            block["eval_cache"]["files"],
            {name: {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)} for name, body in contents.items()},
        )
        self.assertIsNone(block["eval_cache"]["manifest"], "a cache without a manifest is recorded as such")
        manifest = {"base_model_revision": "0" * 40, "tokenizer_class": UNICODE_OUTPUTS[0]}
        (cache / "cache_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            self.assertEqual(ns["provenance"](["ur"], "x")["eval_cache"]["manifest"], manifest)
        self.assertEqual(block["model"]["subfolder"], "tiny-aya-base/condition-2-ur-5k-seed42")
        self.assertIn("/snapshots/abc/", block["model"]["loaded_from"])
        json.dumps(block)  # must be serialisable as it is

    def test_a_cache_with_other_token_ids_stops_the_session(self):
        canary = _literal(self.src, "EVAL_CACHE_CANARY")
        self.assertEqual(set(canary), {"dataset", "column", "input_ids"})
        ids = canary["input_ids"]
        self.assertGreater(len(ids), 20)
        self.assertTrue(all(isinstance(i, int) and not isinstance(i, bool) for i in ids))
        ns = self._namespace("check_eval_cache", EVAL_CACHE_CANARY=canary)

        def cache(first_row):
            return {canary["dataset"]: self.pd.DataFrame({canary["column"]: [first_row, [2, 5]]})}

        ns["check_eval_cache"](cache(list(ids)))
        retokenized = ids[:11] + [323] + ids[13:]
        for label, other in (("merged token", retokenized), ("one id changed", ids[:-1] + [ids[-1] + 1]), ("truncated", ids[:-1]), ("empty", [])):
            with self.subTest(case=label), self.assertRaisesRegex(RuntimeError, "input cache"):
                ns["check_eval_cache"](cache(other))
        main = ast.get_source_segment(self.src, next(n for n in ast.parse(self.src).body if isinstance(n, ast.FunctionDef) and n.name == "main")) or ""
        self.assertIn("check_eval_cache(datasets)", main)
        self.assertLess(main.index("check_eval_cache(datasets)"), main.index("load_model()"), "check the cache before the model is downloaded")

    def test_the_refined_extractor_ignores_the_provenance_block(self):
        import reparse_results

        rows = [{"text": t, "template": "template1", "instruction_lang": "ur", "raw_output": "travel", "pred": "travel", "gold": "travel", "correct": True} for t in UNICODE_OUTPUTS]
        base = {"summary": {"template1_sib200_data=ur_instr=ur_acc": 1.0}, "parse_failure_rates": {"template1_sib200_data=ur_instr=ur": 0.0}, "template1_sib200_data=ur_instr=ur": rows}
        with_block = {"provenance": {"environment": {"packages": {"torch": "2.11.0+cu130"}}, "eval_cache": {"files": {"sib200_ur.jsonl": {"sha256": "0" * 64, "bytes": 1}}}}, **base}
        plain_path, block_path = self.dir / "plain_results_template1.json", self.dir / "block_results_template1.json"
        plain_path.write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
        block_path.write_text(json.dumps(with_block, ensure_ascii=False), encoding="utf-8")
        strip = lambda found: [{k: v for k, v in r.items() if k != "file"} for r in found]  # noqa: E731
        plain, block = reparse_results.reparse_file(plain_path), reparse_results.reparse_file(block_path)
        self.assertEqual(len(plain), 1)
        self.assertEqual(strip(block), strip(plain))


STDLIB_MODULES = {"hashlib", "importlib", "json", "os", "platform", "re", "time", "argparse"}


class NotebookImportTests(unittest.TestCase):
    """The functional tests above run notebook functions with their modules
    handed in, so a missing import would not show there. On Kaggle it is a
    NameError, possibly at the end of a session."""

    def _units(self) -> dict[str, str]:
        setup = next(s for s in _code_cells(EVALUATION) if "def fetch_eval_cache" in s)
        return {
            "evaluation script": ENVIRONMENT_SOURCES["evaluation"](),
            "evaluation session setup": setup,
            "training script": ENVIRONMENT_SOURCES["training"](),
            "preprocess": _plain_cells(PREPROCESS),
        }

    def test_every_standard_module_a_notebook_uses_is_imported_there(self):
        for label, src in self._units().items():
            tree = ast.parse(src)
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported |= {(a.asname or a.name).split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    imported |= {a.asname or a.name for a in node.names}
            used = {
                n.value.id for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in STDLIB_MODULES
            }
            with self.subTest(unit=label):
                self.assertTrue(used, f"{label}: expected to use at least one standard module")
                self.assertFalse(used - imported, f"{label}: used but never imported: {sorted(used - imported)}")


class _Tensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def to(self, device):
        return self


class EvaluationScriptEndToEndTests(unittest.TestCase):
    """Run the whole of run_eval_single.py, main() included, on stand-ins for
    torch, unsloth, Kaggle and the Hub. A changed signature with a stale call
    site, or a block that cannot be serialised, fails here in a second instead
    of at the end of a GPU session."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.working = self.root / "working"
        self.cache = self.root / "cache"
        self.working.mkdir()
        self.cache.mkdir()
        self.src = ENVIRONMENT_SOURCES["evaluation"]()
        self.assertIn("/kaggle/working", self.src)
        self.script = self.root / "run_eval_single.py"
        self.script.write_text(self.src.replace("/kaggle/working", str(self.working)), encoding="utf-8")
        self.canary = _literal(self.src, "EVAL_CACHE_CANARY")
        self.pins = {**_literal(self.src, "PINNED_PACKAGES"), **_literal(self.src, "IMAGE_PACKAGES")}

    def _write_cache(self, canary_ids):
        fields = {
            "xnli": {"premise": UNICODE_OUTPUTS[0], "hypothesis": UNICODE_OUTPUTS[1], "gold": "neutral"},
            "csqa": {"stem": UNICODE_OUTPUTS[2], "gold": "A"},
            "sib200": {"text": UNICODE_OUTPUTS[3], "gold": "science/technology"},
            "belebele": {"flores_passage": UNICODE_OUTPUTS[4], "question": UNICODE_OUTPUTS[5], "gold": "A"},
        }
        langs = ["en", "zh", "es", "ur"]
        for bench in _literal(self.src, "BENCHMARKS"):
            for data_lang in langs:
                lines = []
                for i in range(3):
                    row = dict(fields[bench])
                    for template in ("template1", "template2"):
                        for lang in langs:
                            is_canary = (f"{bench}_{data_lang}", f"input_ids_{template}_{lang}", i) == (self.canary["dataset"], self.canary["column"], 0)
                            ids = canary_ids if is_canary else [2, 3 + i, 4]
                            row[f"prompt_{template}_{lang}"] = "x"
                            row[f"input_ids_{template}_{lang}"] = ids
                            row[f"attention_mask_{template}_{lang}"] = [1] * len(ids)
                    lines.append(json.dumps(row, ensure_ascii=False))
                (self.cache / f"{bench}_{data_lang}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _stubs(self) -> dict:
        snapshot = str(self.root / "snapshots" / ("d" * 40))

        torch = types.ModuleType("torch")
        torch.float16, torch.long = "float16", "long"
        torch.manual_seed = lambda seed: None
        torch.tensor = lambda rows, dtype=None: _Tensor(rows)
        torch.no_grad = lambda: mock.MagicMock()
        torch.version = types.SimpleNamespace(cuda="13.0")
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: True, manual_seed_all=lambda seed: None, set_device=lambda index: None,
            device_count=lambda: 1, current_device=lambda: 0, get_device_name=lambda index: "Tesla T4",
        )

        class Model:
            def parameters(self):
                return iter([types.SimpleNamespace(device="cuda:0")])

            def eval(self):
                return None

            def generate(self, input_ids=None, attention_mask=None, **kwargs):
                return [row + [7, 8] for row in input_ids.rows]

        class Tokenizer:
            pad_token, eos_token, pad_token_id, eos_token_id, padding_side = None, "</s>", 0, 1, "right"

            def decode(self, ids, skip_special_tokens=True):
                return " A\n" + UNICODE_OUTPUTS[1]

        unsloth = types.ModuleType("unsloth")
        unsloth.FastLanguageModel = types.SimpleNamespace(
            from_pretrained=lambda **kwargs: (Model(), Tokenizer()), for_inference=lambda model: None
        )
        secrets = types.ModuleType("kaggle_secrets")
        secrets.UserSecretsClient = lambda: types.SimpleNamespace(get_secret=lambda name: "hf_test")
        hub = types.ModuleType("huggingface_hub")
        hub.login = lambda token=None: None
        hub.snapshot_download = lambda **kwargs: snapshot
        hub.HfApi = lambda token=None: types.SimpleNamespace(model_info=lambda repo: types.SimpleNamespace(sha="b" * 40))
        tqdm = types.ModuleType("tqdm")
        tqdm.tqdm = lambda iterable, **kwargs: iterable
        return {"torch": torch, "unsloth": unsloth, "kaggle_secrets": secrets, "huggingface_hub": hub, "tqdm": tqdm}

    def _run(self, *argv: str, versions: dict | None = None):
        versions = self.pins if versions is None else versions
        real = importlib.metadata.version
        with mock.patch.dict(sys.modules, self._stubs()), \
                mock.patch.dict(os.environ, {"KAGGLE_DATASET_INPUT_DIR": str(self.cache)}), \
                mock.patch.object(sys, "argv", ["run_eval_single.py", *argv]), \
                mock.patch.object(importlib.metadata, "version", lambda name: versions[name] if name in versions else real(name)), \
                mock.patch("builtins.print"):
            runpy.run_path(str(self.script), run_name="__main__")

    def test_a_session_runs_to_the_end_and_every_file_carries_its_provenance(self):
        self._write_cache(self.canary["input_ids"])
        self._run("--condition", "condition-2-ur-5k", "--seed", "42", "--template", "template1", "--n_samples", "2")
        stem = "condition-2-ur-5k_seed42_smoke2"
        written = {p.name for p in self.working.iterdir()}
        self.assertEqual(written, {f"{stem}_{kind}_template1.json" for kind in ("summary", "results", "partial")})
        blocks = []
        for name in sorted(written):
            data = json.loads((self.working / name).read_text(encoding="utf-8"))
            self.assertIn("provenance", data, name)
            blocks.append(data["provenance"])
        self.assertEqual(blocks[0], blocks[1])
        self.assertEqual(blocks[1], blocks[2])
        block = blocks[0]
        self.assertEqual(block["environment"]["packages"], self.pins)
        self.assertEqual(block["model"]["subfolder"], "tiny-aya-base/condition-2-ur-5k-seed42")
        self.assertIn("d" * 40, block["model"]["loaded_from"], "the adapter snapshot commit belongs in the record")
        self.assertEqual(block["model"]["base_model_revision"], "b" * 40)
        self.assertEqual(set(block["eval_cache"]["files"]), {f.name for f in self.cache.iterdir()})
        results = json.loads((self.working / f"{stem}_results_template1.json").read_text(encoding="utf-8"))
        cells = [k for k, v in results.items() if isinstance(v, list)]
        self.assertEqual(len(cells), 4 * 2 * len(_literal(self.src, "BENCHMARKS")))
        self.assertEqual(results["template1_csqa_data=ur_instr=ur"][0]["raw_output"], "A\n" + UNICODE_OUTPUTS[1])

    def test_the_baseline_runs_with_no_adapter_and_no_template(self):
        self._write_cache(self.canary["input_ids"])
        self._run("--condition", "baseline", "--seed", "none", "--n_samples", "1")
        summary = json.loads((self.working / "baseline_seednone_smoke1_summary_all.json").read_text(encoding="utf-8"))
        self.assertIsNone(summary["provenance"]["model"]["subfolder"])
        self.assertEqual(summary["provenance"]["model"]["loaded_from"], summary["provenance"]["model"]["base_model"])

    def test_a_wrong_environment_or_cache_stops_the_session_before_anything_is_written(self):
        self._write_cache(self.canary["input_ids"])
        moved = {**self.pins, "torch": "0.0.0"}
        with self.assertRaisesRegex(RuntimeError, "torch: expected"):
            self._run("--condition", "condition-2-ur-5k", "--seed", "42", "--template", "template1", versions=moved)
        self._write_cache(self.canary["input_ids"][:-1])
        with self.assertRaisesRegex(RuntimeError, "input cache"):
            self._run("--condition", "condition-2-ur-5k", "--seed", "42", "--template", "template1")
        self.assertEqual(list(self.working.iterdir()), [])


class PublishedInputCacheTests(unittest.TestCase):
    """The evaluation notebook downloads one published input cache at a fixed
    revision and verifies each file, so no session depends on what happens to
    be attached to the notebook."""

    def setUp(self):
        self.cells = _code_cells(EVALUATION)
        self.index = next(i for i, s in enumerate(self.cells) if "def fetch_eval_cache" in s)
        self.src = self.cells[self.index]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _expected_files(self) -> set[str]:
        import refresh_seed_results

        script = ENVIRONMENT_SOURCES["evaluation"]()
        benchmarks = _literal(script, "BENCHMARKS")
        langs = {lang for entry in refresh_seed_results.load_eval_matrix(EVALUATION).values() for lang in entry["dataset_langs"]}
        return {f"{b}_{lang}.jsonl" for b in benchmarks for lang in langs}

    def test_the_cache_is_pinned_to_a_commit_and_covers_every_file_the_sessions_read(self):
        revision = _literal(self.src, "EVAL_CACHE_REVISION")
        self.assertRegex(revision, r"^[0-9a-f]{40}$", "pin a full commit id, never a branch name")
        self.assertNotEqual(set(revision), {"0"}, "the placeholder revision was never replaced")
        hashes = _literal(self.src, "EVAL_CACHE_SHA256")
        self.assertEqual(set(hashes), self._expected_files())
        for name, digest in hashes.items():
            with self.subTest(file=name):
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(len(set(hashes.values())), len(hashes), "two files share one hash")

    def test_the_readme_says_how_to_download_the_cache_at_the_same_revision(self):
        readme = (ROOT / "evaluation" / "README.md").read_text(encoding="utf-8")
        start = readme.index("\n## Input cache\n")
        section = readme[start : readme.index("\n## ", start + 1)]
        revision = _literal(self.src, "EVAL_CACHE_REVISION")
        self.assertEqual(set(re.findall(r"\b[0-9a-f]{40}\b", section)), {revision}, "the README and the notebook name different revisions")
        self.assertIn(_literal(self.src, "EVAL_CACHE_REPO"), section)
        self.assertIn(_literal(self.src, "EVAL_CACHE_PATH"), section)
        for needed in ("hf download", "snapshot_download(", "KAGGLE_DATASET_INPUT_DIR", "cache_manifest.json"):
            self.assertIn(needed, section, f"the Input cache section no longer shows {needed}")

    def test_setup_runs_after_the_install_and_reads_nothing_attached(self):
        install = next(i for i, s in enumerate(self.cells) if s.lstrip().startswith("!pip install"))
        launcher = next(i for i, s in enumerate(self.cells) if "run_eval_single.py" in s and "subprocess.Popen" in s)
        self.assertLess(install, self.index, "the download uses the pinned huggingface_hub")
        self.assertLess(self.index, launcher)
        self.assertNotIn("/kaggle/input", self.src, "the cache must not come from whatever is attached")
        self.assertRegex(self.src, r'(?m)^cache_dir = fetch_eval_cache\(\)$')
        self.assertRegex(self.src, r'(?m)^os\.environ\["KAGGLE_DATASET_INPUT_DIR"\] = str\(cache_dir\)$')

    def test_fetch_verifies_every_file_and_names_what_differs(self):
        root = Path(self.tmp.name) / "snapshot"
        path_in_repo = _literal(self.src, "EVAL_CACHE_PATH")
        cache = root / path_in_repo
        cache.mkdir(parents=True)
        names = sorted(self._expected_files())
        hashes = {}
        for i, name in enumerate(names):
            body = (f"{i}\n" + "\n".join(UNICODE_OUTPUTS) + "\n").encode("utf-8")
            (cache / name).write_bytes(body)
            hashes[name] = hashlib.sha256(body).hexdigest()
        calls = []

        def snapshot_download(**kwargs):
            calls.append(kwargs)
            return str(root)

        ns = {
            "hashlib": hashlib, "Path": Path, "snapshot_download": snapshot_download,
            "EVAL_CACHE_REPO": _literal(self.src, "EVAL_CACHE_REPO"), "EVAL_CACHE_PATH": path_in_repo,
            "EVAL_CACHE_REVISION": _literal(self.src, "EVAL_CACHE_REVISION"), "EVAL_CACHE_SHA256": hashes,
        }
        exec(_functions(self.src, "file_sha256", "fetch_eval_cache"), ns)
        self.assertEqual(ns["fetch_eval_cache"](), cache)
        self.assertEqual(calls[0], {
            "repo_id": "legesher/language-decoded-experiments", "repo_type": "dataset",
            "revision": ns["EVAL_CACHE_REVISION"], "allow_patterns": [f"{path_in_repo}/*"],
        })
        changed, missing = names[0], names[-1]
        (cache / changed).write_bytes((cache / changed).read_bytes() + b" ")
        (cache / missing).unlink()
        with self.assertRaises(RuntimeError) as raised:
            ns["fetch_eval_cache"]()
        message = str(raised.exception)
        self.assertIn(f"{changed}: SHA-256 differs", message)
        self.assertIn(f"{missing}: missing", message)
        for untouched in names[1:-1]:
            self.assertNotIn(f"  {untouched}:", message)


class PreprocessPinTests(unittest.TestCase):
    def setUp(self):
        self.src = _plain_cells(PREPROCESS)

    def test_the_tokenizer_is_loaded_from_a_fixed_revision(self):
        revision = _literal(self.src, "BASE_MODEL_REVISION")
        self.assertRegex(revision, r"^[0-9a-f]{40}$", "pin a full commit id, never a branch name")
        loads = [
            n for n in ast.walk(ast.parse(self.src))
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "AutoTokenizer.from_pretrained"
        ]
        self.assertEqual(len(loads), 1)
        self.assertEqual({k.arg: ast.unparse(k.value) for k in loads[0].keywords}.get("revision"), "BASE_MODEL_REVISION")

    def test_preprocess_and_evaluation_expect_the_same_cache(self):
        self.assertEqual(
            _literal(self.src, "EVAL_CACHE_CANARY"),
            _literal(ENVIRONMENT_SOURCES["evaluation"](), "EVAL_CACHE_CANARY"),
            "the cache the preprocess notebook accepts must be the one the evaluation notebook accepts",
        )

    def test_a_cache_built_with_other_token_ids_is_refused(self):
        import pandas as pd

        canary = _literal(self.src, "EVAL_CACHE_CANARY")
        ns: dict = {"EVAL_CACHE_CANARY": canary}
        exec(_functions(self.src, "check_eval_cache"), ns)
        ids = canary["input_ids"]
        ns["check_eval_cache"]({canary["dataset"]: pd.DataFrame({canary["column"]: [list(ids)]})})
        with self.assertRaisesRegex(RuntimeError, "input cache"):
            ns["check_eval_cache"]({canary["dataset"]: pd.DataFrame({canary["column"]: [ids[:11] + [323] + ids[13:]]})})
        cell = next(s for s in _code_cells(PREPROCESS) if re.search(r"^\s*check_eval_cache\(", s, re.M))
        check = re.search(r"^\s*check_eval_cache\(", cell, re.M)
        write = re.search(r"^\s*prepared_dataframe\.to_json\(", cell, re.M)
        manifest = re.search(r"^\s*write_cache_manifest\(", cell, re.M)
        self.assertTrue(check and write and manifest, "the check, the write loop and the manifest belong in one cell")
        assert check and write and manifest
        self.assertLess(check.start(), write.start(), "check the token ids before any prompt file is written")
        self.assertLess(write.start(), manifest.start(), "describe the cache only after it is written")

    def test_the_manifest_names_the_environment_the_revision_and_every_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            bodies = {}
            for i, name in enumerate(("sib200_ur.jsonl", "csqa_zh.jsonl")):
                bodies[name] = ("\n".join(UNICODE_OUTPUTS[i:]) + "\n").encode("utf-8")
                (out / name).write_bytes(bodies[name])
            pinned, image = _literal(self.src, "PINNED_PACKAGES"), _literal(self.src, "IMAGE_PACKAGES")
            ns = {
                "json": json, "hashlib": hashlib, "platform": platform, "Path": Path,
                "PINNED_PACKAGES": pinned, "IMAGE_PACKAGES": image,
                "BASE_MODEL": "CohereLabs/tiny-aya-base", "BASE_MODEL_REVISION": _literal(self.src, "BASE_MODEL_REVISION"),
                "importlib": types.SimpleNamespace(metadata=_Versions({**pinned, **image})),
            }
            exec(_functions(self.src, "package_versions", "file_sha256", "write_cache_manifest"), ns)
            tokenizer = type("CohereTokenizer", (), {})()
            with mock.patch("builtins.print"):
                path = ns["write_cache_manifest"](out, tokenizer)
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(manifest["base_model_revision"], ns["BASE_MODEL_REVISION"])
            self.assertEqual(manifest["tokenizer_class"], "CohereTokenizer")
            self.assertEqual(manifest["packages"], {**pinned, **image})
            self.assertEqual(
                manifest["files"],
                {name: {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)} for name, body in bodies.items()},
            )
            self.assertNotIn(Path(path).name, manifest["files"], "the manifest must not list itself")


if __name__ == "__main__":
    unittest.main()
