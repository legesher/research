# Evaluation Pipeline

Per-condition benchmark evaluation across 4 dataset languages (en, zh, es, ur) and 4 benchmarks, with prompt-template ablation and per-condition instruction-language matrices. Each fine-tuned condition has one or more registered training seeds; evals are run per `(condition, seed)`.

## Contents

- `scripts/preprocess.ipynb`: Builds the input cache (benchmark rows, prompts and their token ids). The cache every session reads is published on Hugging Face, so this notebook is not part of a normal run; see [Input cache](#input-cache)
- `scripts/evaluate.ipynb`: Runs the eval suite against a configured `(condition, seed)` (dual-GPU, template-split)
- `scripts/rescore_xnli.py`: One-time XNLI re-scoring correction script (legacy)
- `requirements.txt`: Python dependencies of the analysis scripts. The notebooks pin their own, see [Pinned environment](#pinned-environment)
- `scripts/test_*.py`: Stdlib `unittest` suite for the analysis scripts. Run from the repository root with `HF_HUB_OFFLINE=1 python -m unittest discover -s expedition-tiny-aya/evaluation/scripts -p 'test_*.py' -v` (`huggingface_hub` and `pandas` must be installed); CI runs the same command in `.github/workflows/tests.yml`

Results are stored on HuggingFace, not in this directory.

## Benchmark Suite

| Benchmark    | What It Measures                                                  | Dataset Languages |
| ------------ | ----------------------------------------------------------------- | ----------------- |
| **XNLI**     | Natural language inference (entailment / contradiction / neutral) | en, zh, es, ur    |
| **X-CSQA**   | Commonsense reasoning (5-way multiple choice)                     | en, zh, es, ur    |
| **SIB-200**  | Topic classification (7-way concrete categories)                  | en, zh, es, ur    |
| **Belebele** | Reading comprehension (4-way multiple choice)                     | en, zh, es, ur    |

## Per-Condition Eval Matrix

The preprocessing notebook caches all 4 dataset languages × 4 instruction-language prompts × 2 templates per row. The eval notebook then selects a subset per condition. Each fine-tune is identified by `(condition, seed)`; you run one Kaggle session per pair.

| Condition | Seeds | Dataset langs | Instruction langs | Cells per (condition, seed) | Adapters on HF | Eval results on HF |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (no FT) | n/a | en, zh, es, ur | en, zh, es, ur | **128** | [base model](https://huggingface.co/CohereLabs/tiny-aya-base) | [results](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/baseline/seednone) |
| condition-1-en-5k | 42, 123, 456 | en, zh, es, ur | en, zh, es, ur | **128** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-5k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-5k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-5k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-5k/seed456) |
| condition-1-en-20k | 42, 123, 456 | en, zh, es, ur | en, zh, es, ur | **128** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-20k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-20k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-1-en-20k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-20k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-20k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-1-en-20k/seed456) |
| condition-2-zh-5k | 42, 123, 456 | en, zh, es, ur | en, zh | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-5k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-5k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-5k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-5k/seed456) |
| condition-2-zh-20k | 42, 123, 456 | en, zh, es, ur | en, zh | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-20k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-20k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-zh-20k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-20k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-20k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-zh-20k/seed456) |
| condition-2-es-5k | 42, 123, 456 | en, zh, es, ur | en, es | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-5k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-5k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-5k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-5k/seed456) |
| condition-2-es-20k | 42, 123, 456 | en, zh, es, ur | en, es | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-20k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-20k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-es-20k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-20k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-20k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-es-20k/seed456) |
| condition-2-ur-5k | 42, 123, 456 | en, zh, es, ur | en, ur | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-5k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-5k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-5k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-5k/seed456) |
| condition-2-ur-20k | 42, 123, 456 | en, zh, es, ur | en, ur | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-20k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-20k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-2-ur-20k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-20k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-20k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-2-ur-20k/seed456) |
| condition-3-zh-5k | 42, 123, 456 | en, zh, es, ur | en, zh | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-3-zh-5k-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-3-zh-5k-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-3-zh-5k-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-3-zh-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-3-zh-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-3-zh-5k/seed456) |
| condition-5-zh-5k | 42, 123, 456 | en, zh, es, ur | en, zh | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-zh-5k-c4ai-aya-expanse-32b-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-zh-5k-c4ai-aya-expanse-32b-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-zh-5k-c4ai-aya-expanse-32b-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-zh-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-zh-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-zh-5k/seed456) |
| condition-5-es-5k | 42, 123, 456 | en, zh, es, ur | en, es | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-es-5k-c4ai-aya-expanse-32b-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-es-5k-c4ai-aya-expanse-32b-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-es-5k-c4ai-aya-expanse-32b-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-es-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-es-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-es-5k/seed456) |
| condition-5-ur-5k | 42, 123, 456 | en, zh, es, ur | en, ur | **64** | [42](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-ur-5k-c4ai-aya-expanse-32b-seed42) · [123](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-ur-5k-c4ai-aya-expanse-32b-seed123) · [456](https://huggingface.co/legesher/language-decoded-lora/tree/main/tiny-aya-base/condition-5-ur-5k-c4ai-aya-expanse-32b-seed456) | [42](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-ur-5k/seed42) · [123](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-ur-5k/seed123) · [456](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/main/phase3/conditions/condition-5-ur-5k/seed456) |

Cells per `(condition, seed)` = 4 benchmarks × 2 templates × dataset-langs × instruction-langs.

Every condition is evaluated at three seeds: 42, 123 and 456. The last two columns link to each `(condition, seed)` folder on Hugging Face: the trained adapter and the uploaded evaluation results. All 36 adapters and all 37 results folders are on `main` as of 1 December 2026, so every link resolves. For a seed added later, a link works once that adapter or those results are on `main`; until then it returns a 404, and a session whose adapter is not there yet fails to load in the eval notebook. `scripts/refresh_seed_results.py status` reports which sessions are complete, and [Running a new seed](#running-a-new-seed) shows how to run a new one.

**Rule for condition-2/3/5:** instruction language is always English OR the model's trained-on language, regardless of which dataset language we're evaluating against. A condition-2-ur model evaluated on `xnli_zh` gets either English or Urdu instructions, never Chinese — the model wasn't trained to follow Chinese instructions in that condition.

**Adapter locations.** All non-baseline adapters live in one HF repo, `legesher/language-decoded-lora`, organized by base model and condition+seed. The tree below is the layout on `main`, and the adapter links in the table above lead to each folder:

```text
legesher/language-decoded-lora/
└── tiny-aya-base/
    ├── condition-1-en-5k-seed{42,123,456}/
    ├── condition-1-en-20k-seed{42,123,456}/
    ├── condition-2-{zh,es,ur}-5k-seed{42,123,456}/
    ├── condition-2-{zh,es,ur}-20k-seed{42,123,456}/
    ├── condition-3-zh-5k-seed{42,123,456}/
    └── condition-5-{es,zh,ur}-5k-c4ai-aya-expanse-32b-seed{42,123,456}/
```

**Naming rule.** An adapter folder is `{data config}-seed{seed}`, where `{data config}` is the `legesher/language-decoded-data` config the adapter was trained on. That is the name the training notebook uploads under (`{CONDITION_NAME}-seed{seed}`), so the eval template finds a new seed without a rename. The data config is the condition key itself, except for condition 5, whose configs carry the generator model (`-c4ai-aya-expanse-32b`). Folders under `legesher/language-decoded-experiments` use the condition key alone (`phase3/conditions/condition-5-zh-5k/`). The cond-3 folders were named `condition-3-zh-5k-native-code-seed{42,123}` until October 2026; the LoRA repo's `MANIFEST.md` records the rename. `test_refresh_seed_results.py` checks every registered template against this rule.

The eval script loads each adapter via `FastLanguageModel.from_pretrained(model_name=LORA_REPO, subfolder=<path>)`. For `baseline`, no subfolder; it loads `CohereLabs/tiny-aya-base` directly.

**Seeds and statistical reporting.** Every condition is evaluated at all three seeds and reported as mean ± std. The seed-123 sessions of the 20k, cond-3 and cond-5 conditions (October 2026) and their seed-456 sessions (November 2026) were evaluated in later software environments than the seed-42 sessions; the dataset card on Hugging Face describes each. The generated tables carry a `provisional` column that names the seed-123 sessions of those eight conditions (see [`analysis/WHEN_REPORTED_NUMBERS_CHANGE.md`](../analysis/WHEN_REPORTED_NUMBERS_CHANGE.md)). `scripts/refresh_seed_results.py status` lists the current state per session. Aggregation happens offline from the per-`(condition, seed)` summary JSONs.

## Prompt Templates

The preprocessing notebook caches two prompt templates for ablation tests:

| Template    | Benchmarks                      | Notes                                               |
| ----------- | ------------------------------- | --------------------------------------------------- |
| `template1` | Belebele, SIB-200, X-CSQA, XNLI | Baseline wording                                    |
| `template2` | Belebele, SIB-200, X-CSQA, XNLI | Light rephrasing of template1 for sensitivity check |

Each template has English, Spanish, Urdu, and Chinese wording for the same benchmark structure. Template 2 is a slight natural rephrasing of Template 1, intended to test whether small prompt wording changes affect model performance.

Prompts are cached per-instruction-language as columns: `prompt_{template_id}_{instruction_lang}` plus matching `input_ids_*` / `attention_mask_*`. The eval notebook reads only the instruction-language subset configured for each condition.

## Input cache

Every evaluation session reads the same input: the benchmark rows, the prompts built from them, and the token ids of each prompt. It is published once, on Hugging Face, and never rebuilt for a new session.

| | |
| --- | --- |
| Where | [`legesher/language-decoded-experiments`](https://huggingface.co/datasets/legesher/language-decoded-experiments/tree/97bf32ed12bc6dff096f3427a0c078a5c49ed1e3/phase3/eval-cache), folder `phase3/eval-cache/` |
| Revision | `97bf32ed12bc6dff096f3427a0c078a5c49ed1e3` |
| Files | 16 JSONL files, one per benchmark and dataset language (`xnli_en.jsonl` ... `belebele_ur.jsonl`), about 305 MB in total, plus `cache_manifest.json` with the SHA-256 of each file |
| Per row | The benchmark's own fields, the normalised `gold` label, and for each of the two templates and four instruction languages a `prompt_*`, `input_ids_*` and `attention_mask_*` column |

**Why it is fixed.** The model generates from the cached token ids, and the ids depend on the transformers version and on the base-model revision the tokenizer is loaded from. The same prompt text can be cached as different ids, and a session evaluated on a different cache is not comparable with the published ones.

**In the notebook, nothing to do.** The session-setup cell of `evaluate.ipynb` downloads the folder at the revision above, checks every file against its SHA-256, and sets `KAGGLE_DATASET_INPUT_DIR`. Nothing is attached to the Kaggle notebook. A file that is missing or differs stops the session before the model is downloaded.

**Downloading it yourself.** The dataset is public, so no token is needed:

```sh
hf download legesher/language-decoded-experiments --repo-type dataset \
  --revision 97bf32ed12bc6dff096f3427a0c078a5c49ed1e3 \
  --include "phase3/eval-cache/*" --local-dir ./language-decoded-experiments
```

or in Python:

```python
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot = snapshot_download(
    repo_id="legesher/language-decoded-experiments",
    repo_type="dataset",
    revision="97bf32ed12bc6dff096f3427a0c078a5c49ed1e3",
    allow_patterns=["phase3/eval-cache/*"],
)
cache_dir = Path(snapshot) / "phase3" / "eval-cache"
```

**Using it outside the notebook.** Each file is JSON Lines, one row per benchmark item, so any evaluation code can read the prompts or the token ids directly. `run_eval_single.py` itself reads the folder named by `KAGGLE_DATASET_INPUT_DIR`; it also reads its Hugging Face token from Kaggle Secrets, so it runs on Kaggle as written.

```python
import pandas as pd

rows = pd.read_json(cache_dir / "csqa_en.jsonl", lines=True)
rows.loc[0, "prompt_template1_en"]     # the prompt text
rows.loc[0, "input_ids_template1_en"]  # the token ids the model is given
rows.loc[0, "gold"]                    # the expected answer
```

**Checking a copy.** Compare each file's SHA-256 with `cache_manifest.json` in the same folder, or with `EVAL_CACHE_SHA256` in the notebook's session-setup cell. `run_eval_single.py` also compares the first X-CSQA row's token ids with a value held in the script, and every result file written since the `provenance` block was added records the hash of each cache file it read.

<details>
<summary>Rebuilding the cache (not part of a normal run)</summary>

`preprocess.ipynb` is the code that built the cache. It fixes the package versions and the base-model revision, checks the token ids of one known row against the published cache before it tokenizes the rest, and writes `cache_manifest.json` next to the 16 files. That one-row check catches a tokenizer that behaves differently; the full check is the per-file SHA-256 in `evaluate.ipynb`. Rebuild only when the notebook itself has to change (a new benchmark or prompt); then publish the new folder, update `EVAL_CACHE_REVISION` and `EVAL_CACHE_SHA256` in `evaluate.ipynb` and the revision in this section, and re-evaluate every session that will be compared with the new ones.

1. Create a Kaggle Notebook from `scripts/preprocess.ipynb`, set the accelerator to CPU, turn **Internet on** (the notebook downloads the benchmarks from Hugging Face), and add `HF_TOKEN` to Kaggle Secrets.
2. **Save Version** → **Save & Run All (Commit)**. The output is under `eval_unsloth_artifacts/datasets/` in the saved version.

</details>

## Kaggle Workflow

One Kaggle session per `(condition, seed)`. The notebook downloads its own input (see [Input cache](#input-cache)), so the only things to set are the accelerator, the internet switch, the `HF_TOKEN` secret, and the two values in the first cell.

### Pinned environment

The three notebooks (`preprocess.ipynb`, `evaluate.ipynb`, and `qlora.ipynb` under `training/scripts/`) install exact package versions, with no `-U`, and compare them with what is installed:

- `PINNED_PACKAGES` in each notebook lists the versions its install line installs. `IMAGE_PACKAGES` lists the versions expected from the Kaggle image, which the install line does not touch (torch for evaluation and training, pandas for preprocess).
- `check_environment()` compares both lists with what is installed and raises, naming each package that differs. In `preprocess.ipynb` it runs before anything is downloaded. In `evaluate.ipynb` it runs at the start of each of the two evaluation processes, before the model is downloaded: both exit within seconds and no result file is written, but the notebook itself goes on to its last cell, so read the log. In `qlora.ipynb` it runs at the start of `train.py`, after the corpus has been tokenized and before training.
- A Kaggle notebook keeps the image it was created on (Session options, Environment, **Pin to original environment**). A notebook created after Kaggle's image has moved gets the newer image and fails the check on `IMAGE_PACKAGES`. Run the session in a notebook that was created on the pinned image (copy one, rather than creating a new one), or change the pin as described next.
- To change a pin, edit the install line and `PINNED_PACKAGES` together (`test_notebook_run_settings.py` fails if they disagree), then run a smoke session of one published adapter (`N_SAMPLES = 50`) and compare it with `compare_stack_drift.py`. Keep the new pin only if the report says no drift; otherwise the sessions on the old pin have to be re-evaluated before they are compared with new ones.

Every `_summary_*.json`, `_results_*.json` and checkpoint file the evaluation writes carries a `provenance` block:

| Key | Holds |
| --- | --- |
| `environment` | Python version, CUDA version, GPU name, the Kaggle image (`KAGGLE_DOCKER_IMAGE`, `null` outside Kaggle), and the installed version of every package in `PINNED_PACKAGES` and `IMAGE_PACKAGES` |
| `eval_cache` | The cache path (it contains the dataset revision), the SHA-256 and size of each cache file the session read, and the cache's `cache_manifest.json` |
| `model` | The repository, the adapter subfolder, the local path the adapter was loaded from (it contains the adapter repository's commit; for `baseline` it is the base model's repository id), the base model's repository, and the commit of its default branch when the session ran. The base model is not loaded from a fixed revision. |

Sessions published before the block existed do not have it.

### Evaluate (2× T4 GPU)

1. **Create a Kaggle Notebook** from `scripts/evaluate.ipynb`. In the notebook settings, set the accelerator to **GPU T4 ×2** and turn **Internet on** (Session options; Kaggle allows it only on a phone-verified account). Without internet the install, the adapter download and the upload all fail. Add `HF_TOKEN` to Kaggle Secrets, with write access to `legesher/language-decoded-experiments` (the notebook uploads its results there).
2. **Attach nothing.** The session-setup cell downloads the input cache. A cache attached to the notebook is ignored.
3. **Set `CONDITION` and `SEED`** in the first cell, using a seed the comment lists for that condition (`SEED = "none"` for baseline). Leave `N_SAMPLES = None` for a full run; a small number such as `20` makes a few-minute smoke run instead.
4. **Save Version** → **Save & Run All (Commit)**. The run uses the settings saved with the notebook, so check that Internet still shows on first. Kaggle runs the whole notebook in the background, so you can close the tab: it downloads and verifies the input cache, runs both prompt templates in parallel on the two GPUs, and its last cell opens a pull request with the results on `legesher/language-decoded-experiments`.
5. **When the version finishes,** open its log and copy the `HF PR:` link printed at the end. The result files are also in the version's **Output** tab. If the run stopped early, the log shows which cell raised and why.

Repeat for every `(condition, seed)` in the [eval matrix table](#per-condition-eval-matrix): the full sweep is **37 Kaggle sessions**. `refresh_seed_results.py status` shows which are still to run; see [Running a new seed](#running-a-new-seed).

<details>
<summary>What each cell does (for troubleshooting a failed run)</summary>

- **Picker (first cell):** holds `CONDITION`, `SEED` and `N_SAMPLES`. It raises until `CONDITION` and `SEED` are set, so an unedited notebook stops before installing anything. Smoke runs (`N_SAMPLES` set) write files with a `_smoke{N}` infix and upload to `phase3/smoke/`, so they never overwrite a full run.
- **Install cell:** installs the pinned versions. See [Pinned environment](#pinned-environment).
- **Session setup:** downloads `phase3/eval-cache/` from `legesher/language-decoded-experiments` at the fixed revision, checks the SHA-256 of all 16 files, and sets `KAGGLE_DATASET_INPUT_DIR`. `The input cache at ... is not the expected one` lists the files that are missing or differ; a failed download usually means Internet is off.
- **`%%writefile` cell:** writes `run_eval_single.py`, which holds `EVAL_MATRIX` and refuses a seed it does not register. Before it downloads the model it runs two checks, each of which fails within seconds: `The installed packages differ from the pinned evaluation environment` lists the packages that are not at their pinned version, and `The attached input cache is not the one the published sessions read` means `KAGGLE_DATASET_INPUT_DIR` points at some other cache than the one the session-setup cell downloads.
- **Launcher:** starts two processes, GPU 0 running `template1` and GPU 1 running `template2`, streams their logs into the cell output, and prints `=== Both templates done ===` when both finish. Output lands in `/kaggle/working/`:
  - `{condition}_seed{seed}_summary_{template}.json`: per-cell accuracies and parse-failure rates
  - `{condition}_seed{seed}_results_{template}.json`: full per-row outputs, including `raw_output` so results can be re-parsed offline
  - `{condition}_seed{seed}_partial_{template}.json`: a checkpoint updated after each `(dataset_lang, instruction_lang)` block, kept if the run stops within Kaggle's 12-hour limit
- **Upload:** uploads the four summary and results JSONs (not the checkpoints or logs) to `phase3/conditions/{condition}/seed{seed}/` as a Hugging Face pull request; nothing is written to `main` directly. A PR opened from Kaggle can land as a draft.

**Single-GPU fallback:** this applies only when the session has a single T4. The normal 2× T4 run needs none of it: the launcher already passes `--template` and `--n_samples` to each process, so its files are named per template and upload as the pipeline expects.

With one GPU, replace the launcher cell with the cell below, which runs the two templates one after the other (roughly twice the wall-clock time):

```python
import subprocess
for template in ("template1", "template2"):
    cmd = ["python", "/kaggle/working/run_eval_single.py", "--condition", CONDITION,
           "--seed", str(SEED), "--template", template, "--batch_size", "32"]
    if N_SAMPLES is not None:
        cmd += ["--n_samples", str(N_SAMPLES)]
    subprocess.run(cmd, check=True)
```

Run each template separately, as above. Called once without `--template`, the script writes `_summary_all.json` and `_results_all.json`, which `refresh_seed_results.py status` does not recognise, so the session never shows as `complete`; leaving out `--n_samples` gives a smoke run full-run file names.

</details>

> **Schema note:** caches from an earlier version of this pipeline (the PR #37-era `english`/`language` column suffixes) cannot be used. The published cache uses `prompt_{template_id}_{instruction_lang}` columns.

## Running a new seed

This covers every `(condition, seed)` session in the [eval matrix table](#per-condition-eval-matrix) that `status` does not report as `complete`, and adding a seed beyond the three. Run the commands below from the repository root with `huggingface_hub` installed; `status` reads Hugging Face, so leave `HF_HUB_OFFLINE` unset.

1. **Find the sessions still to run.**

   ```sh
   python expedition-tiny-aya/evaluation/scripts/refresh_seed_results.py status
   ```

   It reads the ladder from `EVAL_MATRIX` in `evaluate.ipynb`, checks Hugging Face for every registered `(condition, seed)`, prints a table and writes `status.md` / `status.json` under `--refresh-dir` (default `/tmp/phase3_refresh`). The state column says what each session needs:

   - `awaiting adapter`: the adapter is not on `main` of `legesher/language-decoded-lora`. Train it first, and merge the training notebook's pull request before evaluating.
   - `adapter misnamed`: an adapter for this seed is on `main` under a folder name the eval template does not expect (step 3).
   - `awaiting eval`: the adapter is there and the results are not. This session is ready to run.
   - `results PR #N open` or `results partial`: the eval has run; merge or finish its results upload (step 5).
   - `needs reparse` or `reparse PR #N open`: the results are on `main`; the refined summaries are next (step 6).
   - `complete`: the reparsed summaries for both templates are on `main`.

   `status` does not count draft pull requests, and the upload cell's PRs can land as drafts, so also check the open pull requests on `legesher/language-decoded-experiments` before starting a session that may already have run.

2. **Register the seed if `status` does not list it.** A seed found on Hugging Face but missing from `EVAL_MATRIX` is reported as `(unregistered)` and skipped, and `run_eval_single.py` refuses an unregistered seed. Add it to the condition's `seeds` list in `EVAL_MATRIX` (the `%%writefile` cell of `evaluate.ipynb`) and to the picker comment in the first cell, in a pull request to this repository. `test_refresh_seed_results.py` fails if the two disagree.

3. **Check the adapter folder name.** The eval loads `tiny-aya-base/{data config}-seed{seed}` (see the [naming rule](#per-condition-eval-matrix)). For condition 5 the folder carries the `-c4ai-aya-expanse-32b` infix. A folder for the right condition and seed under another name shows as `adapter misnamed`; rename it on the LoRA repo rather than changing the template.

4. **Run the session** as in [Evaluate](#evaluate-2-t4-gpu): set `CONDITION` and `SEED`, then **Save & Run All (Commit)**. A smoke run with `N_SAMPLES` first is cheap and catches a missing adapter or cache before the multi-hour run.

5. **Merge the results pull request** on `legesher/language-decoded-experiments` once it carries the four JSONs for both templates.

6. **Rescore, verify and rebuild the tables.**

   ```sh
   python expedition-tiny-aya/evaluation/scripts/refresh_seed_results.py all \
     --provisional '<condition>/seed<N>' ... --upload
   ```

   `all` reruns `status`, reparses each new session with the refined extractor, verifies it against the condition's reference session (seed 42 where it exists: same cells, row counts, inputs and gold labels), rebuilds the refined tables, the cross-seed variance files and the figures, and with `--upload` opens one Hugging Face PR per reparsed session plus one for the changed tables. It never merges. Run it again after each session lands; it reports what changed since the last run. It needs `scipy` as well. `--provisional` labels sessions whose results are not final yet (the seed-123 batch used `'*-20k/seed123' 'condition-3-*/seed123' 'condition-5-*/seed123'`); whether a new seed carries the label is a decision to make before uploading. The step-by-step version is [`analysis/phase-3/data-refresh-cookbook.md`](../analysis/phase-3/data-refresh-cookbook.md).

7. **Audit the batch** once every session of the seed is merged and the tables are rebuilt:

   ```sh
   python expedition-tiny-aya/evaluation/scripts/refresh_seed_results.py audit --seed <N> \
     --provisional '<condition>/seed<N>' ...
   ```

   It is read-only and exits non-zero on a missing session file, a session whose cells, rows, inputs or gold labels differ from the reference seed, reparsed counts that disagree with the results file, or LoRA settings and training steps that differ from the reference adapter. It writes `audit-seed<N>.md` under `--refresh-dir`.

8. **Update this README only when adding a seed beyond the three.** The [eval matrix table](#per-condition-eval-matrix) already links every adapter and results folder for seeds 42, 123 and 456, and each link starts working as its run lands. For a further seed, add it to the **Seeds** column and its two links in every row it is registered for, add it to the adapter tree, and recount the sweep in [Evaluate](#evaluate-2-t4-gpu). The table never lists a seed `EVAL_MATRIX` does not register, and the sweep count must match the table; `test_refresh_seed_results.py` checks both.

## Data Sources

| Benchmark | Source                                                                                                                      |
| --------- | --------------------------------------------------------------------------------------------------------------------------- |
| XNLI      | [facebook/xnli](https://huggingface.co/datasets/facebook/xnli) — config `en`/`zh`/`es`/`ur`                                 |
| X-CSQA    | [INK-USC/xcsr](https://huggingface.co/datasets/INK-USC/xcsr) — config `X-CSQA-{lang}`                                       |
| SIB-200   | [mteb/sib200](https://huggingface.co/datasets/mteb/sib200) — filter by FLORES lang code                                     |
| Belebele  | [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) — config `eng_Latn`/`zho_Hans`/`spa_Latn`/`urd_Arab` |

## Results

All results are stored on HuggingFace:

| Repo                                                                                                  | Contents                                                                  |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [language-decoded-experiments](https://huggingface.co/datasets/legesher/language-decoded-experiments) | Per-`(condition, seed)` results (one summary + results JSON per template) |

Phase-2 results are archived under `phase2/` in that dataset. Note that phase-2 `english-forgetting/` filenames use abbreviated condition names (e.g., `cond-2-zh_english_results.json`); phase-3 outputs from this pipeline use full condition names (e.g., `condition-2-zh-5k_seed42_summary_template1.json`).

See [analysis/phase-2/evaluation-summary.md](../analysis/phase-2/evaluation-summary.md) for the full analysis.
