# Training Pipeline

QLoRA fine-tuning on Kaggle T4 GPUs across experimental conditions.

## Contents

- `scripts/qlora.ipynb`: training notebook (pretokenization + DDP training)

## How It Works

The notebook writes two Python scripts to disk via `%%writefile`, then runs them:

1. **`pretokenize.py`**: reads the model settings from the config cell, downloads the dataset from Hugging Face, tokenizes it with that model's tokenizer and saves it to disk
2. **`train.py`**: reads the same settings, runs QLoRA training with Unsloth + SFTTrainer and uploads the adapter to Hugging Face

```bash
# Pretokenize run cell
!python pretokenize.py

# Training run cell (abridged): train each seed in TRAIN_SEEDS with DDP on 2 GPUs
%%bash
IFS=',' read -r -a SEEDS <<< "$TRAIN_SEEDS"
for seed in "${SEEDS[@]}"; do
  TRAIN_SEED="$seed" torchrun --standalone --nnodes=1 --nproc_per_node=2 train.py
done
```

The install cell installs exact package versions, with no `-U`. `train.py` holds the same list (`PINNED_PACKAGES`, plus `IMAGE_PACKAGES` for torch, which comes with the Kaggle image) and `check_environment()` at the start of `train.py` stops the run before training if an installed version differs (the corpus has already been tokenized by then). The versions are recorded in `training_metrics.json` with each adapter. See [Pinned environment](../evaluation/README.md#pinned-environment) for how to change a pin.

## Configuration

The config cell is the notebook's first cell. **`CONDITION_NAME` and `TRAIN_SEEDS` must be set for every run:** they ship empty, with example values in comments, and the cell raises an error until both are filled in, so a notebook run as it is stops within seconds, before anything is installed or trained. The same cell holds `MODEL_CONFIG_NAME`, `UPLOAD_TO_HF`, `OVERWRITE_HF_ADAPTER` and the `MODEL_CONFIG` dict, which are usually left as they are; the script cells read all of them from the environment.

`MODEL_CONFIG_NAME` names the adapter's top-level folder on the LoRA repo. It does not load any settings: the model and hyperparameters come from the config cell's `MODEL_CONFIG` dict. Model config names in use:

- `tiny-aya-base`
- `qwen25-3b`
- `gemma4-e4b`
- `aya-expanse-8b`

`CONDITION_NAME` must be a config of [`legesher/language-decoded-data`](https://huggingface.co/datasets/legesher/language-decoded-data); the dataset card lists them all. The Phase 3 paper conditions:

| `CONDITION_NAME`                                  | Training data                                                  |
| ------------------------------------------------- | -------------------------------------------------------------- |
| `condition-1-en-5k`, `condition-1-en-20k`         | English Python                                                 |
| `condition-2-{zh,es,ur}-5k`, `condition-2-{zh,es,ur}-20k` | The same files with Python's reserved words transpiled by Legesher |
| `condition-3-zh-5k`                               | Community-collected Chinese code                               |
| `condition-5-{zh,es,ur}-5k-c4ai-aya-expanse-32b`  | Reserved words transpiled, remaining content translated by `c4ai-aya-expanse-32b` |

## Model Configs

[`configs`](configs/) holds a YAML file per model with its model id, tokenizer length, LoRA target modules and training hyperparameters. The notebook does not read these files; they are the reference values to copy into the config cell's `MODEL_CONFIG` dict. For example:

```yaml
model_id: CohereLabs/tiny-aya-base
max_seq_length: 1024
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
load_in_4bit: true
learning_rate: 2.0e-4
per_device_train_batch_size: 8
num_train_epochs: 1
warmup_ratio: 0.05
max_grad_norm: 1.0
use_unsloth: true
```

To train another model, add its YAML file here, copy its values into `MODEL_CONFIG`, and set `MODEL_CONFIG_NAME` to the file's stem so the adapter lands in that model's folder.

## Data and Output Repos

| Repo                                                                                                  | Purpose                                     |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| [language-decoded-data](https://huggingface.co/datasets/legesher/language-decoded-data)               | Training data (per-condition configs)       |
| [language-decoded-lora](https://huggingface.co/legesher/language-decoded-lora)                        | Trained adapters (per-model/per-condition-seed subfolders) |
| [language-decoded-experiments](https://huggingface.co/datasets/legesher/language-decoded-experiments) | Training config + eval results              |

## Seeded Training Outputs

- `TRAIN_SEEDS` in the config cell sets the seeds. The seeds registered for each condition are listed in the evaluation notebook's `EVAL_MATRIX`, and a seed is evaluated only once it is registered there
- Adapters are saved as `{condition}-seed{seed}`, for example `condition-2-zh-5k-seed42`
- Each seed run writes its own `training_metrics.json` alongside the adapter weights, including an `environment` block with the Python, CUDA and package versions it ran with (unsloth, transformers, trl, peft, torch and others)

## Upload to Hugging Face

With `UPLOAD_TO_HF = True` (the default), `train.py` ends by opening a **pull request** on `legesher/language-decoded-lora` that adds `adapter_*` and `training_metrics.json` under `{MODEL_CONFIG_NAME}/{condition}-seed{seed}/`. Nothing is written to `main` directly: a maintainer reviews the pull request and merges it. The run prints the pull request link. Its title is `{condition}-seed{seed}: trained adapter and metrics`, and its description lists the train loss, the step count and the package versions the run used. Opening it needs a Kaggle secret named `HF_TOKEN` holding a write-scope token.

The evaluation notebook loads adapters from `main`, so merge the pull request before running the evaluation for that seed. The folder name must match the evaluation notebook's `EVAL_MATRIX` subfolder template for the condition; see the adapter naming rule in [`evaluation/README.md`](../evaluation/README.md).

Before training starts, `train.py` checks that `HF_TOKEN` is valid, that the target folder does not already exist on `main`, and that no open pull request already carries the same run (same title). Either case stops the run before it uses any GPU time, so a rerun cannot replace a published adapter, and two people cannot train the same condition and seed by accident. Set `OVERWRITE_HF_ADAPTER = True` only to do that on purpose. A token without write access still fails at the upload, after training; the weights are then in `/kaggle/working/output/` until the session ends.

Set `UPLOAD_TO_HF = False` for a test run. The adapter then stays in the Kaggle session's `/kaggle/working/output/`, which is discarded when the session ends.

## Evaluation Expectations

- Aggregate results across all selected seeds
- Report `mean ± std` across runs
- Compute bootstrap 95% confidence intervals on individual test examples
- Use a paired bootstrap test for pairwise condition comparisons

## Compute

- Kaggle T4 x2 (DDP)
- ~5.4GB VRAM per GPU with QLoRA 4-bit
