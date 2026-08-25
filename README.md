# OmniPhys

Code and data for **OmniPhys: Knowledge-Graph-Driven Benchmarking and Collective Optimization for Physical Commonsense in Text-to-Image Generation** (KDD 2026).

This release contains:

- **OmniPhys** — 1,551 physical-commonsense queries with diagnostic VQA items (`data/ominiphys/all_data.json`)
- **OmniPrompt** — collective prompt optimization over a T2I backbone (FLUX, Lumina-Image-2.0, or Janus-Pro)

The original experiment folders were three copies of the same trainer. They are merged here: pick the backbone with `--gen_images_model`.

## Layout

```
OmniPhys/
  data/pkg.json                  # Physical Knowledge Graph (33 nodes, 32 edges)
  data/ominiphys/all_data.json
  data/splits/{train,valid,test,select_train_1}.json
  ominiprompt/                 # run training from this directory
  scripts/split_subset.py
  .env.example
```

## Setup

```bash
conda create -n ominiphys python=3.10
conda activate ominiphys
pip install -r requirements.txt
```

Janus-Pro also needs the official [deepseek-ai/Janus](https://github.com/deepseek-ai/Janus) package. Install it separately; do not copy that repository into this project.

```bash
cp .env.example .env
# fill OPENAI_API_KEY, OPENAI_BASE_URL, and local weight paths
export $(grep -v '^#' .env | xargs)
```

## Data

| File | Size | Role |
|------|------|------|
| `data/pkg.json` | 33 nodes / 32 edges | Physical Knowledge Graph (Domain → Concept → Principle → PKP) |
| `data/ominiphys/all_data.json` | 1,551 | Official OmniPhys set |
| `data/splits/train.json` | 274 | OmniPrompt train split |
| `data/splits/valid.json` | 274 | Validation |
| `data/splits/test.json` | 839 | Held-out test |
| `data/splits/select_train_1.json` | 37 | Cheap subset (`--train_file select_train_1.json`) |

Each sample has `query`, `phy_know`, and `generated_questions`. `phy_know` matches `pkps[].benchmark_label` in `data/pkg.json`.

The same splits are also under `ominiprompt/dataset/` so the default relative paths work.

## Train OmniPrompt

Run from `ominiprompt/`:

```bash
cd ominiprompt

# FLUX
python main.py --gen_images_model FLUX \
  --dataset dataset/merged_new_data --base_path . --logger_path ./logger

# Lumina-Image-2.0
python main.py --gen_images_model lumina \
  --dataset dataset/merged_new_data --base_path .

# Janus-Pro-7B
python main.py --gen_images_model januspro_7b \
  --dataset dataset/merged_new_data --base_path .
```

Add `--torch_compile` to compile the T2I backbone (slower first step).

To match the small experimental subset:

```bash
python main.py --train_file select_train_1.json --gen_images_model FLUX
```

## Evaluate generated images

```bash
python evaluate/eva_imgs.py
```

Set `QWEN_VL_MODEL_PATH` to a local Qwen2.5-VL checkpoint.

## Security

Never commit `.env`. The original lab code had hardcoded API keys; they have been removed from this tree. Rotate any key that previously lived in `train_code`.

## Citation

```
@inproceedings{xu2026ominiphys,
  title     = {OmniPhys: Knowledge-Graph-Driven Benchmarking and Collective Optimization for Physical Commonsense in Text-to-Image Generation},
  author    = {Xu, Yajing and Lan, Yarong and Chen, Jiaoyan and Zhang, Yichi and Pan, Jeff Z. and Tu, Mingchen and Liu, Zhizhen and Zhang, Wen and Chen, Huajun},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026}
}
```

## License

Code and data: CC BY 4.0 (see `LICENSE`). Vendored TextGrad remains MIT. Janus-Pro and T2I weights follow their original licenses.
