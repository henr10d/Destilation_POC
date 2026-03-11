# OCR Catastrophic Forgetting & Knowledge Distillation POC

A minimal PyTorch proof-of-concept that demonstrates **catastrophic forgetting** on OCR-like character classification, and how **knowledge distillation** with replay can reduce that forgetting when adapting to a new font/domain.

## Problem

When fine-tuning a model trained on domain A (e.g., font set A) on a new domain B (e.g., font set B), the model typically **forgets** how to perform well on A. This is *catastrophic forgetting*. This POC shows:

1. **Naive fine-tuning** on B → B improves, A drops significantly.
2. **Distillation + replay** fine-tuning on B → B improves, A is largely preserved.

## Synthetic Datasets

The project uses **synthetic OCR-like data** generated on the fly:

- **Classes**: 36 (digits 0–9 + uppercase A–Z)
- **Domain A**: Characters rendered with font set A (or fallback augmentation)
- **Domain B**: Same characters with font set B (or different augmentation)
- **Domain shift**: Different fonts, blur, noise, contrast, rotation, etc.

### Two modes

1. **Font mode** (preferred): Place `.ttf` or `.otf` fonts in:
   - `data/fonts_a/` for domain A
   - `data/fonts_b/` for domain B

2. **Fallback mode**: If no fonts are found, uses PIL default font with different augmentation pipelines:
   - **A**: Lighter blur, less noise, slight affine
   - **B**: Stronger blur, more noise, erosion/dilation, different contrast

### Dataset format

- Grayscale images, 48×48 pixels
- Cached to `data/generated/` as `.npz` files
- Metadata stored in JSON for each split

## Project Structure

```
project_root/
  README.md
  requirements.txt
  run_all.py              # Run full pipeline
  generate_dataset.py
  train_base_on_A.py
  finetune_naive_on_B.py
  finetune_distill_on_B.py
  evaluate.py
  inspect_samples.py
  src/
    config.py
    dataset.py
    synth_data.py
    model.py
    losses.py
    train_utils.py
    metrics.py
    plotting.py
    utils.py
  data/
    fonts_a/
    fonts_b/
    generated/
  outputs/
    base_A/
    naive_ft_B/
    distill_ft_B/
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the full pipeline:
   ```bash
   python run_all.py
   ```

   Or run steps individually:

   ```bash
   python generate_dataset.py
   python inspect_samples.py
   python train_base_on_A.py
   python finetune_naive_on_B.py
   python finetune_distill_on_B.py
   python evaluate.py
   ```

## Expected Results

| Model | A_test | B_test | Forgetting |
|-------|--------|--------|------------|
| Base (A) | high | low | — |
| Naive FT | **low** | high | **large** |
| Distill FT | **higher** | high | **small** |

- **Forgetting** = `A_acc_before` − `A_acc_after` (positive = we forgot)
- **Adaptation gain** = `B_acc_after` − `B_acc_before`

Distillation + replay should keep A_test accuracy higher than naive fine-tuning, while still improving B_test.

## Distillation Implementation

Two modes (configurable in `src/config.py`):

1. **Replay** (default): Each step uses a batch from B plus a batch from a replay buffer (subset of A_train). On B: CE loss. On replay A: CE + KD from frozen teacher.
2. **Direct**: Only B batches. CE on labels + KD from teacher on B samples.

Loss weights: `alpha` (CE on B), `beta` (KD), `gamma` (CE on replay A).

## Config

All hyperparameters are in `src/config.py`:

- Dataset sizes, image size, augmentation
- Model architecture
- Training epochs, batch size, learning rate
- Distillation temperature, alpha, beta, gamma
- Replay buffer fraction

## Swapping in Real OCR Data

To use your own character crops:

1. Replace the `OCRDataset` usage in `src/dataset.py` or add a new dataset class that loads your images (e.g., from a folder or CSV).
2. Ensure images are grayscale (or convert), shape `(H, W)`.
3. Labels: 0–35 for 0–9, A–Z.
4. Use the same `(image, label)` API and `get_transform()` for training.

The model and training code expect `(image, label)` pairs; no other changes needed.

## Outputs

- **Checkpoints**: `outputs/base_A/best.pt`, `outputs/naive_ft_B/best.pt`, `outputs/distill_ft_B/best.pt`
- **Metrics**: `metrics.json` in each output folder
- **Plots**: Loss curves, accuracy curves, confusion matrices
- **Summary**: `outputs/summary.json` and `outputs/comparison.png`
- **Sample grid**: `outputs/sample_grid.png` (domain A vs B visualization)

## License

MIT
# Destilation_POC
