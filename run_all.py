"""
Run the complete pipeline:
1. Generate datasets
2. Train base model on A
3. Naive fine-tuning on B
4. Distillation fine-tuning on B
5. Evaluate all models
6. Save summary and comparison plot
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import setup_logging, ensure_dir
from src.config import OUTPUTS_ROOT


def main():
    log = setup_logging("run_all")
    ensure_dir(OUTPUTS_ROOT)

    log.info("Step 1/6: Generating datasets...")
    import generate_dataset
    generate_dataset.main()

    log.info("Step 2/6: Inspecting samples (domain shift visualization)...")
    import inspect_samples
    inspect_samples.main()

    log.info("Step 3/6: Training base model on A...")
    import train_base_on_A
    train_base_on_A.main()

    log.info("Step 4/6: Naive fine-tuning on B...")
    import finetune_naive_on_B
    finetune_naive_on_B.main()

    log.info("Step 5/6: Distillation fine-tuning on B...")
    import finetune_distill_on_B
    finetune_distill_on_B.main()

    log.info("Step 6/6: Evaluating all models and saving summary...")
    import evaluate
    evaluate.main()

    log.info("Pipeline complete. Check outputs/ for results.")


if __name__ == "__main__":
    main()
