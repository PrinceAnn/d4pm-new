import argparse
from lightning_d4pm import run_lightning_training


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument("--device", default="cuda:0", help="Device")
    parser.add_argument("--n_type", type=str, default="d4pm", help="Noise version")
    parser.add_argument(
        "--artifact_types",
        type=str,
        default="EOG,EMG",
        help="Comma-separated artifact types, e.g. EOG,EMG or EOG,EMG,ECG",
    )
    parser.add_argument("--combin_num", type=int, default=11, help="Data augmentation repeat count")
    parser.add_argument("--train_per", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=666, help="Random seed for data split")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--max_samples_per_artifact", type=int, default=0, help="Cap samples per artifact for quick debug")
    parser.add_argument("--log_every_n_steps", type=int, default=10, help="Lightning log frequency")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic mode in Lightning")
    args = parser.parse_args()

    run_lightning_training(args, branch="artifacts")
