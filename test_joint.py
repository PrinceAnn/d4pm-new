import argparse
import os
import logging
from datetime import datetime
import torch
import numpy as np
import yaml
import pandas as pd
from scipy.stats import pearsonr
from DDPM_joint import DDPM
from denoising_model_eegdnet_class import DualBranchDenoisingModel
from denoising_model_eegdnet_class_noise import DualBranchDenoisingModel_noise
from Data_Preparation.data_for_eegdnet import prepare_data

def rrmse_per_sample(clean_signal, denoised_signal):
    mse = ((clean_signal - denoised_signal) ** 2).mean(dim=(1, 2))
    rms = (clean_signal ** 2).mean(dim=(1, 2))
    rrmse = torch.sqrt(mse) / torch.sqrt(rms)
    return rrmse  # shape: (340,)

def snr_per_sample(clean_signal, denoised_signal):
    signal_power = (clean_signal ** 2).sum(dim=-1)  # shape: [B, 1]
    noise_power = ((clean_signal - denoised_signal) ** 2).sum(dim=-1)  # shape: [B, 1]

    snr = 10 * torch.log10(signal_power / (noise_power + 1e-8))  # 防止除0
    return snr.squeeze(1)  # shape: [B]

def compute_cc_per_sample(clean_signal, denoised_signal):
    """CC"""
    # shape: [B, 1, 512] -> [B, 512]
    clean = clean_signal.squeeze(1)
    denoised = denoised_signal.squeeze(1)

    mean_clean = clean.mean(dim=1, keepdim=True)
    mean_denoised = denoised.mean(dim=1, keepdim=True)

    num = ((clean - mean_clean) * (denoised - mean_denoised)).sum(dim=1)
    denom = torch.sqrt(((clean - mean_clean) ** 2).sum(dim=1) * ((denoised - mean_denoised) ** 2).sum(dim=1))

    return num / denom  # shape: [B]

def setup_logger(log_file="", log_level="INFO"):
    logger = logging.getLogger("d4pm-infer")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    if not log_file:
        log_file = f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="base.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_type", type=str, default="d4pm")
    parser.add_argument("--artifact_types", type=str, default="EOG,EMG")
    parser.add_argument("--combin_num", type=int, default=11)
    parser.add_argument("--train_per", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--lambda_dc", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.3)
    parser.add_argument("--max_samples_per_group", type=int, default=50)
    parser.add_argument("--max_samples_per_artifact", type=int, default=0)
    parser.add_argument("--max_snr_levels", type=int, default=0)
    parser.add_argument("--output_csv", type=str, default="denoising_results_joint.csv")
    parser.add_argument("--log_file", type=str, default="")
    parser.add_argument("--log_level", type=str, default="INFO")
    args = parser.parse_args()
    logger, log_path = setup_logger(args.log_file, args.log_level)

    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    device = torch.device(args.device if use_cuda else "cpu")
    noise_type = args.n_type
    artifact_types = tuple([x.strip().upper() for x in args.artifact_types.split(",") if x.strip()])

    model_dir_eeg = "./check_points/EEG_" + noise_type + "/"
    model_dir_noise = "./check_points/Artifacts_" + noise_type + "/"
    final_pth_eeg = model_dir_eeg + "model.pth"
    final_pth_noise = model_dir_noise + "model.pth"
    if not os.path.exists(final_pth_eeg):
        final_pth_eeg = model_dir_eeg + "final.pth"
    if not os.path.exists(final_pth_noise):
        final_pth_noise = model_dir_noise + "final.pth"
    path = "config/" + args.config
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    data = prepare_data(
        combin_num=args.combin_num,
        train_per=args.train_per,
        noise_type=noise_type,
        artifact_types=artifact_types,
        seed=args.seed,
        return_test=True,
        return_meta=True,
        max_samples_per_artifact=args.max_samples_per_artifact,
    )
    (
        _X_train, _y_train, _y_train_noise, _label_train,
        _X_val, _y_val, _y_val_noise, _label_val,
        X_test, y_test, _y_test_noise, label_test,
        meta,
    ) = data

    logger.info("Inference started. Device=%s, artifact_types=%s", device, artifact_types)
    logger.info("Using EEG ckpt: %s", final_pth_eeg)
    logger.info("Using artifacts ckpt: %s", final_pth_noise)
    logger.info("X_test shape: %s", X_test.shape)

    base_model_eeg = DualBranchDenoisingModel(config['train']['feats']).to(device)
    base_model_noise = DualBranchDenoisingModel_noise(config['train']['feats']).to(device)

    model_eeg = DDPM(base_model_eeg, config, device)
    model_noise = DDPM(base_model_noise, config, device)

    model_eeg.load_state_dict(torch.load(final_pth_eeg, map_location=device))
    model_noise.load_state_dict(torch.load(final_pth_noise, map_location=device))

    # Set up Joint posterior sampling
    model_eeg.model_h = model_noise.model
    model_eeg.to(device)
    model_noise.to(device)
    model_eeg.eval()
    model_noise.eval()

    results = []
    snr_levels = meta["snr_levels_db"]
    if args.max_snr_levels and args.max_snr_levels > 0:
        snr_levels = snr_levels[:args.max_snr_levels]
    test_group_sizes = meta["test_group_sizes"]
    snr_count = len(snr_levels)

    offset = 0
    for label_id, artifact_name in enumerate(meta["artifact_types"]):
        group_size = int(test_group_sizes[artifact_name])
        artifact_block_size = group_size * snr_count

        x_art = X_test[offset: offset + artifact_block_size]
        y_art = y_test[offset: offset + artifact_block_size]
        l_art = label_test[offset: offset + artifact_block_size]
        offset += artifact_block_size

        for snr_idx, snr_db in enumerate(snr_levels):
            start = snr_idx * group_size
            end = (snr_idx + 1) * group_size

            x_group = x_art[start:end]
            y_group = y_art[start:end]
            l_group = l_art[start:end]

            if args.max_samples_per_group > 0:
                x_group = x_group[:args.max_samples_per_group]
                y_group = y_group[:args.max_samples_per_group]
                l_group = l_group[:args.max_samples_per_group]

            X_test_tensor = torch.FloatTensor(x_group).to(device)
            y_test_tensor = torch.FloatTensor(y_group).to(device)
            label_test_tensor = torch.FloatTensor(l_group).to(device)

            with torch.no_grad():
                denoised_signal = model_eeg.joint_denoising(
                    X_test_tensor,
                    label_test_tensor,
                    lambda_dc=args.lambda_dc,
                    gamma=args.gamma,
                    eta=args.eta,
                    continous=False,
                )

                rrmse_temporal = rrmse_per_sample(y_test_tensor, denoised_signal).mean().item()
                snr_mean = snr_per_sample(y_test_tensor, denoised_signal).mean().item()

                y_clean_np = y_test_tensor.cpu().numpy()
                y_denoised_np = denoised_signal.cpu().numpy()
                cc_list = []
                p_list = []
                for j in range(y_test_tensor.shape[0]):
                    cc, p = pearsonr(y_clean_np[j, 0, :], y_denoised_np[j, 0, :])
                    cc_list.append(cc)
                    p_list.append(p)
                cc_mean = float(np.mean(cc_list))
                p_mean = float(np.mean(p_list))

                Y_clean = torch.abs(torch.fft.fft(y_test_tensor, dim=-1))
                Y_denoised = torch.abs(torch.fft.fft(denoised_signal, dim=-1))
                rrmse_spectral = rrmse_per_sample(Y_clean, Y_denoised).mean().item()

            row = [
                artifact_name, label_id, snr_db, y_test_tensor.shape[0],
                rrmse_temporal, rrmse_spectral, cc_mean, snr_mean, p_mean,
            ]
            results.append(row)
            logger.info("%s", row)

    df_results = pd.DataFrame(
        results,
        columns=[
            "artifact_type", "label_id", "snr_db", "num_samples",
            "avg_RRMSE_temporal", "avg_RRMSE_spectral", "avg_CC", "avg_snr", "avg_p_value",
        ],
    )
    logger.info("\n%s", df_results)
    df_results.to_csv(args.output_csv, index=False)
    logger.info("Saved results CSV: %s", args.output_csv)
    logger.info("Inference log file: %s", log_path)

if __name__ == '__main__':
    main()

