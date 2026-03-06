import os
import numpy as np
from sklearn import preprocessing


def get_rms(records, multi_channels):
    """Root mean square helper."""
    if multi_channels == 1:
        n = records.shape[0]
        rms = 0
        for i in range(n):
            rms_t = np.sum([records[i] ** 2]) / len(records[i])
            rms = rms + rms_t
        return rms / n

    if multi_channels == 0:
        rms = np.sum([records ** 2]) / len(records)
        return rms

    raise ValueError("multi_channels should be 0 or 1")


def random_signal(signal, combin_num):
    random_result = []
    for _ in range(combin_num):
        random_num = np.random.permutation(signal.shape[0])
        shuffled_dataset = signal[random_num, :]
        shuffled_dataset = shuffled_dataset.reshape(signal.shape[0], signal.shape[1])
        random_result.append(shuffled_dataset)
    return np.array(random_result)


def _align_eeg_to_noise(eeg_all_random, noise_all_random):
    """Match EEG sample count to artifact sample count."""
    noise_len = noise_all_random.shape[0]
    eeg_len = eeg_all_random.shape[0]
    if noise_len <= eeg_len:
        return eeg_all_random[:noise_len]

    repeat = int(np.ceil(noise_len / eeg_len))
    eeg_repeated = np.tile(eeg_all_random, (repeat, 1))
    return eeg_repeated[:noise_len]


def _split_train_val_test(x, train_per):
    train_num = round(train_per * x.shape[0])
    remaining = x.shape[0] - train_num
    val_num = remaining // 2
    test_num = remaining - val_num
    x_train = x[:train_num]
    x_val = x[train_num: train_num + val_num]
    x_test = x[train_num + val_num: train_num + val_num + test_num]
    return x_train, x_val, x_test


def _augment_signal_pair(eeg, noise, combin_num):
    timepoint = eeg.shape[1]
    eeg_aug = random_signal(signal=eeg, combin_num=combin_num).reshape(combin_num * eeg.shape[0], timepoint)
    noise_aug = random_signal(signal=noise, combin_num=combin_num).reshape(combin_num * noise.shape[0], timepoint)
    return eeg_aug, noise_aug


def _mix_with_snr(eeg_arr, noise_arr, snr_linear):
    mixed = []
    clean = []
    noise_scaled = []
    for i in range(eeg_arr.shape[0]):
        noise_i = preprocessing.scale(noise_arr[i])
        eeg_i = preprocessing.scale(eeg_arr[i])
        coe = get_rms(eeg_i, 0) / (get_rms(noise_i, 0) * snr_linear[i])
        noise_i = noise_i * coe
        mixed.append(eeg_i + noise_i)
        clean.append(eeg_i)
        noise_scaled.append(noise_i)
    return np.array(mixed), np.array(clean), np.array(noise_scaled)


def _build_test_sets(eeg_test_aug, noise_test_aug, snr_levels_db):
    all_sn = []
    all_eeg = []
    all_noise = []
    snr_levels = np.sqrt(10 ** (0.1 * snr_levels_db))
    for snr_level in snr_levels:
        snr_arr = np.full(eeg_test_aug.shape[0], snr_level)
        sn_test, eeg_test, noise_test = _mix_with_snr(eeg_test_aug, noise_test_aug, snr_arr)
        all_sn.append(sn_test)
        all_eeg.append(eeg_test)
        all_noise.append(noise_test)
    return np.concatenate(all_sn, axis=0), np.concatenate(all_eeg, axis=0), np.concatenate(all_noise, axis=0)


def _resolve_data_dir():
    candidates = [
        "./data/",
        "./data/EEGdenoiseNet/data/",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "EEG_all_epochs.npy")):
            return c
    raise FileNotFoundError(
        "Cannot find EEG_all_epochs.npy. Tried: ./data/ and ./data/EEGdenoiseNet/data/."
    )


def prepare_data(
    combin_num,
    train_per,
    noise_type,
    artifact_types=("EOG", "EMG"),
    seed=666,
    return_test=False,
    return_meta=False,
    save_splits=False,
    output_root=".data",
    max_samples_per_artifact=0,
):
    """
    Prepare D4PM train/val/test splits.

    By default this function does NOT write any split files to disk.
    """
    if noise_type != "d4pm":
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    np.random.seed(seed)
    file_location = _resolve_data_dir()

    eeg_all = np.load(file_location + "EEG_all_epochs.npy")
    artifact_files = {
        "EOG": "EOG_all_epochs.npy",
        "EMG": "EMG_all_epochs.npy",
        "ECG": "ECG_all_epochs.npy",
    }

    artifact_types = tuple(artifact_types)
    for art in artifact_types:
        if art not in artifact_files:
            raise ValueError(f"Unsupported artifact type: {art}")

    available_artifacts = {
        art: np.load(file_location + artifact_files[art]) for art in artifact_types
    }

    eeg_all_random = np.squeeze(random_signal(signal=eeg_all, combin_num=1))
    artifact_random = {k: np.squeeze(random_signal(signal=v, combin_num=1)) for k, v in available_artifacts.items()}

    sn_train_all = []
    eeg_train_all = []
    noise_train_all = []
    label_train_all = []

    sn_val_all = []
    eeg_val_all = []
    noise_val_all = []
    label_val_all = []

    sn_test_all = []
    eeg_test_all = []
    noise_test_all = []
    label_test_all = []

    snr_levels_db = np.linspace(-5.0, 5.0, num=11)
    test_group_sizes = {}
    label_to_artifact = {}

    for label_id, artifact_name in enumerate(artifact_types):
        noise_all_random = artifact_random[artifact_name]
        if max_samples_per_artifact and max_samples_per_artifact > 0:
            keep = min(int(max_samples_per_artifact), noise_all_random.shape[0])
            noise_all_random = noise_all_random[:keep]
        eeg_aligned = _align_eeg_to_noise(eeg_all_random, noise_all_random)

        eeg_train, eeg_val, eeg_test = _split_train_val_test(eeg_aligned, train_per)
        noise_train, noise_val, noise_test = _split_train_val_test(noise_all_random, train_per)

        eeg_train_aug, noise_train_aug = _augment_signal_pair(eeg_train, noise_train, combin_num)
        eeg_val_aug, noise_val_aug = _augment_signal_pair(eeg_val, noise_val, combin_num)
        eeg_test_aug, noise_test_aug = _augment_signal_pair(eeg_test, noise_test, combin_num)

        snr_train_db = np.random.uniform(-5, 5, eeg_train_aug.shape[0])
        snr_train_linear = np.sqrt(10 ** (0.1 * snr_train_db))
        sn_train, y_train, y_train_noise = _mix_with_snr(eeg_train_aug, noise_train_aug, snr_train_linear)

        snr_val_db = np.random.uniform(-5, 5, eeg_val_aug.shape[0])
        snr_val_linear = np.sqrt(10 ** (0.1 * snr_val_db))
        sn_val, y_val, y_val_noise = _mix_with_snr(eeg_val_aug, noise_val_aug, snr_val_linear)

        sn_test, y_test, y_test_noise = _build_test_sets(eeg_test_aug, noise_test_aug, snr_levels_db)

        sn_train_all.append(sn_train)
        eeg_train_all.append(y_train)
        noise_train_all.append(y_train_noise)
        label_train_all.append(np.full(sn_train.shape[0], label_id))

        sn_val_all.append(sn_val)
        eeg_val_all.append(y_val)
        noise_val_all.append(y_val_noise)
        label_val_all.append(np.full(sn_val.shape[0], label_id))

        sn_test_all.append(sn_test)
        eeg_test_all.append(y_test)
        noise_test_all.append(y_test_noise)
        label_test_all.append(np.full(sn_test.shape[0], label_id))

        test_group_sizes[artifact_name] = int(eeg_test_aug.shape[0])
        label_to_artifact[label_id] = artifact_name

    X_train = np.concatenate(sn_train_all, axis=0)
    y_train = np.concatenate(eeg_train_all, axis=0)
    y_train_noise = np.concatenate(noise_train_all, axis=0)
    label_train = np.concatenate(label_train_all, axis=0)

    train_idx = np.random.permutation(X_train.shape[0])
    X_train = X_train[train_idx]
    y_train = y_train[train_idx]
    y_train_noise = y_train_noise[train_idx]
    label_train = label_train[train_idx]

    X_val = np.concatenate(sn_val_all, axis=0)
    y_val = np.concatenate(eeg_val_all, axis=0)
    y_val_noise = np.concatenate(noise_val_all, axis=0)
    label_val = np.concatenate(label_val_all, axis=0)

    X_test = np.concatenate(sn_test_all, axis=0)
    y_test = np.concatenate(eeg_test_all, axis=0)
    y_test_noise = np.concatenate(noise_test_all, axis=0)
    label_test = np.concatenate(label_test_all, axis=0)

    X_train = np.expand_dims(X_train, axis=1)
    y_train = np.expand_dims(y_train, axis=1)
    y_train_noise = np.expand_dims(y_train_noise, axis=1)

    X_val = np.expand_dims(X_val, axis=1)
    y_val = np.expand_dims(y_val, axis=1)
    y_val_noise = np.expand_dims(y_val_noise, axis=1)

    X_test = np.expand_dims(X_test, axis=1)
    y_test = np.expand_dims(y_test, axis=1)
    y_test_noise = np.expand_dims(y_test_noise, axis=1)

    if save_splits:
        os.makedirs(f"{output_root}/data_for_train", exist_ok=True)
        os.makedirs(f"{output_root}/data_for_val", exist_ok=True)
        os.makedirs(f"{output_root}/data_for_test", exist_ok=True)

        np.save(f"{output_root}/data_for_train/X_train.npy", X_train)
        np.save(f"{output_root}/data_for_train/y_train.npy", y_train)
        np.save(f"{output_root}/data_for_train/y_train_noise.npy", y_train_noise)
        np.save(f"{output_root}/data_for_train/label_train.npy", label_train)

        np.save(f"{output_root}/data_for_val/X_val.npy", X_val)
        np.save(f"{output_root}/data_for_val/y_val.npy", y_val)
        np.save(f"{output_root}/data_for_val/y_val_noise.npy", y_val_noise)
        np.save(f"{output_root}/data_for_val/label_val.npy", label_val)

        np.save(f"{output_root}/data_for_test/X_test.npy", X_test)
        np.save(f"{output_root}/data_for_test/y_test.npy", y_test)
        np.save(f"{output_root}/data_for_test/y_test_noise.npy", y_test_noise)
        np.save(f"{output_root}/data_for_test/label_test.npy", label_test)

    meta = {
        "artifact_types": list(artifact_types),
        "snr_levels_db": snr_levels_db.tolist(),
        "test_group_sizes": test_group_sizes,
        "label_to_artifact": label_to_artifact,
    }

    print("Dataset ready to use.")

    if return_test and return_meta:
        return [
            X_train, y_train, y_train_noise, label_train,
            X_val, y_val, y_val_noise, label_val,
            X_test, y_test, y_test_noise, label_test,
            meta,
        ]
    if return_test:
        return [
            X_train, y_train, y_train_noise, label_train,
            X_val, y_val, y_val_noise, label_val,
            X_test, y_test, y_test_noise, label_test,
        ]
    return [X_train, y_train, y_train_noise, label_train, X_val, y_val, y_val_noise, label_val]


if __name__ == "__main__":
    prepare_data(combin_num=11, train_per=0.8, noise_type="d4pm")