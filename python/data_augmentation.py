"""Split originals, augment training only, and save three separate datasets.

Run from the project root with python3 python/data_augmentation.py.
"""

import random

import numpy as np
import wand_common as wc


def change_timing(samples, label, rng):
    # Shift the middle of the gesture, keeping the start and end fixed.
    time = np.arange(200)
    phase = np.pi * (time / 199)
    max_shift = 5 if label == "n" else 9
    shift = rng.choice([-1, 1]) * rng.uniform(2, max_shift)
    warp = rng.uniform(-2, 2)
    new_time = time + shift * np.sin(phase) + warp * np.sin(2 * phase)
    new_time[[0, -1]] = [0, 199]

    # All three axes must follow the same timeline.
    result = np.empty_like(samples)
    for axis in range(3):
        result[:, axis] = np.interp(new_time, time, samples[:, axis])
    return result


def rotate(samples, label, rng):
    # A slightly different grip, held constant throughout the recording.
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    max_angle = 5 if label == "n" else 7
    angle = np.deg2rad(rng.uniform(1, max_angle))

    # Rodrigues' rotation formula.
    along_axis = np.outer(samples @ axis, axis)
    return (samples * np.cos(angle)
            + np.cross(axis, samples) * np.sin(angle)
            + along_axis * (1 - np.cos(angle)))


def augment(line, rng):
    label, *values = line.split(",")
    original = np.array(values, dtype=float).reshape(200, 3)
    samples = change_timing(original, label, rng)
    samples = rotate(samples, label, rng)

    # Vary the movement amplitude without scaling the mean acceleration.
    gain = rng.uniform(0.94, 1.06)
    samples += (gain - 1) * (samples - samples.mean(axis=0))

    # Keep the added noise small for nearly stationary recordings.
    movement = np.linalg.norm(original.std(axis=0))
    noise_std = min(rng.uniform(4, 14), 0.08 * movement)
    samples += rng.normal(0, noise_std, samples.shape)

    # Use the same range and CSV layout as the original recordings.
    values = np.clip(np.rint(samples), -32768, 32767).astype(int)
    return label + "," + ",".join(map(str, values.flatten()))


def create_dataset(train, validation, test):
    rng = np.random.default_rng(20261215)
    shuffle = random.Random(42)
    originals = train + validation + test
    mixed_train = list(train)

    # Double the full dataset and balance the three training classes.
    target, remainder = divmod(len(train) + len(originals), 3)
    for index, label in enumerate(["w", "o", "n"]):
        group = [(person, line) for person, line in train if line[0] == label]
        needed = target - len(group)
        if index < remainder:
            needed += 1
        if not group or needed < 0:
            raise ValueError(f"Cannot balance class {label}. Check the original data.")

        # Use each recording once before picking any of them again.
        indices = []
        while len(indices) < needed:
            indices.extend(rng.permutation(len(group)))

        for i in indices[:needed]:
            person, line = group[i]
            mixed_train.append((person, augment(line, rng)))

    shuffle.shuffle(mixed_train)
    wc.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", mixed_train), ("validation", validation), ("test", test)]:
        output = wc.PROCESSED_DIR / f"{name}.csv"
        with output.open("w") as file:
            for person, line in rows:
                # Keep the person for evaluation reports: person,label,600 values.
                file.write(f"{person},{line}\n")
        print(f"{output}: {len(rows)} recordings")

    print(f"Training: {len(train)} original + {len(mixed_train) - len(train)} augmented")
    return mixed_train


if __name__ == "__main__":
    recordings = wc.load_recordings()
    train, validation, test = wc.split_recordings(recordings)
    create_dataset(train, validation, test)
