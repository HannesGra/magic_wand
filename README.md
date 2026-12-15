# magic_wand
Gesture-recognizing magic wand on an Arduino Nano 33 BLE. By Hannes, Albin and Blendona.

## Training

Run these commands from the project root, with the virtual environment active:

```bash
python python/data_augmentation.py
python python/train.py
python python/evaluate.py
python python/save_weights.py
```

The augmentation script splits the original `data/recordings_*.csv` files first.
It saves three files in `data/processed_data/`: `train.csv`, `validation.csv`,
and `test.csv`. Only training contains augmented recordings. Each row stores
the person, label, and 600 sensor values; Python removes the person before
sending the recording to the board.

Training and evaluation both use these saved files without splitting them again.
The training report in `evaluate.py` includes augmented recordings; validation
and test reports use originals only. The old combined `data/processed_data.csv`
is not used.

After collecting more originals, run augmentation again before starting a new
training run. Regenerating the files replaces the previous split, so keep them
unchanged between training and evaluation. `train.py` resets the network each
time it starts. Keep the board powered until its trained weights are saved.
