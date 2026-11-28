# Train LiveKit WakeWord models

The local workflow uses the pretrained LiveKit v2.1.3 encoders and runs on CPU. It samples augmentation audio from training, selects the checkpoint and operating threshold on validation, and scores held-out audio after calibration.

## Set up the trainer

Use Python 3.12 in the virtual environment from [dataset setup](datasets.md), or create a separate one. Run from the repository root. Download the [trainer source](https://github.com/livekit/livekit-wakeword/archive/refs/tags/v2.1.3.zip) and the [encoder archive](https://github.com/livekit/livekit-wakeword/releases/download/v2.0.0/encoders.tar.gz) as `target/source.zip` and `target/encoders.tar.gz`.

```powershell
$hash = (Get-FileHash target/encoders.tar.gz -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne "a13a83c34752f6e1c20c47f1b048c02217f6d147ee721ea101eb58e59d4922e7") {
    throw "Unexpected LiveKit encoder archive SHA-256"
}
Expand-Archive target/source.zip -DestinationPath target
tar -xzf target/encoders.tar.gz -C target
git apply --directory=target/livekit-wakeword-2.1.3 scripts/livekit-wakeword-cpu.patch
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu torchaudio==2.10.0+cpu
python -m pip install -r requirements/train.txt
python -m pip install --no-deps ./target/livekit-wakeword-2.1.3
```

The patch enables single-process CPU loading, deterministic sampling, and per-step checkpoint evaluation. See [LiveKit's training guide](https://github.com/livekit/livekit-wakeword/blob/v2.1.3/client/python/TRAINING.md) for the upstream trainer.

## Standard and Micro ONNX

```powershell
$encoders = "target/encoders"
$corpus = "datasets/goodwin"
$standard = "runs/goodwin-standard"
$micro = "runs/goodwin-micro"

python scripts/wakeword_train_livekit.py --dataset $corpus --encoders $encoders --out $standard
python scripts/wakeword_eval_livekit.py --dataset $corpus --encoders $encoders --out $standard
python scripts/wakeword_plot_livekit.py --run $standard

python scripts/wakeword_train_livekit.py --dataset $corpus --encoders $encoders --out $micro --tier micro --teacher "$standard/selected.pt" --steps 600 --checkpoint-every 50 --threads 4 --party-probability 0.15 --distillation-weight 0.75 --near-miss-count 12
python scripts/wakeword_eval_livekit.py --dataset $corpus --encoders $encoders --out $micro --tier micro
python scripts/wakeword_plot_livekit.py --run $micro
```

The calibrated ONNX files are `$standard/goodwin.onnx` and `$micro/goodwin_micro.onnx`. The evaluator maps the selected operating point to 0.50, using a 1% false-alarm budget on negative validation clips. It writes `calibration.json`, `evaluation.json`, score traces, and per-clip predictions. Use `--training-only` with the plot script to inspect the training curves before evaluating.

For a different wake phrase, set `--phrase` in training and use `--name` in evaluation to choose the export filename. Use separate run directories for different variants. A dedicated test corpus can be passed with `--test-dataset`.

### «Игорь» Standard, Micro and INT8

Use the augmented manifest in `datasets/igor`. The export maps the validation-selected boundary to 0.575, the Goodwin ONNX threshold at 50% sensitivity.

```powershell
python scripts/wakeword_train_livekit.py --dataset datasets/igor --encoders $encoders --out runs/igor-standard --phrase "Игорь" --steps 1200 --threads 6 --checkpoint-every 150 --near-miss-count 12 --party-probability 0.15 --label-delay-ms 100 --close-negative-pattern '\b(?:игор[яюеё][а-яё]*)\b' --extra-close-negative-copies 2
python scripts/wakeword_eval_livekit.py --dataset datasets/igor --encoders $encoders --out runs/igor-standard --name igor-standard --score-threshold 0.575
```

Distill the Standard checkpoint into a Micro detector. A second pass starts from the best Micro checkpoint and reduces the distillation weight. Compare checkpoints by recall at the 1% validation false-alarm clip budget, breaking ties by validation average precision. The training script includes the initial checkpoint in that comparison.

```powershell
$corpusArgs = @("--dataset", "datasets/igor", "--encoders", $encoders)
$trainArgs = @("--phrase", "Игорь", "--tier", "micro", "--teacher", "runs/igor-standard/selected.pt",
    "--checkpoint-every", "100", "--near-miss-count", "12", "--party-probability", "0.15",
    "--label-delay-ms", "100", "--close-negative-pattern", '\b(?:игор[яюеё][а-яё]*)\b',
    "--extra-close-negative-copies", "2")
python scripts/wakeword_train_livekit.py @corpusArgs @trainArgs --out runs/igor-micro --distillation-weight 0.75 --steps 1000 --threads 6
$micro = "runs/igor-micro-refined"
python scripts/wakeword_train_livekit.py @corpusArgs @trainArgs --out $micro --init-checkpoint runs/igor-micro/selected.pt --distillation-weight 0.25 --seed 43 --steps 900 --threads 5
python scripts/wakeword_eval_livekit.py @corpusArgs --out $micro --tier micro --name igor --score-threshold 0.575
python scripts/wakeword_quantize_livekit.py @corpusArgs --out $micro --name igor
```

### Expanded «Егор» settings

The expanded run uses the original corpus for the held-out test and an expanded corpus for training and validation. The extra training supervision extends the positive label by 120 ms and oversamples the closest negative utterances. Evaluation uses the original annotations.

```powershell
$corpus = "datasets/egor/expanded"
$test = "datasets/egor"
$standard = "runs/egor-standard"
$micro = "runs/egor-micro"
$boundary = @("--label-delay-ms", "120", "--close-negative-pattern",
    '\b(?:егор[аувкш][а-я]*|его р[а-я]+|с гор)\b', "--extra-close-negative-copies", "5",
    "--party-probability", "0.15", "--near-miss-count", "12")

python scripts/wakeword_train_livekit.py --dataset $corpus --phrase "Егор" --encoders $encoders --out $standard --steps 800 --threads 6 @boundary
python scripts/wakeword_eval_livekit.py --dataset $corpus --test-dataset $test --encoders $encoders --out $standard --name egor
python scripts/wakeword_train_livekit.py --dataset $corpus --phrase "Егор" --encoders $encoders --out $micro --tier micro --teacher "$standard/selected.pt" --steps 600 --threads 4 --checkpoint-every 50 --distillation-weight 0.75 @boundary
python scripts/wakeword_eval_livekit.py --dataset $corpus --test-dataset $test --encoders $encoders --out $micro --tier micro --name egor
```

## Optional Micro INT8 TFLite export

After evaluating the Micro ONNX, use the same run directory, corpus, and export name to convert to TFLite. Quantization ranges use training audio. The INT8 threshold is selected separately on validation.

```powershell
python -m pip install -r requirements/quantize.txt
python scripts/wakeword_quantize_livekit.py --dataset datasets/goodwin --encoders $encoders --out runs/goodwin-micro --name goodwin
```

The example writes `goodwin_micro.tflite`, `tflite_calibration.json`, and `tflite_evaluation.json` into the run directory.

## ESPHome microWakeWord

Use a separate Python 3.12 environment for the microWakeWord trainer. It builds a streaming MixedNet that takes three 10 ms microfrontend frames per inference. The model requires a microWakeWord runtime.

```powershell
git clone https://github.com/kahrendt/microWakeWord.git target/microWakeWord
git -C target/microWakeWord checkout 4665173cd35f1cff9a61e06fc427f124766c488e
python -m venv .venv-microwakeword
$py = ".venv-microwakeword/Scripts/python.exe"
& $py -m pip install -r requirements/microwakeword.txt
$env:PYTHONPATH = (Resolve-Path target/microWakeWord).Path
$corpus = "datasets/goodwin"
$run = "runs/goodwin-microwakeword"
& $py scripts/wakeword_microwakeword.py prepare --dataset $corpus --out $run --steps 3000
& $py scripts/wakeword_microwakeword.py train --out $run
& $py scripts/wakeword_microwakeword.py export --out $run --checkpoint best_weights
& $py scripts/wakeword_microwakeword.py export --out $run --checkpoint last_weights
& $py scripts/wakeword_microwakeword.py evaluate --dataset $corpus --out $run
```

You can also export intermediate checkpoints from `$run/trainer/train` by passing `train/<checkpoint>` without the `.weights.h5` suffix. Evaluation selects the quantized checkpoint, ESPHome threshold and averaging window on validation audio with a 1% false-alarm clip budget. It then writes `goodwin-microwakeword.tflite`, `evaluation.json`, and `test_predictions.jsonl` from the selected model. The ESPHome manifest additionally needs a tensor arena size verified with TFLite Micro.
