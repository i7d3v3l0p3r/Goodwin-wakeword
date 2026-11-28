# Model notes

The ONNX models use the LiveKit WakeWord v2 streaming format. Standard takes PCM features directly. Micro takes log-mel frames and recurrent state. Goodwin computes the Micro frontend from 16 kHz PCM. LiteRT runs the INT8 TFLite variant with the corresponding quantized Micro frontend and state.

## «Гудвин»

The ONNX files match the models bundled by Goodwin. The Standard model was fine-tuned locally and the Micro model was distilled from the selected Standard checkpoint. These streaming results use 613 held-out clips and thresholds selected on validation.

| Model | Score threshold | Hits / 290 | False alarm clips / 323 |
| --- | ---: | ---: | ---: |
| Standard ONNX | 0.50 | 266 | 6 |
| Micro ONNX | 0.50 | 191 | 0 |
| Micro INT8 TFLite | 0.390625 | 209 | 6 |

### ESPHome microWakeWord

The 40,448-byte [microWakeWord model](esphome/goodwin-microwakeword.tflite) is a streaming INT8 MixedNet trained from scratch on the «Гудвин» corpus. It takes three 10 ms microfrontend frames per inference. Both the model and its [ESPHome manifest](esphome/goodwin-microwakeword.json) are attached to the GitHub release.

```yaml
micro_wake_word:
  models:
    - model: https://github.com/i7d3v3l0p3r/Goodwin-wakeword/releases/download/v0.3.0/goodwin-microwakeword.json
```

With the manifest's threshold and eight-frame averaging window, TFLite Micro on x86-64 detected 228 of 290 synthetic positives with zero false alarms on 323 held-out negative clips. Median latency after the word was 160 ms. ESP32 hardware performance has yet to be measured.

## «Егор»

These are the ONNX exports from the expanded training run with the original 797-clip held-out set. Both use a calibrated score threshold of 0.50.

| Model | Human hits / 11 | Synthetic hits / 130 | False alarm clips / 656 |
| --- | ---: | ---: | ---: |
| Standard ONNX | 5 | 83 | 3 |
| Micro ONNX | 6 | 61 | 3 |

The small human test set contains three isolated pronunciations and eight occurrences inside a sentence. The recorded results describe offline WAV evaluation. Detection rates on the physical Station may differ.

## «Артём»

The expanded models were trained with 2,990 positive clips, including 2,628 synthesized through OpenRouter. The [phrase profile](../profiles/artem.json) includes isolated pronunciations, commands, and close negatives such as «Артёму» and «Артёмушка». Training also uses Silero V4 and Piper synthetic speech and background audio from MUSAN and Russian FLEURS. Each operating threshold was selected on validation.

The original test includes 11 Common Voice recordings and 98 synthetic positives. The additional synthetic test uses 16 new prompts from 22 voice groups held out from training and validation.

| Model | Score threshold | Human hits / 11 | Original synthetic hits / 98 | Original false alarm clips / 141 | New test hits / 165 | New false alarm clips / 169 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard ONNX | 0.50 | 9 | 61 | 0 | 131 | 18 |
| Micro ONNX | 0.50 | 5 | 49 | 0 | 91 | 10 |
| Experimental Micro INT8 TFLite | 0.46484375 | 5 | 38 | 0 | 80 | 4 |

Goodwin's default ONNX threshold of 0.575 yielded zero Standard hits on both offline tests. Goodwin's ONNX sensitivity of about 64% corresponds to the operating threshold of 0.50. The 451,032-byte INT8 model requires a Goodwin build with the Micro TFLite runtime.

## «Игорь»

The original corpus contains 30,018 clips, including speech from 37 local voices or voice variants and 691 OpenRouter voice groups. Six Wikimedia Commons recordings were used in training. The Micro model was distilled from Standard. Both ONNX thresholds correspond to 50% sensitivity in Goodwin. The INT8 model requires the LiveKit Micro TFLite runtime.

For v0.4.1, Micro was fine-tuned from the v0.4.0 checkpoint using three additional isolated «Игорь» recordings. INT8 was exported again using training audio for quantization and validation audio to select its threshold. Three isolated «Игорь» recordings and 12 isolated «Егор» recordings from HowToPronounce were held out by contributor. Clips were screened for agreement with Whisper, which may favor clearer pronunciations. [«Игорь» recordings](https://www.howtopronounce.com/russian/игорь) · [«Егор» recordings](https://www.howtopronounce.com/russian/егор)

The original human test contains 124 positives and 66 «Егор» negatives from Golos, Common Voice and Russian LibriSpeech. The full original test also includes synthetic speech, backgrounds and acoustic variants. Each version ran on the same 16 kHz audio.

| Model | Threshold | New isolated «Игорь» hits / 3 | New isolated «Егор» false alarms / 12 | Original human «Игорь» hits / 124 | Original human «Егор» false alarms / 66 | Full original test hits / 1,158 | Full original test false alarms / 1,200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Micro ONNX v0.4.0](https://github.com/i7d3v3l0p3r/Goodwin-wakeword/releases/tag/v0.4.0) | 0.575 | 1 | 0 | 35 | 0 | 656 | 7 |
| [Micro ONNX v0.4.1](igor-micro.onnx) | 0.575 | 3 | 0 | 39 | 0 | 751 | 9 |
| Micro INT8 TFLite v0.4.0 | 0.58203125 | 2 | 0 | 23 | 0 | 499 | 6 |
| [Micro INT8 TFLite v0.4.1](igor-micro-int8.tflite) | 0.578125 | 3 | 0 | 30 | 0 | 651 | 6 |

Both Micro versions detected the two isolated «Игорь» recordings in the original human set. The five isolated positives give a limited estimate of performance. [Standard ONNX](igor-standard.onnx) scored 84/124 on the original human positives and 0/66 false alarms at 0.575. On the full original test it scored 1,040/1,158 with 15/1,200 false alarms.

These offline measurements use ONNX Runtime and LiteRT on a computer. Goodwin’s Rust Micro runtime was also checked on all 15 new held-out clips. See the [training guide](../docs/training.md) for the base training and export commands.

The [model catalog](catalog.json) lists the LiveKit models and their runtimes. The release also includes the ESPHome files. See the model [license](LICENSE) and [notice](NOTICE) for attribution and terms.
