# Fine-tuned plate OCR model (Ukrainian plates)

`cct_xs_v2_ua_finetuned.onnx` is the CCT-XS v2 plate recognition model fine-tuned on Ukrainian license plates.
Use it with `plate_config.yaml` (same input and alphabet as the base model: 64 x 128 RGB, 10 slots, `0-9A-Z_`).

| | Base model | Fine-tuned |
|---|---|---|
| Exact plates, mean over 7 shooting conditions (1739 test plates) | 87.5 % | 95.3 % |
| Motion blur 5 % of width | 65.8 % | 93.4 % |
| Width reduced to 48 px | 81.4 % | 91.5 % |
| Rotation 10 degrees | 73.4 % | 87.1 % |
| Time per plate on a PC (CPU) | 1.3 ms | 1.2 ms |

On clean full photographs both models admit the same share of own cars (229 of 237); the gain is under blur,
low resolution and rotation. Details and code: `thesis/finetune/`, numbers: `thesis/thesis_numbers.json` (key `finetune`).

## How it was made
- Start: published weights `cct_xs_v2_global` of fast-plate-ocr (MIT license, https://github.com/ankandrew/fast-plate-ocr).
- Data: 122,148 one-line plate crops from the train part of the AUTO.RIA Numberplate OCR UA dataset (2025-01-10),
  CC BY 4.0, Copyright ARS Online OU (https://nomeroff.net.ua/datasets/). Crops whose plate number also occurs in
  the validation or test part were removed (89).
- 12 epochs, AdamW, cosine schedule from 3e-4, batch 128, augmentations in `thesis/finetune/augmentation.yaml`;
  the best epoch was chosen on the validation part under the same 7 conditions (epoch 1).
- Hyperparameters: `hyper_params.json`.
