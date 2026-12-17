# ANPR system: vehicle access control by license plates on a single-board computer

A barrier stand that recognises a car's license plate and decides "allowed / denied".
Everything runs on an Orange Pi Zero 2W; a phone serves as the camera; the result is shown by a lamp.
No images are sent to a server.

```
Camera -> Plate detector -> Character recognition -> Access rule -> Lamp
          (YOLOv9-t, CNN)   (CCT-XS transformer,     (list of allowed plates
                             fine-tuned)              + confidence of each character)
```

## What is in the repository
| Folder | What |
|---|---|
| `anpr/` | The application: camera, recognition, plate normalisation, decision, LEDs, status page |
| `tests/` | Unit tests (`pytest`) |
| `deploy/`, `tools/` | Installation on the board, image build (secrets come from a local `.env`, never committed) |
| `models/finetuned/` | Our fine-tuned plate OCR model for Ukrainian plates |
| `thesis/` | Research code for the conference thesis: model comparison, the access rule, system evaluation, fine-tuning |

## Main results (open AUTO.RIA data, 1739 test plates, 7 shooting conditions)
| Result | Value |
|---|---|
| Fine-tuned recognition model, mean exact accuracy | 87.5 % -> 95.3 %, same speed |
| Access rule by network confidence, 5 % limit on foreign plates | admits 92.5 % of own plates with one reading error |
| Recognition unit with the rule and the fine-tuned model | 99.2 % of own plates admitted |
| Whole chain on full car photos | 96.6 % of own cars admitted |

## Run
```
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python -m pytest
.venv/Scripts/python -m anpr check path/to/photo.jpg
```

## Data and licenses
Research data: AUTO.RIA Numberplate datasets, CC BY 4.0, Copyright ARS Online OU (https://nomeroff.net.ua/datasets/);
not included here, downloaded by the scripts in `thesis/`. Base models: fast-alpr / fast-plate-ocr / open-image-models (MIT).

Authors: А. А. Лігутко, Д. К. Подзігун, К. К. Щаканалієв (СА-24б, VNTU); supervisor Г. В. Горячев.
