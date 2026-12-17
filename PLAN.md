# ANPR barrier: plan

Two separate tracks. They share only the idea "check a plate against a list". They are planned, built and judged separately.

| Track | What | Status |
|---|---|---|
| A. Board stand | Orange Pi Zero 2W + its kit camera recognises a plate and lights green / red / yellow | active, plan below |
| B. Guard's phone | the guard points an Android phone at a plate instead of searching a paper notebook | idea recorded, parked, discussed later |

---

## Track A. Board stand (Orange Pi Zero 2W)

### Goal
A stand, not a product: it proves the whole chain works on cheap hardware.
Press a button on the board -> the kit camera takes frames -> the board reads the plate -> checks a local list -> an LED shows
green (in list), red (read clearly, not in list) or yellow (cannot read). Every attempt is written to a log.

### Hardware we have (from the photos, 2026-11-16)
| Part | Fact | Basis |
|---|---|---|
| Main board | Orange Pi Zero 2W, Allwinner H618, 4x Cortex-A53 1.5 GHz | photo + vendor specs |
| RAM | **4 GB** | label on the board's bottom "OPi zero2W 4G" (photo 2026-11-26) |
| Kit (photo 2026-11-26) | mini-HDMI to HDMI cable; USB-C power supply with inline switch; acrylic case; camera not shown | photo |
| Extension board | "ZERO 2W 24PIN EXTEND V1.0": Ethernet 100 Mbit, 2x USB 2.0, 3 buttons, 3.5 mm jack | photo |
| Camera | in the kit, type **unconfirmed**. Zero 2W has no CSI connector, so a USB camera is expected | operator's words + vendor manual |
| Storage | microSD (size, OS installed or not: unknown) | open |
| Power | USB-C 5 V, needs 2 A or more | vendor specs |

### Expected performance (judgment, untested)
About 1-2 s per frame with small ONNX models (plate detector + tiny OCR), about 300-500 MB RAM for the app.
Fits a 1 GB board only with the optimisations below.

### Optimisation rules
1. OS without desktop (Debian / Armbian, console only).
2. Small ONNX models, loaded once at start; the app stays running.
3. Two scales: find the plate on a downscaled frame, read characters from the full-size crop.
4. Frames on button press only, no constant video processing.
5. zram instead of swap on the microSD.
6. Minimal writes: one log row per attempt, photo only for red / yellow.
7. systemd service with auto-restart and start on boot.
8. Small heatsink on the CPU.

### Stages and gates
| # | Stage | Who | Board needed? | Effort | Gate to move on |
|---|---|---|---|---|---|
| S0 | Facts about the board: RAM, camera type, microSD, power supply, OS present | friend (owner of the board) | yes, 15 min | 15 min | five facts known |
| S1 | Full software on the PC: capture, detector + OCR, normalisation (Cyrillic/Latin, 0/O), fuzzy match, SQLite list + log, GPIO LEDs and button with a "fake" mode for the PC | Claude | **no** | ~1 day | at least 8 of 10 open photos of Ukrainian plates read correctly; tests pass |
| S2 | Package for the board: `install.sh`, `selfcheck.py` (PASS / FAIL per part: camera, models, RAM, speed, GPIO), step-by-step README in Ukrainian for the friend, systemd service | Claude | **no** | ~0.5 day | selfcheck passes on the PC in fake mode, and a broken variant (camera missing) fails with a clear message |
| S3 | Install on the board (route 1, 2 or 3 below) | Claude + friend | yes | 1-3 h | selfcheck PASS on the board |
| S4 | Stand demo: printed plate or plate photo in front of the camera, press the button | friend / operator | yes | 30 min | 20 attempts logged, at most 3 s each, RAM at most 70 % |
| S5 | Polish (optional): motion trigger instead of button, speed, relay instead of LED | Claude | yes | later | decided after S4 |

S1 and S2 do not need the board. The software can be written and checked now and handed to the friend.

### How the software reaches the board
| Route | How it works | Loop speed | What it needs |
|---|---|---|---|
| **1. Remote access (recommended)** | Board on the router by cable. Friend runs one install command for Tailscale (free private network) and shares the board. Claude connects by SSH from the operator's PC and debugs directly | minutes | friend agrees to share; internet at the board |
| 2. Friend installs it | Friend copies the folder to the board, runs `install.sh`, then `selfcheck.py`, and sends back the report file | hours / days per round | friend can run 3 terminal commands |
| 3. Board with the operator | Operator brings the board home, plugs it into his router; Claude connects over the local network | minutes | the board is physically with the operator |

Route 2 always stays possible as the fallback: the self-check report is designed so one message tells what broke.

### Risks
| Risk | Severity | Answer |
|---|---|---|
| Small OCR model reads Ukrainian plates poorly | main unknown | S1 gate on real photos; fallback: other OCR model |
| Camera turns out to be a ribbon (CSI) module | medium | not usable on Zero 2W without an adapter; then a USB webcam (~300-500 UAH) |
| 1 GB RAM version | low | optimisation rules 1, 2, 5 |
| Wi-Fi quirks of Zero 2W in some Linux builds | medium | use the Ethernet port |
| Friend is not used to Linux terminal | medium | route 1, or a README with copy-paste commands |

### Open questions
1. RAM size, camera type, microSD, power supply, is an OS already installed (stage S0).
2. Which route: 1, 2 or 3.
3. Are LEDs + resistors available (about 20 UAH) or do we use a monitor / the console output first.

---

## Track B. Guard's phone (parked)

**The idea in the operator's words:** the guard steps out to the car. Instead of searching a paper notebook for about 3 minutes,
he points an Android phone at the plate and instantly knows whether to let the car in.

Not mixed with track A: different device, different user, different code.

Notes kept from the analysis on 2026-11-15, to start from when the track opens:
- Ukrainian plates use only 12 letters (А В Е І К М Н О Р С Т Х), all look like Latin, so an offline Latin text recogniser
  (Google ML Kit) can read them; then normalise and compare with the list.
- Fallback for dirty plates: type 4 digits, see all matches from the list.
- Zero-cost feasibility test before any build: Google Lens on 10-20 real plates (approximate: Lens partly uses the cloud).
- Open decisions: where the list lives and who updates it; offline copy; journal or not.
