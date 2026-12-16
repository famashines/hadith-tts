# Changelog

All notable changes to this project are in this file. The form is that of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-16

The model file is new. Download `hadith-tts-0.2.0.onnx` (SHA-256
`899c48d01103e3de24bca1a674d85a68f367de6255f4f1b47c9d910c6ff7180a`). Its inputs and outputs are
those of version 0.1.0, and the input `voice` now takes 0 or 1. All values below are machine
measures (`results/release-0.2.0.md`). No person listened for them.

### Added

- A second voice: `synth.py --voice 1`. It is a machine voice, designed from a text description with
  VoxCPM2 (Apache-2.0), and not a recording of a person. Against version 0.1 in a paired comparison:
  - the machine score of naturalness (UTMOS) is 2.68 against 2.50, and the pitch moves more: a spread
    of 2.61 against 1.94 semitones;
  - the word error rate of a recogniser on 204 hadith is 2.44% against 4.04%;
  - the recogniser writes 6.4% of the narrator names in another way, against 13.8% (300 names that
    are not in the training).
- Voice 1 has its own values for the last sound before a stop, vowels too (`results/task10-levels.md`).
  `--lift-ends` scales them.
- `--voice` for `eval.py`, `vowels.py`, `quality.py`, `timestamps.py` and `lengths.py`.

### Changed

- Voice 0, the default, is the voice of version 0.1 after more training. In the paired comparison its
  word error rate on 204 hadith is 3.64% against 4.04%. Its error rates on the 205 test texts, its
  naturalness and its narrator names show no clear change.
- The word times are nearer to a forced alignment: 99.5% (voice 0) and 99.2% (voice 1) of the words
  are within 40 ms. Version 0.1 had 98.0%.
- The speed for a long hadith with voice 0 is now `--speed 0.93` (before: 0.91). Voice 1 needs no speed
  value: at speed 1 it is 9 to 12% slower than the reader of the training recordings.

### Not changed

- The default is voice 0. To get the new voice, use `--voice 1`.
- The two voices are below real recordings: UTMOS 2.50 and 2.71 on the test clips, and 3.20 for the
  recordings of the reader.
- In voice 0 the last sound before a stop is still about 10% shorter than that of the reader. In voice 1
  the end of a sentence can be creaky; this was not examined.
- No listener and no reader of Classical Arabic has checked the audio.

## [0.1.2] - 2026-12-14

The model file is the file of version 0.1.0. No new download is necessary.

### Changed

- `synth.py` adds a short room decay after the speech (`--tail <dB>`, 300 ms), because the sound
  of the model falls to near silence after a stop (`results/ends-0.1.2-tail.md`). The value is the
  gain of the decay response in dB (default 44; a larger value is quieter); the full tail has
  about 17 dB less energy than the direct sound. `--tail 0` gives the audio of version 0.1.1. The word times do
  not change. No listener has checked the result.

### Added

- `synth.py --stretch-ends <factor>`: the last sound before each stop longer. The default is 1
  (off), because 1.12 makes the word error rate of the recogniser 0.12 to 0.27 points worse.
  With a factor other than 1, `synth.py` needs the package `onnx`: it lets the speed input of the
  model file take one value for each sound, in memory. The model file does not change.
- `eval.py --ends`, `vowels.py --ends` and `ends.py --case`: the measures with the processing of
  `synth.py` at the stops. `ends.py --case LIFT STRETCH TAIL` replaces `ends.py --lift`: the
  command of `results/ends.md` is now `uv run ends.py --onnx hadith-tts-0.1.onnx --case 6 1 0
  --case 8 1 0`.

### Not changed

- The last sound before a stop is still about 10% shorter than that of the reader.
- The voice is still that of the small model of version 0.1, with little expression. A new voice
  from a larger speech model is the next step.
- The tail costs 0.0 to 0.3 points of word error rate in the 6 test rows (about 0.2 on the hadith set) and 0.02 of UTMOS, and it did not pass 1 of the 6 rows of the gate that was written before the measurement (205 short clips, lead 300: +0.30 ± 0.30).

## [0.1.1] - 2026-12-14

The model file is the file of version 0.1.0. No new download is necessary.

### Changed

- `synth.py` makes the last consonant before a pause louder, because the model makes it weaker
  than the reader does (`results/ends.md`). The gain goes from 0 dB at the start of the
  consonant to 8 dB at its end. `--lift-ends <dB>` sets the value, and `--lift-ends 0` gives
  the audio of version 0.1.0. The word times do not change. No listener has checked the
  result.

### Added

- `ends.py`: measures the level of the last consonant before a pause, for the reader and for
  the model.
- `eval.py --lead <ms>`: silence before each clip or part that the recogniser reads. The
  default is 0, as for the released values.
- `rare_pairs.py names`: the narrator names and the sound pairs of the hadith text that have
  no example in the training text.

## [0.1.0] - 2026-12-13

### Added

- The model file `hadith-tts-0.1.onnx` with `hadith-tts-0.1.json`: one voice for Classical
  Arabic, 24 kHz, about 4.5 million parameters, for ONNX Runtime on a CPU.
- The front end `hadith_tts`: Arabic text with full vowel marks to the sounds of the model,
  the parts of a long text, and the position and the time of each word.
- `synth.py`: one text, or one hadith by book and number, to a wave file and a JSON file with
  the word times.
- The training and measurement programs, with the measured results in `results/release.md`.
- `README.md`, `MODEL_CARD.md`, `LICENSE` and `NOTICE`.

[0.2.0]: https://github.com/famashines/hadith-tts/releases/tag/v0.2.0
[0.1.2]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.2
[0.1.1]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.1
[0.1.0]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.0
