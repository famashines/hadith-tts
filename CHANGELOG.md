# Changelog

All notable changes to this project are in this file. The form is that of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.1.1]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.1
[0.1.0]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.0
