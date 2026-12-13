# Changelog

All notable changes to this project are in this file. The form is that of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.1.0]: https://github.com/famashines/hadith-tts/releases/tag/v0.1.0
