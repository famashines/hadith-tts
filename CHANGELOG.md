# Changelog

All notable changes to this project are in this file. The form is that of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `synth.py --band <Hz> <dB> <Q>`: a peaking cut after the room decay, with zero phase. It is off
  by default, so the audio of both voices does not change. `--band-spare <ms>` keeps the cut off
  during 14 hissing, pharyngeal and uvular sounds. Both are under test for a resonance of voice 1
  near 3.75 kHz.

## [0.3.1] - 2026-12-24

The model file is the file of version 0.3.0. No new download is necessary. All values below are
machine measures (`results/evaluation/release-0.3.1.json`). No person listened for them.

### Changed

- Voice 1: `synth.py` adds the room decay only in the pauses, not under the speech. Before, it made
  the voice sound as in a small room. On 1,000 hadith that were not used before, paired against
  version 0.3.0:
  - the sounds decay faster in the speech: 451 dB/s against 398;
  - the phone error rate is 0.54% against 0.76%, and the word error rates show no clear change;
  - the share of the stops with a lost or changed sound is 16.9% against 16.0%;
  - the machine scores of naturalness and of speech quality are 0.01 lower (UTMOS, DNSMOS);
  - the phone recogniser hears an added ending more often at a stop (0.94 against 0.80 for each
    stop). The probable cause is the recogniser, but no person listened to the ends.
- `--tail-dry 0` gives the audio of version 0.3.0. The word times do not change.
- Voice 0 is not changed.

### Added

- `synth.py --tail-dry <ms>`: the room decay only in the pauses, with a smooth change of this many
  ms at the edges of the speech. The default is 10 for voice 1 and 0 (off) for voice 0.
- `evaluate.py release`: the release decision. A version needs no loss on any rule and a promised
  improvement, on the regression suite and on a blind suite. New measures for reverberation and clicks.

## [0.3.0] - 2026-12-19

The model file is new. Download `hadith-tts-0.3.0.onnx` (SHA-256
`e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896`). It has the weights of version
0.2.0, and its inputs and outputs are those of version 0.2.0. All values below are machine measures
(`results/release-0.3.0.md`). No person listened for them.

### Changed

- Voice 1: each phrase gets a straight line of pitch, drawn at random for that phrase, added to the
  pitch that the model predicts. Before, the pitch fell too far in each phrase, and each phrase had
  the same melody. On 1,000 hadith that were not used before, paired against version 0.2.0:
  - the fall of the pitch in a phrase is -2.37 semitones against -4.17 (the speech that voice 1
    learned from: -2.74);
  - the median correlation between the melodies of two phrases is 0.21 against 0.32;
  - the machine score of naturalness (UTMOS) is 0.04 lower (2.54 against 2.58);
  - the word error rates show no change larger than 0.13 points.
- The draw comes from the sounds of the phrase, so the same text always gets the same melody. The
  values of the line are in the new field `line` of `hadith-tts-0.3.0.json`.
- Voice 0 is not changed. With the same noise its audio is equal to that of version 0.2.0.
- `synth.py` gives both voices the same loudness, about -24 LUFS: a gain of +2.6 dB for voice 0 and
  -9.9 dB for voice 1. Before, voice 1 was 11 dB louder and its files were at full scale.

### Fixed

- The front end reads a short vowel before a Form VIII verb after `و`, `ف` or `ل`: `فَاتَّخَذَ` is
  `f a t t a x a ð`, not `f aː t t a x a ð`. This changes 357 uses of 98 word forms in 320 hadith.
- A joining alef is only at the start of a word or after a prefix: `الطَّالْقَانِيُّ` has a long `aː`
  (26 uses). The ت of an oath (`تَاللَّهِ`) is a prefix.
- Ibn Majah 1106: a full stop inside the name of God is removed (`hadith_tts/corrections.tsv`).
- `quality.py` writes the full command, with `--voice` and `--name`, into its results file.

### Added

- `evaluate.py`: a machine evaluation of the speech, with fixed text suites, independent
  recognisers (Whisper hears each part of a text alone), gates and a fault register
  (`evaluation/defects.json`). The gates of version 0.3.0 are in `results/gate-line-a.md`.
- `pitch.py`: measures the pitch of each phrase, trains copies of the model with changed pitch
  losses, and writes the model file with the line for each phrase (`pitch.py lined`, `pitch.py
  release`). Changed loss weights gave no better model, and a test with two runs of the larger
  model on the same text showed that most of the slope of a phrase is random.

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
