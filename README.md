# hadith-tts

A small text-to-speech model for Classical Arabic hadith text. It makes a wave file and the
time of each word, so that an app can highlight each word while its audio plays.

- Version 0.1.
- About 4.5 million parameters, one ONNX file of 21.4 MB.
- It runs on a CPU with ONNX Runtime. It needs no GPU.
- One voice, 24 kHz.
- The input is Arabic text with full vowel marks.
- Apache-2.0.

In a search on 12 December 2026 we found no other open speech model made for hadith, and no
hadith audio with word times.

Website: https://hadith-tts.famashines.com

## Listen

The [player page](https://hadith-tts.famashines.com/player.html) plays audio of the model and
highlights each word while it sounds.

## Setup

You need `git`, Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

1. Get the code.

   ```
   git clone https://github.com/famashines/hadith-tts.git
   cd hadith-tts
   ```

2. Get the model file. It is an asset of the release
   [v0.1.0](https://github.com/famashines/hadith-tts/releases/tag/v0.1.0).

   ```
   curl -L -O https://github.com/famashines/hadith-tts/releases/download/v0.1.0/hadith-tts-0.1.onnx
   ```

3. Check the SHA-256 of the file. The command must print `hadith-tts-0.1.onnx: OK`.

   ```
   echo "bf8931669c65415ee928b8d24bd380d85adbc888d886a51b64eadf430608a79a  hadith-tts-0.1.onnx" | sha256sum -c
   ```

   On macOS use `shasum -a 256 -c` in place of `sha256sum -c`. The release also has the file
   `SHA256SUMS`.

4. Make the first audio from one text with vowel marks. `uv` installs numpy, onnx, onnxruntime
   and soundfile for this command.

   ```
   uv run synth.py --onnx hadith-tts-0.1.onnx "إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى" --out out
   ```

   The command writes `out/text.wav` (24 kHz, 16 bit, one channel) and `out/text.json`, and it
   prints the length of the audio.

With no `uv`: install the Python packages numpy, onnxruntime and soundfile (and onnx for
`--stretch-ends`), then use
`python3 synth.py` with the same arguments.

The example text is the start of the words of the Prophet in Sahih al-Bukhari, hadith 1. Its
vowel marks are those of [hadith-api](https://github.com/fawazahmed0/hadith-api) (Unlicense).

## Use

### Commands

- **One text.** Put the text in quotation marks, as in "Setup". The files are `text.wav` and
  `text.json`.
- **One hadith by book and number.** The hadith text is not in this repository. This command
  gets the Arabic text of the six books from hadith-api into `data/hadith`:

  ```
  python3 -m hadith_tts.hadith
  ```

  Then give a book (`bukhari`, `muslim`, `abudawud`, `tirmidhi`, `nasai` or `ibnmajah`) and a
  number in place of the text:

  ```
  uv run synth.py --onnx hadith-tts-0.1.onnx bukhari 1 --speed 0.91 --out out
  ```

  The files are `out/bukhari-1.wav` and `out/bukhari-1.json`.
- **Options.** `--out <folder>` sets the folder of the two files. `--threads <n>` sets the CPU
  threads (default 1). `--quiet-pauses <dB>` makes the pauses of the model quieter.
  `--lift-ends <dB>` sets how much louder `synth.py` makes the last consonant before a pause
  (default 8; 0 gives the audio of version 0.1.0). `--tail <dB>` adds a short room decay after
  the speech: the gain of the decay response in dB (default 44; a larger value is quieter; 0
  gives the audio of version 0.1.1). `--stretch-ends <factor>` makes the last sound before each stop longer (default 1:
  off; it makes the recognition test worse).
- `synth.py` needs only the file `hadith-tts-0.1.onnx`. The file `hadith-tts-0.1.json` of the
  release describes the model for other programs; `synth.py` does not read it.

### Speed

`--speed <value>` changes the speed of the voice. The default is 1, and a smaller value is
slower.

- Use `--speed 0.91` for a long hadith. At speed 1 a long hadith is 8 to 9% short against the
  reader of the training recordings.
- A short hadith (15 words) is right at speed 1.
- One value is not right for the two kinds of text.

The word times stay exact at each speed, because they come from the lengths that the model
gives back.

### The fields of a word

`out/text.json` has the field `text` (the input text), the field `words` (one item for each
word, in the sequence of the text), `samples` and `ms` (the length of the audio), and `parts`
(the pieces that the model read one after the other).

| Field of an item of `words` | Meaning |
| --------------------------- | ------- |
| `word` | The word as it is in the text |
| `start_ms`, `end_ms` | The start and the end of the word in the wave file, in milliseconds |
| `start_sample`, `end_sample` | The same times in samples (24,000 samples for one second) |
| `start`, `end` | The position of the word in `text`, in characters: `text[start:end]` is the word. These are not times |
| `number` | The number of the word in the text, from 0 |
| `count` | How many words of the text the item has. It is 1, but for some rare cases (for example a mark that stands alone after a space) |

This command prints the times and the words:

```
python3 -c "import json; [print(w['start_ms'], w['end_ms'], w['word']) for w in json.load(open('out/text.json'))['words']]"
```

### Highlight a word

1. Show the field `text` as it is. Do not normalise it and do not remove characters, or the
   positions `start` and `end` become wrong.
2. Play the wave file.
3. At the play time `t` in milliseconds, find the last item of `words` whose `start_ms` is not
   more than `t`. Highlight the characters from `start` to `end`.
4. Keep the highlight on an item until the next item starts. Thus the highlight does not go
   off in a pause.

An item with no sound has `start_ms` equal to `end_ms`. For the text of the six books the
positions are the same in Python and in JavaScript.

## Benchmarks

The released state is step 55,000 of the second training.

| Measure | hadith-tts 0.1 | Recordings of the reader |
| ------- | -------------- | ------------------------ |
| Size | about 4.5 million parameters; ONNX file 21,371,110 bytes (21.4 MB) | - |
| Speed on one CPU thread | 67 times real time | - |
| Word error rate (WER) | 4.90% | 9.50% |
| Character error rate (CER) | 1.68% | 3.32% |
| UTMOS | 2.50 | 3.20 |
| Word times within 40 ms | 98.0% of the words | - |

How each value is measured:

- **Size.** The number of parameters of the model and the bytes of the ONNX file.
- **Speed.** Seconds of audio for one second of computing, with one CPU thread, on a laptop
  processor. It is not measured on a phone.
- **WER and CER.** A speech recognition model (Whisper large-v3) hears the audio of 205 test
  texts that are not in the training, and its text is compared with the input text. The same
  model makes more errors on the real recordings, so a lower value than the reader does not
  mean a better voice. The value shows that the voice says the right words. It does not show
  that the vowels are right.
- **UTMOS.** A machine score of how natural speech sounds, from 1 to 5. It was trained on
  other languages. The first training had 2.29.
- **Word times.** The share of the words whose start and end are both within 40 ms of a
  forced alignment of the same audio.

The values are for the audio of the model with no processing at the stops
(`--lift-ends 0 --tail 0`).

On the test texts this version has more wrong characters than the last state of the first
training (1.68% against 1.13%), and it is better on UTMOS (2.50 against 2.29). No person
listened for these values. All results and their methods are in
[results/release.md](results/release.md).

## How it works

1. **Text to sounds.** The front end (`hadith_tts/`) changes Arabic text with full vowel marks
   to the 90 sound symbols of the model. It applies reading rules: the pause form of a word
   before a pause, the joining of words, the sound of the article, the forms of the
   salutation. It repairs 429 known faults of the source text.
2. **Parts.** A long text is cut at its pause marks into parts of 150 sounds or less. In a
   passage of more than 10 words with no mark, the front end adds a short pause.
3. **Sounds to audio.** The model has the design of
   [tiny-voca](https://github.com/n4ze3m/tiny-voca): a text encoder, a predictor for the
   length, the pitch and the voicing of each sound, and a decoder that makes the audio from a
   pulse source and a noise source. It learned its voice from ClArTTS: 10.4 hours of one
   reader of Classical Arabic.
4. **Word times.** The model gives the length of each sound in frames of 256 samples (10.67
   ms). The sum of the lengths gives the start and the end of each word. No second model is
   necessary.
5. **One file.** The parts are joined, with 220 ms of silence after a full stop.

[MODEL_CARD.md](MODEL_CARD.md) has the inputs and the outputs of the ONNX file, the training
and the measured limits of the model.

## Limits

- **The voice is below the recordings of the reader.** UTMOS gives 2.50 for the model and 3.20
  for the recordings.
- **The speed of the voice.** At speed 1 a long hadith is 8 to 9% short. One speed value is
  not right for long and short text (see "Speed").
- **Narrator names and joined words.** The training speech is one book of prose, read by one
  person. It is not a recording of hadith. Narrator names and joined words have no special
  training data.
- **Vowels.** The vowels have machine checks only.
- **Word times.** They agree with a forced alignment. No person checked them by ear.
- **No listener test.** No person judged the voice for the values in "Benchmarks".
- **No measurement on a phone.** The speed is from a laptop processor.
- **The text must have full vowel marks.** The program adds no vowel marks. It reads a text
  with no marks with wrong sounds, and it gives no error message. A wrong mark in the text is
  a wrong sound in the audio.
- **Pauses.** Some decisions of the front end are open: if a reader stops at each mark of the
  printed text (for example at a comma in a chain of narrators), and where a pause is right
  in a long passage with no mark. The rule for the added pauses comes from one reader of
  prose.
- **The end of a sentence.** The model makes the last consonant before a pause weaker than
  the reader does. `synth.py` makes it louder (`--lift-ends`) and adds a short room decay
  (`--tail`). The model file does not do this, and the last sound stays about 10% shorter than
  that of the reader. The tail costs 0.0 to 0.3 points of word error rate in the 6 test rows (about 0.2 on the hadith set) and 0.02 of UTMOS, and it did not pass 1 of the 6 rows of the gate that was written before the measurement.
- **One voice, Arabic only.** There is no second voice and no recitation style.

## Disclaimer

No qualified reader of Classical Arabic has checked this model or its audio. The vowels have
machine checks only, so errors in vowels and in pronunciation are possible. Please check the
audio with a qualified reader or a reliable recording before you use it.

## Roadmap

- Audio with word times for all hadith of the six books.
- Training data for narrator names and joined words.
- A new voice with more expression: training speech from a larger speech model, with a voice
  that is not that of a real person. A test of three candidate models started on 2026-12-14.
- Phrase endings with the full length of a reader, made by the model. In version 0.1.2 the last
  sound before a stop is still about 10% short; a longer sound made by `synth.py` made the
  recognition test worse.
- A speed measurement on a phone.

## Licence and credits

The code and the model file have the Apache-2.0 licence. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).

They are free for personal and commercial use. You need no permission, and no credit is
necessary. Keep `LICENSE` and `NOTICE` when you pass the code or the model file on.

Credits:

- ClArTTS: Kulkarni and others, "ClArTTS: An Open-Source Classical Arabic Text-to-Speech
  Corpus", Interspeech 2023. The training speech and its text.
- LibriVox and the reader Youssef Safiljil: the recording that ClArTTS is cut from.
- tiny-voca by n4ze3m: the base model and the training recipe. tiny-urdu by Zafar205: the
  reference for a new language.
- hadith-api by Fawaz Ahmed: the Arabic text of the six books.

[MODEL_CARD.md](MODEL_CARD.md), section "Credits and licences", has the licence of each input.

## Contributing

- [CONTRIBUTING.md](CONTRIBUTING.md): how to report a problem and how to change the code.
- [SECURITY.md](SECURITY.md): how to report a security problem.
- [CHANGELOG.md](CHANGELOG.md): the changes of each version.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- Issues: https://github.com/famashines/hadith-tts/issues
