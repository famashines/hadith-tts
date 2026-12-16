# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "numpy",
#     "onnx",
#     "onnxruntime",
#     "pyarrow",
#     "tiny-voca @ git+https://github.com/n4ze3m/tiny-voca@8ecb8f250ef9a7fea00a885662b80053e9de81ed",
#     "torch",
#     "torchaudio",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
import collections
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

from hadith_tts import phones as P

CACHE = Path.home() / ".cache" / "hadith-tts"
os.environ.setdefault("HF_HOME", str(CACHE / "huggingface"))

TINY_VOCA = ("n4ze3m/tiny-voca", "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600")
ENGLISH_SHA256 = "2b1d2716dc80417786579ba04ac5a7854ab8fc7284bf94c75f3c08369bb3b8d5"
STEP0_SHA256 = "37f35d7bba3c07bddb1f68d7e9afcc7565d7660acca0612bb19addd193f248bd"
CLARTTS = ("MBZUAI/ClArTTS", "2f6e820abba8b5168b346c43479a324d8d37e35a")
SPEAKER = "clartts"
VOICES = (SPEAKER, "b1")
LOWEST_PITCH = 70.0
ENGLISH_VOICE = "M2"
MUTE = ("s", "ʃ", "f", "θ")
FRONTEND = {"phonemizer": "hadith-tts", "symbols": list(P.SYMBOLS)}

INIT = {
    "r": "ɾ", "q": "k", "x": "h", "ɣ": "ɡ", "ħ": "h", "ʕ": "ʔ",
    "sˤ": "s", "dˤ": "d", "tˤ": "t", "ðˤ": "ð", "ɫ": "l",
    "a": "æ", "aː": "ɑː", "u": "ʊ",
}
assert tuple(INIT) == tuple(p.symbol for p in P.ARABIC_NEW) and set(INIT.values()) <= set(P.ENGLISH)

ALIGNER = ("facebook/wav2vec2-lv-60-espeak-cv-ft", "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4")
ALIGNER_LABELS = {p.symbol: list(p.aligner) for p in P.ARABIC}
SUMMED = tuple(symbol for symbol, names in ALIGNER_LABELS.items() if len(names) > 1)


def aligner_label(symbol, vocabulary):
    return len(vocabulary) + SUMMED.index(symbol) if symbol in SUMMED else vocabulary[ALIGNER_LABELS[symbol][0]]


def sum_labels(log_probs, vocabulary):
    import numpy as np

    assert log_probs.shape[1] == len(vocabulary), "the aligner has a different label list"
    sums = [np.logaddexp.reduce(log_probs[:, [vocabulary[name] for name in ALIGNER_LABELS[symbol]]], axis=1) for symbol in SUMMED]
    return np.concatenate([log_probs, np.stack(sums, axis=1)], axis=1)


def install():
    import dataclasses
    import importlib

    import tiny_voca
    from tiny_voca import config, text

    if text.SYMBOLS == P.SYMBOLS:
        return
    assert text.SYMBOLS == P.ENGLISH, "tiny-voca has a different symbol list"
    new = [p.symbol for p in P.ARABIC_NEW]
    text.CONSONANTS += tuple(p.symbol for p in P.ARABIC_NEW if p.kind == "consonant")
    text.VOWELS += tuple(p.symbol for p in P.ARABIC_NEW if p.kind == "vowel")
    text.PHONES += tuple(new)
    text.SYMBOLS = P.SYMBOLS
    text.SYMBOL_TO_ID = dict(P.SYMBOL_TO_ID)
    text.PHONE_SET = frozenset(text.PHONES)
    text.PHONE_IDS = frozenset(text.SYMBOL_TO_ID[p] for p in text.PHONES) | {text.SYMBOL_TO_ID[text.UNK]}
    text.VOICELESS |= {p.symbol for p in P.ARABIC_NEW if p.voiceless}
    text.VOWEL_SET = frozenset(text.VOWELS)
    text.frontend_identity = lambda: dict(FRONTEND)
    text.frontend_runtime = lambda: {"phonemizer": FRONTEND["phonemizer"], "aligner_labels": ALIGNER_LABELS}
    arabic = dataclasses.make_dataclass(
        "Config",
        [("vocab_size", int, dataclasses.field(default=len(P.SYMBOLS))),
         ("speakers", tuple, dataclasses.field(default=(SPEAKER,))),
         ("f0_min", float, dataclasses.field(default=LOWEST_PITCH)),
         ("mute", tuple, dataclasses.field(default=()))],
        bases=(config.Config,), frozen=True, namespace={
            "to_dict": lambda self: {key: value for key, value in dataclasses.asdict(self).items() if key != "mute" or value},
            "from_dict": classmethod(lambda cls, value: cls(**{**value, "speakers": tuple(value["speakers"]), "mute": tuple(value.get("mute", ()))})),
        })
    arabic.__module__ = config.__name__
    config.Config = tiny_voca.Config = arabic
    tiny_voca.TinyVoca = importlib.reload(importlib.import_module("tiny_voca.model")).TinyVoca
    mute_pulses(tiny_voca.TinyVoca)
    from tiny_voca import align

    recognizer = align.PhoneRecognizer
    english_label, plain = recognizer.label, recognizer.log_probs
    align.ALIGNER_LABEL_FALLBACK.update({symbol: names[0] for symbol, names in ALIGNER_LABELS.items()})
    recognizer.label = lambda self, symbol: aligner_label(symbol, self.vocabulary) if symbol in ALIGNER_LABELS else english_label(self, symbol)
    recognizer.log_probs = lambda self, wave, sample_rate: sum_labels(plain(self, wave, sample_rate), self.vocabulary)


def mute_pulses(model_class):
    import torch
    from tiny_voca import export as E

    plain_init, plain_encode, plain_expand, plain_export = model_class.__init__, model_class.encode, model_class.expand, E.Exportable.forward

    def init(self, *arguments, **named):
        plain_init(self, *arguments, **named)
        c = self.config
        if not c.mute:
            return
        listed = torch.zeros(c.vocab_size, dtype=torch.bool)
        listed[[P.SYMBOL_TO_ID[symbol] for symbol in c.mute]] = True
        offset = torch.zeros(self.vocoder.harmonic.out_features)
        offset[c.cep_causal + c.cep_anti:] = 1000.0
        self.register_buffer("mute_tokens", listed, persistent=False)
        self.register_buffer("mute_offset", offset, persistent=False)
        self.vocoder.harmonic.register_forward_hook(lambda module, inputs, output: output - self.muted[..., None].to(output.dtype) * self.mute_offset)

    def encode(self, tokens, *rest):
        self.spoken = tokens
        return plain_encode(self, tokens, *rest)

    def expand(self, hidden, durations, *rest):
        out = plain_expand(self, hidden, durations, *rest)
        if self.config.mute:
            frame = torch.arange(out[0].shape[1], device=durations.device).expand(len(durations), -1).contiguous()
            owner = torch.searchsorted(durations.cumsum(1), frame, right=True).clamp(max=durations.shape[1] - 1)
            self.muted = self.mute_tokens[self.spoken].gather(1, owner)
        return out

    def export_forward(self, tokens, *rest):
        model, owners = self.model, E._FrameOwners
        if not model.config.mute:
            return plain_export(self, tokens, *rest)
        if not self.optimized:
            raise ValueError("a state with the mute needs the optimized export")

        class Owners:
            @staticmethod
            def apply(ends, frame):
                owner = owners.apply(ends, frame)
                model.muted = model.mute_tokens[tokens].gather(1, owner)
                return owner

        E._FrameOwners = Owners
        try:
            return plain_export(self, tokens, *rest)
        finally:
            E._FrameOwners = owners

    model_class.__init__, model_class.encode, model_class.expand, E.Exportable.forward = init, encode, expand, export_forward


def mute(source, out, symbols):
    import torch

    install()
    from tiny_voca import Config
    from tiny_voca.train import atomic_save

    if out.exists():
        sys.exit(f"FAIL: {out} exists")
    state = torch.load(source, map_location="cpu", weights_only=True)
    state["config"] = Config.from_dict({**state["config"], "mute": symbols}).to_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(state, out)
    print(f"PASS: {out} is {source} at step {state['step']} with no pulses in {' '.join(symbols)}")


def voices(source, out):
    import torch

    install()
    from tiny_voca import Config
    from tiny_voca.train import TrainingSystem, atomic_save

    if out.exists():
        sys.exit(f"FAIL: {out} exists")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if tuple(state["config"]["speakers"]) != (SPEAKER,):
        sys.exit(f"FAIL: {source} has the voices {' '.join(state['config']['speakers'])}")
    state["config"] = Config.from_dict({**state["config"], "speakers": VOICES}).to_dict()
    system = TrainingSystem(Config.from_dict(state["config"]))
    tables = {name: index for index, (name, _) in enumerate(system.named_parameters()) if name in ("model.voices.weight", "model.frame_voices.weight")}
    assert len(tables) == 2
    for name, index in tables.items():
        moments = state["optimizer"]["state"][index]
        for values, key in ((state["system"], name), (moments, "exp_avg"), (moments, "exp_avg_sq")):
            assert values[key].shape[0] == 1
            values[key] = values[key].repeat(len(VOICES), 1)
    system.load_state_dict(state["system"])
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(state, out)
    print(f"PASS: {out} is {source} at step {state['step']} with the voices {' '.join(VOICES)}; each new voice is a copy of {SPEAKER}")


def mute_check(model):
    import torch
    from tiny_voca import export as E

    c = model.config
    sounds = [sound for symbol in c.mute for sound in (symbol, "a")] + "h a m a".split()
    tokens = torch.tensor([[P.SYMBOL_TO_ID[symbol] for symbol in (P.BOS, *sounds, ".", P.EOS)]])
    one = lambda value: torch.tensor([value], dtype=torch.float32)
    exported = E.Exportable(model, external_noise=True, optimized=True).eval()
    with torch.no_grad():
        frames = exported(tokens, torch.zeros_like(tokens), torch.tensor([0]), one(0.25), one(0.0), one(1.0), torch.zeros(1, c.hop * c.max_frames))[1]
        noise = torch.randn(int(frames.sum()) * c.hop, generator=torch.Generator().manual_seed(0))[None]
        for silent in (True, False):
            used = noise * (not silent)
            handle = model.vocoder.register_forward_pre_hook(lambda module, inputs, named: (inputs, {**named, "noise": used}), with_kwargs=True)
            trained, _, found = model.synthesize(tokens, torch.zeros_like(tokens), torch.tensor([tokens.shape[1]]), torch.tensor([0]), speed=0.25)
            handle.remove()
            audio, durations = exported(tokens, torch.zeros_like(tokens), torch.tensor([0]), one(0.25), one(0.0), one(1.0), used)
            assert torch.equal(durations, found["durations"]) and torch.equal(durations, frames), "the two paths give different durations"
            if not silent:
                continue
            checked, kept, ends = 0, 0, durations[0].cumsum(0).tolist()
            for token, end, length in zip(tokens[0].tolist(), ends, durations[0].tolist()):
                inner = slice((end - length + 3) * c.hop, (end - 3) * c.hop)
                if P.SYMBOLS[token] in c.mute and length >= 7:
                    assert max(trained[0, inner].abs().max(), audio[0, inner].abs().max()) < 1e-4, f"pulses in the muted sound {P.SYMBOLS[token]}"
                    checked += 1
                elif P.SYMBOLS[token] in ("a", "m", "h") and length >= 7:
                    assert min(trained[0, inner].abs().max(), audio[0, inner].abs().max()) > 1e-3, f"no pulses in {P.SYMBOLS[token]}"
                    kept += 1
            assert checked >= len(c.mute) - 1 and kept >= 4, f"the test line has too few long sounds: {durations[0].tolist()}"
    difference, peak = (trained - audio).abs().max().item(), audio.abs().max().item()
    assert difference < 0.02 * peak, f"the training path and the export path differ by {difference:.4f} at a peak of {peak:.2f}"
    print(f"mute: no pulses in {' '.join(c.mute)}; with no noise {checked} muted sounds are silent inside and {kept} of a, m, h keep their pulses, "
          f"on the training path and on the export path; with the same noise the two paths differ by {difference:.4f} at a peak of {peak:.2f}")


def step0_weights(english):
    import torch

    ids = P.SYMBOL_TO_ID
    voice = ("F2", "M2").index(ENGLISH_VOICE)
    weights = dict(english)
    tokens = english["tokens.weight"]
    weights["tokens.weight"] = torch.cat([tokens, tokens[[ids[INIT[p.symbol]] for p in P.ARABIC_NEW]]])
    for name in ("voices.weight", "frame_voices.weight"):
        weights[name] = english[name][voice:voice + 1].clone()
    return weights


def digest(weights):
    total = hashlib.sha256()
    for name in sorted(weights):
        total.update(name.encode() + weights[name].contiguous().numpy().tobytes())
    return total.hexdigest()


def english():
    import torch
    from huggingface_hub import hf_hub_download
    from tiny_voca import Config, TinyVoca
    from tiny_voca.config import CHECKPOINT_FORMAT

    released = torch.load(hf_hub_download(TINY_VOCA[0], "tiny-voca.pt", revision=TINY_VOCA[1]), map_location="cpu", weights_only=True)
    assert released["format_version"] == CHECKPOINT_FORMAT and Config.from_dict(released["config"]) == Config(), "tiny-voca has a new format"
    weights = released["model"]
    TinyVoca(Config()).load_state_dict(weights, strict=True)
    assert digest(weights) == ENGLISH_SHA256, digest(weights)
    print(f"english   {sum(v.numel() for v in weights.values()):,} parameters, sha256 {ENGLISH_SHA256}")
    return weights


def step0(out):
    import torch

    english_weights = english()
    install()
    from tiny_voca import Config, TinyVoca
    from tiny_voca.config import CHECKPOINT_FORMAT
    from tiny_voca.text import frontend_fingerprint
    from tiny_voca.train import atomic_save

    config = Config()
    weights = step0_weights(english_weights)
    assert digest(weights) == STEP0_SHA256, digest(weights)
    model = TinyVoca(config)
    model.load_state_dict(weights, strict=True)

    changed = {"tokens.weight", "voices.weight", "frame_voices.weight"}
    assert all(torch.equal(weights[name], english_weights[name]) for name in english_weights if name not in changed)
    assert torch.equal(weights["tokens.weight"][:76], english_weights["tokens.weight"]) and weights["tokens.weight"].shape == (90, 192)
    assert model.phone_tokens[76:].all() and model.vowel_tokens[[P.SYMBOL_TO_ID[v] for v in ("a", "aː", "u")]].all()
    assert int(model.vowel_tokens[76:].sum()) == 3

    out.mkdir(parents=True, exist_ok=True)
    atomic_save({
        "format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "frontend": frontend_fingerprint(), "annotation": None,
        "step": 0, "datasets": [], "recipe": {"gan_start": 0, "note": f"tiny-voca English at {TINY_VOCA[1]}, inference weights only"},
        "system": {"model." + name: value for name, value in weights.items()},
    }, out / "step0.pt")
    parameters = sum(p.numel() for p in model.parameters())
    print(f"step 0    {parameters:,} parameters, sha256 {STEP0_SHA256}")
    print(f"symbols   {len(P.SYMBOLS)} = 76 English rows, not changed + 14 Arabic rows, each a copy of an English row")
    print(f"voice     {SPEAKER} = a copy of {ENGLISH_VOICE}")
    print(f"PASS: {out / 'step0.pt'}")


def test_sounds(text):
    out, gap = [], False

    def add(sound):
        nonlocal gap
        if gap and out and out[-1] in P.ARABIC_PHONES and sound in P.ARABIC_PHONES:
            out.append(P.SP)
        gap = False
        out.append(sound)

    for index, char in enumerate(text):
        vowel_next = text[index + 1:index + 2] in (*P.MARKS, "") and text[index + 1:index + 2] not in (P.SUKUN, "")
        last = out[-1] if out and not gap else None
        if char in P.SPACES:
            gap = True
        elif char in P.PAUSES:
            if not out or out[-1] != P.PAUSES[char]:
                out.append(P.PAUSES[char])
            gap = False
        elif char == P.SHADDA:
            vowels = [out.pop()] if last in ("a", "i", "u") else []
            out.extend([out[-1], *vowels] if out else vowels)
        elif char in P.MARKS:
            for sound in P.MARKS[char]:
                add(sound)
        elif char in "اى" and last == "a":
            out[-1] = "aː"
        elif char == "و" and last == "u" and not vowel_next:
            out[-1] = "uː"
        elif char == "ي" and last == "i" and not vowel_next:
            out[-1] = "iː"
        elif char == "ا":
            if last is None:
                add("ʔ")
                if not vowel_next:
                    add("a")
        elif char in P.LETTERS:
            add({"ى": "aː", "ة": "t"}.get(char, P.LETTERS[char][0]))
    return out


assert test_sounds("فِي الْكِتَابِ، يَقُولُ مُحَمَّدٌ") == "f iː <sp> ʔ a l k i t aː b i , j a q uː l u <sp> m u ħ a m m a d u n".split()


def export(checkpoint, onnx_path):
    import torch

    install()
    from tiny_voca import Config, TinyVoca
    from tiny_voca import export as E
    from tiny_voca.text import frontend_fingerprint

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frontend = state["frontend"]
    assert (frontend["fingerprint"] if isinstance(frontend, dict) else frontend) == frontend_fingerprint(), "a different symbol list"
    weights = state.get("model") or {name.removeprefix("model."): value for name, value in state["system"].items() if name.startswith("model.")}
    model = TinyVoca(Config.from_dict(state["config"])).eval()
    model.load_state_dict(weights, strict=True)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    E.export(model, onnx_path, optimized=True)
    form = {"mute": list(model.config.mute)} if model.config.mute else {}
    onnx_path.with_suffix(".json").write_text(json.dumps({**E.metadata(model, checkpoint), **form}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return model


def check(checkpoint, onnx_path):
    import numpy as np
    import onnxruntime as ort
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    model = export(checkpoint, onnx_path)
    if model.config.mute:
        mute_check(model)
    meta = json.loads(onnx_path.with_suffix(".json").read_text())
    assert tuple(meta["symbols"]) == P.SYMBOLS and tuple(meta["voices"]) in ((SPEAKER,), VOICES) and meta["sample_rate"] == 24000
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    one = np.array([1.0], np.float32)

    def speak(sounds, speed=1.0, voice=0):
        tokens = [P.SYMBOL_TO_ID[s] for s in (P.BOS, *sounds, ".", P.EOS)]
        audio, durations = session.run(["audio", "durations"], {
            "tokens": np.array([tokens], np.int64), "stress": np.zeros((1, len(tokens)), np.int64), "voice": np.array([voice], np.int64),
            "speed": one * speed, "pitch_shift": one * 0, "pitch_range": one})
        assert np.isfinite(audio).all() and durations.shape == (1, len(tokens)) and audio.shape[1] == durations.sum() * 256
        return audio[0], durations[0][1:-2]

    phones = [p.symbol for p in P.ARABIC]
    for voice, speaker in reversed(list(enumerate(meta["voices"]))):
        audio, frames = speak(phones, voice=voice)
        assert len(phones) == 35 and (frames >= 1).all() and np.abs(audio).max() > 0.01
        print(f"{speaker}: each of the 35 Arabic sounds alone, frames:", " ".join(f"{p}={n}" for p, n in zip(phones, frames)))
    slow, fast = (int(speak(phones, speed)[1].sum()) for speed in (0.8, 1.25))
    assert slow > frames.sum() > fast
    print(f"durations: one for each token, audio = sum x 256 samples; the 35 sounds at speed 0.8, 1, 1.25: {slow}, {frames.sum()}, {fast} frames")

    table = pq.read_table(hf_hub_download(CLARTTS[0], "data/test-00000-of-00001.parquet", revision=CLARTTS[1], repo_type="dataset"),
                          columns=["text"])
    texts = table.column("text").to_pylist()
    seen, seconds = set(), 0.0
    for text in texts:
        sounds = test_sounds(text)
        assert sounds and set(sounds) <= set(P.SYMBOLS), text
        seen.update(sounds)
        seconds += len(speak(sounds)[0]) / 24000
    missing = sorted(P.ARABIC_PHONES - seen)
    size = os.path.getsize(onnx_path) / 1e6
    parameters = sum(p.numel() for p in model.parameters())
    print(f"test function on the {len(texts)} ClArTTS test texts: {len(seen & P.ARABIC_PHONES)} of 35 sounds, not used: {' '.join(missing) or 'none'}")
    print(f"synthesis of the {len(texts)} texts: {seconds / 60:.1f} min")
    print(f"ONNX      {parameters:,} parameters, {size:.1f} MB, sha256 {hashlib.sha256(onnx_path.read_bytes()).hexdigest()}")
    assert parameters < 5_000_000 and size < 25
    print(f"PASS: {onnx_path}")


def labels():
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    install()
    from tiny_voca import align

    from hadith_tts.frontend import g2p

    saved = sorted((CACHE / "aligner-logprobs").glob("*.npy"))
    if not saved:
        sys.exit("FAIL: no saved aligner output. Make it with: uv run align.py labels")
    vocabulary = json.loads(Path(hf_hub_download(ALIGNER[0], "vocab.json", revision=ALIGNER[1])).read_text(encoding="utf-8"))
    recognizer = object.__new__(align.PhoneRecognizer)
    recognizer.vocabulary = vocabulary
    assert all(name in vocabulary for names in ALIGNER_LABELS.values() for name in names), "a label is not in the aligner"
    assert all(recognizer.label(symbol) == aligner_label(symbol, vocabulary) for symbol in ALIGNER_LABELS)
    assert recognizer.label("æ") == vocabulary["æ"] and recognizer.label("<unk>") == vocabulary["<unk>"]

    texts = {}
    for part in range(26):
        table = pq.read_table(hf_hub_download(CLARTTS[0], f"data/train-{part:05d}-of-00026.parquet", revision=CLARTTS[1], repo_type="dataset"),
                              columns=["file", "text"])
        texts.update(zip(table.column("file").to_pylist(), table.column("text").to_pylist()))
    variants = {
        "own symbol": lambda symbol: vocabulary.get(symbol, vocabulary[ALIGNER_LABELS[symbol][0]]),
        "first label": lambda symbol: vocabulary[ALIGNER_LABELS[symbol][0]],
        "sum": recognizer.label,
    }
    probability = {name: collections.defaultdict(list) for name in variants}
    for path in saved:
        plain = np.load(path).astype(np.float32)
        wide = sum_labels(plain, vocabulary)
        assert wide.shape[1] == len(vocabulary) + len(SUMMED) and np.array_equal(wide[:, :len(vocabulary)], plain)
        for symbol in SUMMED:
            total = np.exp(plain[:, [vocabulary[name] for name in ALIGNER_LABELS[symbol]]]).sum(1)
            assert np.allclose(np.exp(wide[:, aligner_label(symbol, vocabulary)]), total, atol=1e-5)
        sounds = [sound for sound in g2p(texts[path.name.removesuffix(".npy")]) if sound in ALIGNER_LABELS]
        for name, label in variants.items():
            ids = [label(sound) for sound in sounds]
            for sound, column, (first, last) in zip(sounds, ids, align.token_spans(wide, ids, vocabulary["<pad>"])):
                probability[name][sound].append(float(np.exp(wide[first:last + 1, column]).mean()))

    print(f"forced alignment of {len(saved)} clips with the sounds of the front end, aligner {ALIGNER[1]}")
    print("median probability of a sound in its frames:")
    print("| Sound | Symbol | Labels | Count | Own symbol | First label | Sum of the labels |")
    print("| ----- | ------ | ------ | ----: | ---------: | ----------: | ----------------: |")
    median = {name: {symbol: float(np.median(values)) for symbol, values in found.items()} for name, found in probability.items()}
    for phone in P.ARABIC:
        if ALIGNER_LABELS[phone.symbol] != [phone.symbol]:
            print(f"| {phone.sound} | `{phone.symbol}` | {', '.join(f'`{name}`' for name in phone.aligner)} | {len(probability['sum'][phone.symbol])} | "
                  + " | ".join(f"{median[name][phone.symbol]:.2f}" for name in variants) + " |")
    for name, found in probability.items():
        values = np.concatenate([np.array(v) for v in found.values()])
        print(f"all sounds, {name}: {len(values)} sounds, mean probability {values.mean():.3f}, below 0.1: {100 * (values < 0.1).mean():.1f}%")
    assert all(median["sum"][symbol] >= median["first label"][symbol] - 0.01 for symbol in SUMMED)
    assert min(median["sum"]["dˤ"], median["sum"]["ɫ"]) > 0.5 > max(median["own symbol"]["dˤ"], median["own symbol"]["ɫ"])
    print(f"PASS: install() gives the aligner {len(SUMMED)} summed labels: {' '.join(SUMMED)}")


def voicing(t7):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch

    install()
    from tiny_voca import Config

    if not (t7 / "pass1" / "raw" / "train.jsonl").exists():
        sys.exit(f"FAIL: no features and pass 1 output of the data step in {t7}")

    def rows(name):
        return [json.loads(line) for line in (t7 / name).read_text(encoding="utf-8").split("\n") if line.strip()]

    made = json.loads((t7 / "features" / "features.json").read_text())
    symbols = {row["text_hash"]: row["symbols"] for row in rows("pass1/phonemes.jsonl")}
    features = {row["id"]: row for row in rows("features/train.jsonl")}
    kinds = {p.symbol: 0 if p.kind == "vowel" else 1 if p.voiceless else 2 for p in P.ARABIC}

    def clip(row):
        feature = features[row["id"]]
        prosody = torch.load(t7 / "features" / feature["path"], map_location="cpu", weights_only=True)["prosody"].numpy()
        kind = np.repeat([kinds.get(symbol, 3) for symbol in symbols[feature["text_hash"]]], row["durations"])
        assert len(kind) == len(prosody), row["id"]
        return kind, prosody[:, 1] > 0.5, 200 * np.exp(prosody[:, 0])

    with ThreadPoolExecutor(4) as pool:
        clips = list(pool.map(clip, [row for row in rows("pass1/raw/train.jsonl") if row.get("ok") and row["id"] in features]))
    kind, voiced, pitch = (np.concatenate([c[n] for c in clips]) for n in range(3))
    share = [float(voiced[kind == n].mean()) for n in range(4)]
    low = float((pitch[voiced] < LOWEST_PITCH + 5).mean())
    print(f"features {made['fingerprint'][:12]}: lowest pitch of the tracker {made['fields']['f0_min']:.0f} Hz; install() has {Config().f0_min:.0f} Hz")
    print(f"{len(clips)} train clips, voiced share of the frames: vowel {share[0]:.2f}, voiceless consonant {share[1]:.2f}, "
          f"voiced consonant {share[2]:.2f}, pause {share[3]:.2f}")
    print(f"voiced frames with a pitch under {LOWEST_PITCH + 5:.0f} Hz: {100 * low:.1f}%; pitch of the voiced frames, median: "
          f"vowel {np.median(pitch[voiced & (kind == 0)]):.0f} Hz, pause {np.median(pitch[voiced & (kind == 3)]):.0f} Hz")
    if made["fingerprint"] != Config().acoustic_fingerprint:
        sys.exit("FAIL: the features were made with other settings. Make them again with install() of this model.py")
    if low > 0.01 or share[3] > 0.25:
        sys.exit("FAIL: the pitch tracker still takes noise as pitch")
    print("PASS: the pauses are not voiced and no pitch is at the lowest pitch of the tracker")


def main():
    out = CACHE / "t8"
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "english":
        english()
        print(f"PASS: tiny-voca reads the English weights at {TINY_VOCA[1]}")
    elif command == "step0":
        step0(out)
    elif command == "labels":
        labels()
    elif command == "voicing":
        voicing(Path(sys.argv[2]) if len(sys.argv) > 2 else CACHE / "t7-clartts-24k-hp70")
    elif command == "mute":
        mute(Path(sys.argv[2]), Path(sys.argv[3]), tuple(sys.argv[4:]) or MUTE)
    elif command == "voices":
        voices(Path(sys.argv[2]), Path(sys.argv[3]))
    elif command == "check":
        check(*map(Path, sys.argv[2:4] or (out / "step0.pt", out / "step0.onnx")))
    elif command:
        install()
        sys.argv = sys.argv[1:]
        runpy.run_module(command, run_name="__main__", alter_sys=True)
    else:
        sys.exit("usage: uv run model.py english | step0 | check [state onnx] | mute <state> <new state> [sounds] | voices <state> <new state> | labels | voicing [folder] | <module> <arguments>")


if __name__ == "__main__":
    main()
