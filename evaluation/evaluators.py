import functools
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from evaluation.qaala import HOME, digest

RATE, HOP = 24000, 256
FAST = ("mah92/sherpa-onnx-nemo-ctc-ar-fastconformer-hybrid-large-pcd-v1.0-non-streaming-2024-12-25", "6c3ef140e439dc58425707985e7aac1042fb9ec4")
TIMES = ("torchaudio MMS_FA", "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680")
PHONES = ("Haitam03/iqraeval-w2vbert2-ctc", "5d758427f00df5654b895024b76995bc3cdae195")
LABEL = dict(zip(("ʔ", "b", "t", "θ", "dʒ", "ħ", "x", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ", "ʕ", "ɣ", "f", "q", "k", "l", "ɫ", "m", "n", "h", "w", "j", "a", "i", "u", "aː", "iː", "uː"),
                 "< b t ^ j H x d * r z s $ S D T Z E g f q k l l m n h w y a i u aa ii uu".split()))
BACK = {label: sound for sound, label in LABEL.items() if sound != "ɫ"}
ROMAN = dict(zip(("ʔ", "b", "t", "θ", "dʒ", "ħ", "x", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ", "ʕ", "ɣ", "f", "q", "k", "l", "ɫ", "m", "n", "h", "w", "j", "aː", "iː", "uː"),
                 "' b t th j h kh d th r z s sh s d t z ' gh f q k l l m n h w y a y w".split()))
SHORT, LONG = ("a", "i", "u"), ("aː", "iː", "uː")
INDEPENDENT = {"whisper": False, "vowels": False, "fastconformer": True, "phones": True, "times": True, "quality": True}


def audio_key(audio):
    return hashlib.sha256(np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()).hexdigest()


class Store:
    def __init__(self, name):
        self.path = HOME / "scores" / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.exists():
            for line in filter(str.strip, self.path.open(encoding="utf-8")):
                try:
                    self.rows.update(json.loads(line))
                except json.JSONDecodeError:
                    print(f"{self.path}: one line is not complete, the score is made again", file=sys.stderr)

    def fill(self, keyed, score, label, batch=200):
        todo = [(key, item) for key, item in dict(keyed).items() if key not in self.rows]
        with self.path.open("a", encoding="utf-8") as file:
            for n, (key, item) in enumerate(todo, 1):
                self.rows[key] = score(item)
                file.write("\n" + json.dumps({key: self.rows[key]}, ensure_ascii=False))
                if n % batch == 0:
                    file.flush()
                    print(f"{label}: {n}/{len(todo)}", file=sys.stderr, flush=True)
        return [self.rows[key] for key, _ in keyed]


def to16(audio):
    import soxr

    return soxr.resample(np.asarray(audio, np.float32), RATE, 16000)


def snapshot(repo):
    from huggingface_hub import snapshot_download

    return snapshot_download(repo[0], revision=repo[1], local_files_only=True)


@functools.cache
def device():
    import torch

    return "cuda" if torch.cuda.is_available() and not os.environ.get("HADITH_TTS_CPU") else "cpu"


def whisper(audios):
    import eval as E

    model = functools.cache(lambda: E.load_whisper(device()))

    def score(audio):
        segments, _ = model().transcribe(to16(audio), language="ar", beam_size=5, temperature=0.0, condition_on_previous_text=False, without_timestamps=True)
        return " ".join(segment.text.strip() for segment in segments)

    return Store("whisper-large-v3").fill([(audio_key(a), a) for a in audios], score, "whisper")


@functools.cache
def fast_session():
    import librosa
    import onnxruntime as ort

    folder = snapshot(FAST)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    tokens = dict((int(number), token) for token, number in (line.rsplit(None, 1) if not line.startswith(" ") else ("", line.split()[-1]) for line in open(f"{folder}/tokens.txt", encoding="utf-8")))
    return ort.InferenceSession(f"{folder}/model.onnx", options, providers=["CPUExecutionProvider"]), tokens, librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmax=8000)


def fast_features(audio):
    import librosa

    wave = to16(audio)
    wave = np.r_[wave[:1], wave[1:] - 0.97 * wave[:-1]]
    power = np.abs(librosa.stft(wave, n_fft=512, hop_length=160, win_length=400, window="hann", center=True, pad_mode="constant")) ** 2
    mel = np.log(fast_session()[2] @ power + 2 ** -24)
    return ((mel - mel.mean(1, keepdims=True)) / (mel.std(1, ddof=1, keepdims=True) + 1e-5)).astype(np.float32)


def fastconformer(audios):
    def score(audio):
        session, tokens, _ = fast_session()
        features = fast_features(audio)
        table = session.run(None, {"audio_signal": features[None], "length": np.array([features.shape[1]], np.int64)})[0][0]
        ids = table.argmax(-1)
        kept = [int(k) for j, k in enumerate(ids) if k != 1024 and (j == 0 or k != ids[j - 1])]
        return "".join(tokens[k] for k in kept).replace("▁", " ").strip()

    return Store("fastconformer-pcd").fill([(audio_key(a), a) for a in audios], score, "fastconformer")


@functools.cache
def phone_model():
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2BertForCTC

    folder = snapshot(PHONES)
    model = Wav2Vec2BertForCTC.from_pretrained(folder, torch_dtype=torch.float16 if device() == "cuda" else torch.float32).eval().to(device())
    names = {int(k): v for k, v in model.config.id2label.items()}
    return model, AutoFeatureExtractor.from_pretrained(folder), names, model.config.pad_token_id


def phone_table(audio):
    import torch

    model, extract, *_ = phone_model()
    values = extract(to16(audio), sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        return model(input_features=values["input_features"].to(device(), model.dtype), attention_mask=values["attention_mask"].to(device())).logits[0].float().log_softmax(-1)


def fold(label):
    low = label.replace("A", "a").replace("I", "i").replace("U", "u") if label[0] in "AIU" else label
    if low in BACK:
        return [BACK[low]]
    half = low[:len(low) // 2]
    return [BACK[half]] * 2 if half * 2 == low and half in BACK else []


def decoded(table):
    _, _, names, blank = phone_model()
    ids = table.argmax(-1).tolist()
    return [sound for j, k in enumerate(ids) if k != blank and (j == 0 or k != ids[j - 1]) for sound in fold(names.get(k, "?"))]


@functools.cache
def phone_ids():
    _, _, names, _ = phone_model()
    return {name: k for k, name in names.items()}


def merged(table):
    import torch

    ids, out = phone_ids(), table.clone()
    for low in ("a", "i", "u", "aa", "ii", "uu"):
        pair = [ids[name] for name in (low, low.upper()) if name in ids]
        out[:, pair[0]] = torch.logsumexp(table[:, pair], -1)
        if len(pair) > 1:
            out[:, pair[1]] = -1e4
    return out


STOP = "|"


def joined(marked):
    sounds = [sound for sound in marked if sound != STOP]
    breaks, at = set(), 0
    for sound in marked:
        if sound == STOP:
            breaks.add(at)
        else:
            at += 1
    found, k = [], 0
    while k < len(sounds):
        double = k + 1 < len(sounds) and sounds[k] == sounds[k + 1] and sounds[k] not in SHORT + LONG and k + 1 not in breaks
        found.append((k, LABEL[sounds[k]] * (2 if double else 1)))
        k += 2 if double else 1
    return found


def likelihoods(table, targets):
    import torch

    size = max(map(len, targets))
    padded = torch.full((len(targets), size), 0, dtype=torch.long)
    for row, target in enumerate(targets):
        padded[row, :len(target)] = torch.tensor(target)
    scores = torch.nn.functional.ctc_loss(table[:, None].expand(-1, len(targets), -1).cpu().double(), padded, torch.full((len(targets),), len(table)), torch.tensor([len(t) for t in targets]),
                                          blank=phone_model()[3], reduction="none", zero_infinity=False)
    return -scores.numpy()


def margins(table, marked):
    ids, units = phone_ids(), joined(marked)
    sounds = [sound for sound in marked if sound != STOP]
    base = [ids[name] for _, name in units]
    plans = []
    for n, (k, name) in enumerate(units):
        sound = sounds[k]
        for kind, rival in rivals(sound, name):
            if rival in ids:
                plans.append((k, kind, rival, [*base[:n], ids[rival], *base[n + 1:]]))
    if not plans:
        return []
    scores = likelihoods(table, [base, *(target for *_, target in plans)])
    return [{"at": k, "sound": sounds[k], "kind": kind, "rival": rival, "margin": round(float(scores[0] - score), 3)} for (k, kind, rival, _), score in zip(plans, scores[1:])]


CONTRASTS = (("s", "S"), ("t", "T"), ("d", "D"), ("*", "Z"), ("*", "z"), ("^", "s"), ("q", "k"), ("H", "h"), ("H", "x"), ("E", "<"), ("E", "g"), ("x", "g"), ("$", "s"), ("^", "f"))


def rivals(sound, name):
    low = LABEL[sound]
    if sound in SHORT:
        return [("vowel", LABEL[other]) for other in SHORT if other != sound] + [("length", LABEL[sound + "ː"])]
    if sound in LONG:
        return [("vowel", LABEL[other]) for other in LONG if other != sound] + [("length", LABEL[sound[0]])]
    size = len(name) // len(low)
    found = [("double", low * (1 if size == 2 else 2))]
    return found + [("contrast", (b if a == low else a) * size) for a, b in CONTRASTS if low in (a, b)]


def phones(audios, expected):
    def score(item):
        audio, sounds = item
        table = phone_table(audio)
        return {"heard": " ".join(decoded(table)), "margins": margins(merged(table), list(sounds))}

    return Store("w2vbert2-phones").fill([(f"{audio_key(a)}:{hashlib.sha256(' '.join(s).encode()).hexdigest()[:16]}", (a, tuple(s))) for a, s in zip(audios, expected, strict=True)], score, "phones")


def choices(audios, options):
    def score(item):
        audio, texts = item
        ids = phone_ids()
        scores = likelihoods(merged(phone_table(audio)), [[ids[name] for _, name in joined(text)] for text in texts])
        return [round(float(value - scores[0]), 3) for value in scores]

    return Store("w2vbert2-choices").fill([(f"{audio_key(a)}:{hashlib.sha256(repr(o).encode()).hexdigest()[:16]}", (a, o)) for a, o in zip(audios, options, strict=True)], score, "choices")


def alignment(reference, heard):
    size = len(heard) + 1
    cost = np.zeros((len(reference) + 1, size), int)
    cost[0], cost[:, 0] = np.arange(size), np.arange(len(reference) + 1)
    for i, a in enumerate(reference, 1):
        for j, b in enumerate(heard, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (a != b), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    i, j, steps = len(reference), len(heard), []
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (reference[i - 1] != heard[j - 1]):
            i, j = i - 1, j - 1
            steps.append((i, j))
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
            steps.append((i, None))
        else:
            j -= 1
            steps.append((None, j))
    return steps[::-1]


@functools.cache
def vowel_model():
    from transformers import Wav2Vec2ForCTC

    import align

    align.fetch("config.json")
    weights = align.fetch("pytorch_model.bin")
    with open(weights, "rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == align.WEIGHTS_SHA256
    return Wav2Vec2ForCTC.from_pretrained(weights.parent).eval().to(device())


def vowels(audios, expected):
    import torch
    from scipy.signal import resample_poly

    import model as M
    import vowels as W

    def score(item):
        audio, marked = item
        wave = resample_poly(np.asarray(audio, np.float64), 2, 3)
        wave = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
        with torch.inference_mode():
            table = vowel_model()(torch.from_numpy(wave.astype(np.float32))[None].to(device())).logits[0].float().log_softmax(-1).cpu().numpy()
        table = M.sum_labels(table[:, :len(W.vocabulary())], W.vocabulary())
        return [{"at": k, "margin": round(margin, 3), "rival": rival} for k, (margin, rival) in W.heard(table, [sound for sound in marked if sound != STOP]).items()]

    return Store("wav2vec2-vowels").fill([(f"{audio_key(a)}:{hashlib.sha256(' '.join(s).encode()).hexdigest()[:16]}", (a, tuple(s))) for a, s in zip(audios, expected, strict=True)], score, "vowels")


@functools.cache
def time_model():
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False)
    file = Path(torch.hub.get_dir()) / "checkpoints" / "model.pt"
    if digest(file) != TIMES[1]:
        raise SystemExit(f"FAIL: {file} is not the pinned file")
    return model.eval().to(device()), bundle.get_dict(star=None)


def word_times(audios, words):
    import torch
    import torchaudio

    def score(item):
        audio, spoken = item
        model, names = time_model()
        with torch.inference_mode():
            table = model(torch.from_numpy(to16(audio))[None].to(device()))[0][0].float().cpu()
        letters = [[names[letter] for sound in word for letter in ROMAN.get(sound, "")] for word in spoken]
        flat = [letter for word in letters for letter in word]
        path, scores = torchaudio.functional.forced_align(table[None], torch.tensor([flat]), blank=0)
        spans = torchaudio.functional.merge_tokens(path[0], scores[0].exp())
        step, at, found = len(audio) / RATE / len(table), 0, []
        for word in letters:
            own = spans[at:at + len(word)]
            at += len(word)
            found.append([round(own[0].start * step, 4), round(own[-1].end * step, 4), round(float(np.mean([span.score for span in own])), 3)])
        return found

    return Store("mms-fa-times").fill([(f"{audio_key(a)}:{hashlib.sha256(repr(w).encode()).hexdigest()[:16]}", (a, w)) for a, w in zip(audios, words, strict=True)], score, "times")


def quality(audios):
    import torch
    from scipy.signal import resample_poly

    import quality as Q

    def load():
        Q.STORE.mkdir(parents=True, exist_ok=True)
        rate = Q.utmos()
        predictor = next(cell.cell_contents for cell in rate.__closure__ if isinstance(cell.cell_contents, torch.nn.Module)).to(device())

        def utmos(audio):
            with torch.inference_mode():
                return {"UTMOS": float(predictor(torch.from_numpy(audio.astype(np.float32))[None].to(device()), 16000)[0])}

        return Q.dnsmos(), utmos

    scorers = functools.cache(load)

    def score(audio):
        torch.set_num_threads(6)
        power = (audio[:len(audio) // 480 * 480].reshape(-1, 480).astype(np.float64) ** 2).mean(1)
        level = 10 * np.log10(power[power > power.max() * 1e-4].mean() + 1e-12)
        scaled = np.clip(resample_poly(audio.astype(np.float64), 2, 3) * 10 ** ((Q.LEVEL_DB - level) / 20), -1, 1)
        return {name: round(value, 4) for scorer in scorers() for name, value in scorer(scaled).items()}

    return Store("quality").fill([(audio_key(a), a) for a in audios], score, "quality")


def release():
    import gc

    import torch

    phone_model.cache_clear()
    vowel_model.cache_clear()
    time_model.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()
