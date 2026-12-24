import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

import synth
from hadith_tts import frontend, hadith
from hadith_tts.phones import SYMBOLS

CACHE = Path.home() / ".cache" / "hadith-tts"
HOME = CACHE / "evaluation"
MODEL = Path(os.environ.get("HADITH_TTS_ONNX") or CACHE / "release-0.3.0" / "hadith-tts-0.3.0.onnx")
MODEL_SHA256 = "e8e18bb284aaa87674911c24caf93574851adcf405c04e19240dc7ba3d186896"
VERSION = 1


class Settings(NamedTuple):
    voice: int = 1
    speed: float = 1.0
    semitones: float = 0.0
    pitch_range: float = 1.0
    quiet: float = 0.0
    lift: float = 8.0
    tail: float = 44.0
    most: int = 10
    limit: int = 150
    stop: int = 220
    floor: float = 70.0
    seed: int = 0
    band_hz: float = 0.0
    band_db: float = 0.0
    band_q: float = 0.0
    band_spare: float = 0.0
    tail_dry: float = 0.0

    def check(self):
        limits = {"semitones": (-12, 12), "speed": (0.25, 4), "pitch_range": (0, 3), "quiet": (0, 120), "lift": (0, 12), "limit": (20, 200), "stop": (0, 2000), "floor": (30, 200)}
        for name, (low, high) in limits.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be from {low} to {high}, it is {getattr(self, name)}")
        if self.voice not in (0, 1):
            raise ValueError(f"voice must be 0 or 1, it is {self.voice}")
        if self.tail and not 30 <= self.tail <= 80:
            raise ValueError(f"tail must be 0, or from 30 to 80, it is {self.tail}")
        if self.band_db and not (1000 <= self.band_hz <= 10000 and 0 < self.band_db <= 30 and 0.5 <= self.band_q <= 20):
            raise ValueError(f"a cut needs band_hz from 1000 to 10000, band_db from 0 to 30 and band_q from 0.5 to 20, it is {self.band_hz}, {self.band_db}, {self.band_q}")
        if self.band_spare and not (self.band_db and 2 <= self.band_spare <= 50):
            raise ValueError(f"band_spare needs a cut and must be from 2 to 50, it is {self.band_spare}")
        if self.tail_dry and not (self.tail and 2 <= self.tail_dry <= 50):
            raise ValueError(f"tail_dry needs a tail and must be from 2 to 50, it is {self.tail_dry}")
        return self

    @property
    def cut(self):
        return (self.band_hz, self.band_db, self.band_q) if self.band_db else (0.0, 0.0, 0.0)

    def released(self):
        return self._replace(**{name: Settings._field_defaults[name] for name in PROCESSING})


RAW = Settings(lift=0.0, tail=0.0)
INFERENCE = ("voice", "speed", "semitones", "pitch_range", "floor", "seed")
PROCESSING = ("quiet", "lift", "tail", "band_hz", "band_db", "band_q", "band_spare", "tail_dry")


class Speech(NamedTuple):
    audio: np.ndarray
    raw: np.ndarray
    tokens: np.ndarray
    durations: np.ndarray
    parts: np.ndarray
    pitch: np.ndarray
    pitch_raw: np.ndarray
    voiced: np.ndarray
    gaps: np.ndarray

    @property
    def symbols(self):
        return [SYMBOLS[token] for token in self.tokens]

    @property
    def starts(self):
        shift = np.repeat(np.r_[0, np.cumsum(self.gaps)][:-1], np.bincount(self.parts, minlength=len(self.gaps)))
        return (np.r_[0, np.cumsum(self.durations)[:-1]] * synth.HOP + shift).astype(int)


@functools.cache
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nodes(model):
    from onnx import numpy_helper

    values = {node.output[0]: numpy_helper.to_array(next(a.t for a in node.attribute if a.name == "value")).tolist()
              for node in model.graph.node if node.op_type == "Constant"}
    made = {output: node for node in model.graph.node for output in node.output}
    clip = next(node for node in model.graph.node if node.op_type == "Clip" and [values.get(name) for name in node.input[1:]] == [70.0, 600.0])
    vowels = lambda name: name in made and made[name].op_type == "Where" and made.get(made[name].input[1]) is not None \
        and made[made[name].input[1]].op_type == "Clip" and values.get(made[made[name].input[1]].input[1]) == 2.0
    voicing = next(node for node in model.graph.node if node.op_type == "Greater" and vowels(node.input[0]))
    return clip, voicing


@functools.lru_cache(maxsize=4)
def graph(path, floor):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path)
    clip, voicing = nodes(model)
    if floor != 70.0:
        model.graph.initializer.append(numpy_helper.from_array(np.array(floor, np.float32), "evaluation_floor"))
        clip.input[1] = "evaluation_floor"
    for name, kind in ((clip.output[0], TensorProto.FLOAT), (clip.input[0], TensorProto.FLOAT), (voicing.output[0], TensorProto.BOOL)):
        model.graph.output.append(helper.make_tensor_value_info(name, kind, None))
    return model.SerializeToString(), [clip.output[0], clip.input[0], voicing.output[0]]


def run(path, tokens, settings, seed):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(seed)
    serialized, names = graph(path, settings.floor)
    session = ort.InferenceSession(serialized, options, providers=["CPUExecutionProvider"])
    found = []
    for part in tokens:
        ids = np.array([part], np.int64)
        audio, frames, pitch, raw, voiced = session.run(["audio", "durations", *names], {
            "tokens": ids, "stress": np.zeros_like(ids), "voice": np.array([settings.voice], np.int64),
            "speed": np.array([settings.speed], np.float32), "pitch_shift": np.array([log_shift(settings)], np.float32), "pitch_range": np.array([settings.pitch_range], np.float32)})
        if audio.shape[1] != frames.sum() * synth.HOP:
            raise ValueError(f"the audio has {audio.shape[1]} samples, the durations give {frames.sum() * synth.HOP}")
        found.append((audio[0], frames[0], pitch.reshape(-1), raw.reshape(-1), voiced.reshape(-1)))
    return found


def processed(audio, tokens, frames, settings):
    return synth.gained(audio, np.asarray(tokens), frames, settings.quiet, settings.lift, settings.voice)


@functools.cache
def fingerprint():
    functions = (synth.gained, synth.lifted, synth.room, synth.peaking, synth.band, synth.spared, synth.levelled, synth.finished, processed, speak)
    constants = [synth.HOP, synth.RATE, synth.TAIL_SECONDS, synth.TAIL_DECAY, synth.BAND_PAD, synth.LEVEL, synth.LIFTED, synth.LIFT_STOP, synth.LIFT_HOLD, synth.LIFT_FALL,
                 synth.LIFT, synth.OWN_RISE, synth.SOUNDS, sorted(synth.OWN_LIFTS.items()), sorted(synth.PAUSES), synth.SPARED]
    return hashlib.sha256(json.dumps([[inspect.getsource(function) for function in functions], constants]).encode()).hexdigest()[:16]


def weights(timed, gaps, settings):
    return (synth.spared(timed, gaps, settings.band_spare) if settings.band_spare else None,
            synth.spared(timed, gaps, settings.tail_dry, synth.SOUNDS) if settings.tail_dry else None)


def log_shift(settings):
    return settings.semitones * float(np.log(2)) / 12


def raw_key(tokens, settings, model):
    content = json.dumps([VERSION, model, [getattr(settings, name) for name in INFERENCE], log_shift(settings), tokens])
    return hashlib.sha256(content.encode()).hexdigest()


def key(tokens, gaps, settings, model):
    return processed_key(raw_key(tokens, settings, model), gaps, settings)


def processed_key(raw, gaps, settings):
    content = json.dumps([VERSION, raw, fingerprint(), [getattr(settings, name) for name in PROCESSING], synth.LEVEL[settings.voice], gaps])
    return hashlib.sha256(content.encode()).hexdigest()


def stored(path, make):
    if not path.exists():
        values = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(partial, **values)
        partial.rename(path)
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def raw_parts(tokens, settings, model=MODEL):
    path = HOME / "raw" / f"{raw_key(tokens, settings, digest(model))}.npz"

    def make():
        outputs = run(str(model), tokens, settings, settings.seed)
        audio, frames, pitch, pitch_raw, voiced = (np.concatenate(values) for values in zip(*outputs))
        return {"audio": audio, "sizes": np.array([len(found[0]) for found in outputs]), "durations": frames, "pitch": pitch, "pitch_raw": pitch_raw, "voiced": voiced}

    found = stored(path, make)
    found["hash"] = hashlib.sha256(found["audio"].tobytes()).hexdigest()
    return found


def speak(tokens, gaps, settings=Settings(), model=MODEL):
    settings.check()
    tokens, gaps = [list(map(int, part)) for part in tokens], list(map(int, gaps))
    raw = raw_parts(tokens, settings, model)
    path = HOME / "audio" / f"{processed_key(raw['hash'], gaps, settings)}.npz"

    def make():
        audios = np.split(raw["audio"], np.cumsum(raw["sizes"])[:-1])
        frames = np.split(raw["durations"], np.cumsum([len(part) for part in tokens])[:-1])
        pieces, raws = [], []
        for part, gap, audio, sizes in zip(tokens, gaps, audios, frames, strict=True):
            pieces += [processed(audio, part, sizes, settings), np.zeros(gap, np.float32)]
            raws += [audio, np.zeros(gap, np.float32)]
        return {"audio": synth.finished(np.concatenate(pieces), settings.tail, settings.cut, settings.voice, *weights(list(zip(tokens, frames)), gaps, settings)), "raw": np.concatenate(raws), "tokens": np.concatenate(tokens),
                "durations": raw["durations"], "parts": np.repeat(np.arange(len(tokens)), [len(part) for part in tokens]), "pitch": raw["pitch"], "pitch_raw": raw["pitch_raw"],
                "voiced": raw["voiced"], "gaps": np.array(gaps)}

    found = stored(path, make)
    return Speech(**{name: found[name] for name in Speech._fields})


def parts_of(text, settings=Settings(), row=(None, None)):
    source = hadith.source(text, row)
    parts = frontend.cut(source.text, limit=settings.limit, most=settings.most)
    if not parts:
        raise ValueError("the text has no sound")
    return source, parts


def read(text, settings=Settings(), row=(None, None), model=MODEL):
    _, parts = parts_of(text, settings, row)
    return speak([part.sounds.ids for part in parts], frontend.silences(parts, stop=settings.stop), settings, model)
