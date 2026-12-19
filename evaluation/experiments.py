from evaluation import pipeline, score
from evaluation.qaala import Settings

BASE = Settings()
ABLATIONS = {
    "A post-processing": {"raw": {"lift": 0.0, "tail": 0.0}, "only the lift of last sounds": {"tail": 0.0}, "only the room tail": {"lift": 0.0}, "pauses 10 dB quieter": {"quiet": 10.0}},
    "B speed": {f"speed {value:.2f}": {"speed": value} for value in (0.90, 0.95, 1.05, 1.10, 1.15)},
    "C pitch": {"pitch range 0.8": {"pitch_range": 0.8}, "pitch range 1.2": {"pitch_range": 1.2}, "pitch range 1.4": {"pitch_range": 1.4}, "pitch 2 semitones down": {"semitones": -2.0}, "pitch 2 semitones up": {"semitones": 2.0}},
    "D parts": {"breath after 8 words": {"most": 8}, "breath after 14 words": {"most": 14}, "no added breaths": {"most": 400}, "parts of 100 sounds": {"limit": 100}, "parts of 200 sounds": {"limit": 200},
                "stop 120 ms": {"stop": 120}, "stop 350 ms": {"stop": 350}},
}
STAGES = ("signal", "fast", "phones", "times", "quality")
WATCHED = ("WER FastConformer", "PER phones", "stop sounds wrong", "vowel doubtful", "double doubtful", "contrast doubtful", "UTMOS", "DNSMOS SIG", "true peak dBFS", "raw peak dBFS", "LUFS", "pause floor dB",
           "last consonant dB", "low F0 at ends", "jitter at ends", "HNR dB", "CPP dB", "high band dB", "F0 median Hz", "F0 spread st", "phrase range st", "same contour", "sounds per s", "pause share", "pauses per minute", "pause CV", "phrase s", "word starts within 40 ms")


def unit(change):
    return BASE._replace(**change)


def name(group, label):
    return f"ablation-{group[0]}-{label.replace(' ', '-')}"


def run(rows, groups=None, voice=1):
    plain = pipeline.measure(rows, BASE._replace(voice=voice), STAGES, "ablation-base")
    noise = pipeline.measure(rows, BASE._replace(voice=voice, seed=1), STAGES, "ablation-seed-1")
    results = {"noise": {"another noise seed": score.compare(plain, noise, WATCHED)}}
    for group, changes in ABLATIONS.items():
        if groups and group[0] not in groups:
            continue
        results[group] = {label: score.compare(plain, pipeline.measure(rows, unit(change)._replace(voice=voice), STAGES, name(group, label)), WATCHED) for label, change in changes.items()}
    return results
