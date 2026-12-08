"""Make PesaBell's English voice pack "en-a": every announcement part as one whole sentence, as MP3.

  VERSION=<k> python make_en_a.py <shard> <shards> <out_dir>    (models in ./models, see .github/workflows/voice-en.yml)
  python make_en_a.py --list | --say <part> <wav>

Voice: Kokoro v1.0 (Apache-2.0, the sherpa-onnx export kokoro-multi-lang-v1_0), bf_isabella (British female, speaker
22), chosen by ear by Jesse on 2026-12-08 over five other Kokoro voices and the word clips joined end to end
(pb1-mp3). "PesaBell" is not in Kokoro's lexicon (it skipped "Pesa"): voice/en-lex.txt says it p ˈɛ s ə b ˌɛ l.

The server (pesabell-server, src/speaker/voice.js) plays, back to back:
  chime.mp3        the app's two-note bell with "PesaBell!" said as it fades (0.55 s in, like the app and pb1's 033)
  s/<n>.mp3        "One thousand, two hundred and fifty shillings received."      n = 1-99,999
  late/<hhmm>.mp3  "Missed payment at four fifty-one P M."  (补报, before s/<n>)    every minute of the day
A payment is chime + s/<n>; a missed one said later is chime + late/<hhmm> + s/<n>. The joins fall on the pauses
after "PesaBell!" and after the time, so each part is still said in one go.
MP3: MPEG-2 layer III, 16 kHz mono 16 kbps, no bit reservoir and no headers, so parts join by putting one after
the other (the speakers' format, as zh-a).

Each part is checked by a speech recognizer (Whisper tiny.en): the amount it hears must be n; a late part must be
heard with its time. Kokoro says a text the same way every time, so a part heard wrong is made again a little
slower, then a little faster; report.json lists the parts never heard right.
"""
import json, os, re, subprocess, sys, time

import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
SPEAKER = 22  # bf_isabella
SPEEDS = (1.0, 0.92, 1.08)
RATE = 16000

ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def below100(n):
    return ONES[n] if n < 20 else TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")


def below1000(n):
    h, r = divmod(n, 100)
    if not h:
        return below100(r)
    return ONES[h] + " hundred" + (" and " + below100(r) if r else "")


def words(n):
    """1-99,999 in British English: "twelve thousand, nine hundred and ninety-nine", "three thousand and fifty"."""
    t, r = divmod(n, 1000)
    if not t:
        return below1000(r)
    head = below1000(t) + " thousand"
    if not r:
        return head
    return head + (", " if r >= 100 else " and ") + below1000(r)


def sentence(n):
    w = words(n)
    return w[0].upper() + w[1:] + (" shilling received." if n == 1 else " shillings received.")


def clock(h, m):
    """4:51 PM -> "four fifty-one P M", 9:05 AM -> "nine oh five A M", 16:00 -> "four P M", 0:30 -> "twelve thirty A M"."""
    hh = h % 12 or 12
    mm = "" if m == 0 else " oh " + ONES[m] if m < 10 else " " + below100(m)
    return f"{ONES[hh]}{mm} {'A M' if h < 12 else 'P M'}"


def items(version=1):
    """(part, text to say, check: the amount or (hour 1-12, minute, am/pm))."""
    out = [(f"s/{n}", sentence(n), n) for n in range(1, 100000)]
    out += [(f"late/{h:02d}{m:02d}", f"Missed payment at {clock(h, m)}.", (h % 12 or 12, m, "am" if h < 12 else "pm"))
            for h in range(24) for m in range(60)]
    return out


# What the recognizer wrote back into a number: "1,250 shillings", "one thousand two hundred and fifty".
WORDNUM = {w: i for i, w in enumerate(ONES) if w} | {w: 10 * i for i, w in enumerate(TENS) if w} | {"oh": 0, "zero": 0}


def heard_number(text):
    """The first number in the text, digits and words mixed: "1,250", "100 and 1", "three thousand and 50"."""
    t = text.lower().replace(",", "").replace("-", " ")
    total, cur, seen = 0, 0, False
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", t):
        if w[0].isdigit():
            if "." in w:
                return None
            cur += int(w)
            seen = True
        elif w in WORDNUM:
            cur += WORDNUM[w]
            seen = True
        elif w == "hundred" and seen:
            cur *= 100
        elif w == "thousand" and seen:
            total, cur = total + cur * 1000, 0
        elif w == "and" and seen:
            continue
        elif seen:
            break
    return total + cur if seen else None


def heard_time(text):
    """(hour, minute) of "4:51 pm", "4.51pm", "905 a.m.", "1159pm", "4 51 pm", "12am", or None."""
    t = text.lower()
    m = re.search(r"(\d{1,4})(?:[:.](\d{2}))?(?:\s+(\d{2}))?\s*[ap]\.?\s*m", t)
    if not m:
        return None
    g, mm = m.group(1), m.group(2) or m.group(3)
    if mm is None and len(g) > 2:
        g, mm = g[:-2], g[-2:]
    return int(g), int(mm or 0)


def heard_right(want, text):
    t = text.lower()
    if isinstance(want, int):
        return heard_number(text) == want and "shilling" in t and "receiv" in t
    h, m, ap = want
    flat = re.sub(r"[^a-z]", "", t)
    if "miss" not in flat or "payment" not in flat or not re.search(ap[0] + r"\.?\s*m", t):
        return False
    return heard_time(text) == (h, m)


def engines(threads):
    k = os.path.join(MODELS, "kokoro-multi-lang-v1_0")
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=f"{k}/model.onnx", voices=f"{k}/voices.bin", tokens=f"{k}/tokens.txt",
            data_dir=f"{k}/espeak-ng-data", dict_dir=f"{k}/dict",
            lexicon=f"{HERE}/en-lex.txt,{k}/lexicon-gb-en.txt,{k}/lexicon-us-en.txt"),
        num_threads=threads)))
    w = os.path.join(MODELS, "sherpa-onnx-whisper-tiny.en")
    asr = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=f"{w}/tiny.en-encoder.int8.onnx",
                                                     decoder=f"{w}/tiny.en-decoder.int8.onnx",
                                                     tokens=f"{w}/tiny.en-tokens.txt", language="en",
                                                     task="transcribe", num_threads=threads)
    return tts, asr


def to16k(samples, rate):
    x = np.asarray(samples, dtype=np.float32)
    if rate == 24000:
        return resample_poly(x, 2, 3).astype(np.float32)
    assert rate == RATE, rate
    return x


def tidy(x, lead=0.03, tail=0.08):
    """lead before the first sound, tail after the last, loudest sample at 0.8."""
    loud = np.where(np.abs(x) > 0.003)[0]
    if not len(loud):
        return x
    x = x[max(loud[0] - int(lead * RATE), 0): loud[-1] + int(tail * RATE)]
    return (x * (0.8 / max(np.abs(x).max(), 1e-6))).astype(np.float32)


def mp3(pcm16k, path):
    pcm = (np.clip(pcm16k, -1, 1) * 32767).astype(np.int16).tobytes()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
                    "-c:a", "libmp3lame", "-b:a", "16k", "-reservoir", "0", "-write_xing", "0", "-id3v2_version", "0",
                    "-map_metadata", "-1", "-fflags", "+bitexact", "-f", "mp3", path], input=pcm, check=True)


def bell(n):
    """The app's two-note bell (Announcer.chimePcm, pesabell-server pack/make_pack.py), loudest at about 0.55."""
    t_all = np.arange(n) / RATE
    mix = np.zeros(n)
    for f, start in ((1318.5, 0.0), (1046.5, 0.16)):
        t = t_all - start
        on = t >= 0
        env = np.exp(-t[on] * 6.0) * np.minimum(1.0, t[on] * 400)
        mix[on] += env * (np.sin(2 * np.pi * f * t[on]) + 0.35 * np.sin(4 * np.pi * f * t[on]))
    return (mix * 9000 / 32768).astype(np.float32)


def say(tts, text, speed):
    a = tts.generate(text, sid=SPEAKER, speed=speed)
    return to16k(a.samples, a.sample_rate)


def chime(tts):
    """The bell, then "PesaBell!" from 0.55 s, then 0.15 s of quiet before the amount."""
    v = tidy(say(tts, "PesaBell!", 1.0), lead=0.02, tail=0.05)
    at = int(0.55 * RATE)
    x = bell(max(int(0.75 * RATE), at + len(v)))
    x[at:at + len(v)] += v
    return np.concatenate([x, np.zeros(int(0.15 * RATE), dtype=np.float32)])


def make(tts, asr, part, text, want):
    best = None
    for take, speed in enumerate(SPEEDS, 1):
        x = say(tts, text, speed)
        s = asr.create_stream()
        s.accept_waveform(RATE, x)
        asr.decode_stream(s)
        heard = s.result.text.strip()
        ok = heard_right(want, heard)
        if best is None or ok:
            best = (x, heard, take, ok)
        if ok:
            break
    x, heard, take, ok = best
    x = tidy(x)
    if part.startswith("late/"):  # the pause after the time, before s/<n>
        x = np.concatenate([x, np.zeros(int(0.2 * RATE), dtype=np.float32)])
    return x, {"part": part, "takes": take, "ok": ok, "heard": heard}


def main(shard, shards, out):
    shard, shards = int(shard), int(shards)
    tts, asr = engines(int(os.environ.get("THREADS", "4")))
    todo = items()[shard::shards]
    report, started = [], time.time()
    for k, (part, text, want) in enumerate(todo):
        path = os.path.join(out, part + ".mp3")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        x, row = make(tts, asr, part, text, want)
        mp3(x, path)
        report.append(row)
        if k % 100 == 0:
            print(f"shard {shard}: {k}/{len(todo)} in {time.time() - started:.0f} s", flush=True)
    if shard == 0:
        mp3(chime(tts), os.path.join(out, "chime.mp3"))
    with open(os.path.join(out, f"report-{shard}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False)
    bad = [r for r in report if not r["ok"]]
    print(f"shard {shard}: {len(report)} parts, {len(bad)} never heard right, {time.time() - started:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--list"]:
        for part, text, want in items():
            print(part, text)
    else:
        main(*sys.argv[1:4])
