"""Data for the tests of rendom-clock: twelve lines about nothing, the times of their letters, and the clock that must come out.

    py tests/fixtures/voice/make_voice.py

No voice was recorded. The test makes the sound of each take from these files: a tone where a word stands, silence between.
clock.json is calculated here a second time, by other code than the crate's, so that the two can be compared.
"""
import hashlib, json, random, struct
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).parent
TICKS, RATE, LEAD = 48_000, 8_000, 1_920        # ticks a second, samples a second of the takes, quiet kept before a word
END = 62.0
# start in seconds, id, text
LINES = [
    (0.5, "l01", "Morning is a quiet hour. The kettle hums."),
    (4.5, "l02", "[calm] Rain begins, and nobody minds."),
    (9.0, "l03", "Two chairs wait at the long table."),
    (14.0, "l04", "We open the window, pull a chair near, and listen to the rain."),
    (20.5, "l05", "A clock ticks. Is it late?"),
    (25.0, "l06", "Someone folds a paper boat and sets it down."),
    (30.5, "l07", "The boat floats across a puddle."),
    (36.0, "l08", "On a warm day the birds find one blue bowl. Later two quiet cats walk by."),
    (42.5, "l09", "By evening every cup is back on its shelf."),
    (47.0, "l10", "The lamp makes a small circle of light."),
    (52.25, "l11", "Outside, leaves turn over in the wind."),
    (57.5, "l12", "Then the lamp goes out!"),
]
# where words of l08 stand, in seconds from its first letter: strikes hang on "blue" and "walk"
FIXED = {"l08": {"blue": 2.45, "walk": 4.7}}
SEPARATE = " .,?!"
dice = random.Random(12)


def tick(seconds):
    """Half away from zero, on the decimal number that stands in the file."""
    exact = Fraction(repr(seconds)) * TICKS if isinstance(seconds, float) else seconds * TICKS
    return int(exact + Fraction(1, 2)) if exact >= 0 else -int(-exact + Fraction(1, 2))


def letters(line, text):
    """Start and end of each letter in milliseconds."""
    at, first, times, word = dice.randint(20, 160), None, [], ""
    for n, letter in enumerate(text):
        begins = letter not in SEPARATE and (n == 0 or text[n - 1] in SEPARATE)
        if begins:
            word = text[n:].split()[0].strip(SEPARATE)
        if first is None and letter not in SEPARATE and "[" not in text[: n + 1]:
            first = at
        elif first is None and "]" in text[:n] and letter != " ":
            first = at
        fixed = FIXED.get(line, {}).get(word) if begins else None
        if fixed is not None:
            at = first + round(fixed * 1000)
            times[-1][1] = at
        long = dice.randint(45, 75) if letter not in SEPARATE else 60 if letter == " " else 180
        times.append([at, at + long])
        at += long
    return times


def words_of(text, times):
    """Words with their ticks from the first spoken letter, which is the first behind a direction such as [calm]."""
    begin = text.index("]") + 1 if text.startswith("[") else 0
    while text[begin] == " ":
        begin += 1
    zero, words, n = times[begin][0], [], begin
    while n < len(text):
        if text[n] in SEPARATE:
            n += 1
            continue
        end = n
        while end < len(text) and text[end] not in SEPARATE:
            end += 1
        ticks = [tick(Fraction(ms - zero, 1000)) for ms in (times[n][0], times[end - 1][1])]
        words.append([text[n:end], *ticks])
        n = end
    return text[begin:], zero, words


def sound(samples, zero, words):
    """A take as a file: 16 bits, one channel. In a word the sample is 6000 for 20 samples and -6000 for the next 20."""
    data = [0] * samples
    for _, start, end in words:
        for n in range((zero * TICKS // 1000 + start) * RATE // TICKS, (zero * TICKS // 1000 + end) * RATE // TICKS):
            if n < samples:
                data[n] = 6000 if n // 20 % 2 == 0 else -6000
    body = struct.pack(f"<{samples}h", *data)
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(body), b"WAVE", b"fmt ", 16, 1, 1, RATE, 2 * RATE, 2, 16, b"data", len(body))
    return head + body


def write(name, value):
    path = HERE / name
    path.parent.mkdir(exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return text.encode()


samples, clock = {}, []
for start, line, text in LINES:
    times = letters(line, text)
    seconds = [[ms / 1000 for ms in side] for side in zip(*times)]
    take = write(f"takes/{line}_t1.json", {"characters": list(text), "character_start_times_seconds": seconds[0],
                                           "character_end_times_seconds": seconds[1]})
    spoken, zero, words = words_of(text, times)
    # some takes end soon after the last letter, one ends before it
    count = times[-1][1] * RATE // 1000 + {"l05": -200, "l08": 1_600}.get(line, dice.randint(100, 900))
    samples[f"{line}_t1"] = count
    cut = max(0, tick(Fraction(zero, 1000)) - LEAD)
    tail = max(count * TICKS // RATE - cut - LEAD, tick(Fraction(times[-1][1] - zero, 1000)))
    digest = hashlib.sha256(sound(count, zero, words) + take).hexdigest()
    clock.append({"id": line, "text": spoken, "take": f"{line}_t1", "sha256": digest, "start": tick(start), "span": [-LEAD, tail], "words": words})

write("samples.json", samples)
# without starts, as a script of a film has them before anybody has set them; and three lines that have theirs
write("lines.json", [[0, line, text] for _, line, text in LINES])
write("starts.json", {line: start for start, line, _ in LINES})
write("lines_with_starts.json", [[start, line, text] for start, line, text in LINES[:3]])
strikes = {
    "lamp.on": {"at": tick(1.0)}, "lamp.off": {"at": tick(4.0)},
    "bowl.rings": {"line": "l08", "words": "blue bowl", "offset": tick(0.2)},
    "door.shuts": {"line": "l08", "words": "walk by"},
}
write("clock.json", {"schema": "rendom.clock/1", "fps": [24, 1], "end": tick(END), "lines": clock, "strikes": strikes})
# other takes of l08 as lists of words: from the seventh word on 125 ms later, and so much later that it runs 140 ms into l09
eighth, ninth = clock[7], clock[8]
free = ninth["start"] + ninth["span"][0] - eighth["start"] - eighth["span"][1]
for name, later in (("l08_later.json", tick(0.125)), ("l08_long.json", free + tick(0.14))):
    write(name, [[word, *(t + (later if n >= 6 else 0) for t in ticks)] for n, (word, *ticks) in enumerate(eighth["words"])])
print("free after l08:", free / TICKS, "s;", {k: v for k, v in zip(["words"], [eighth["words"]])})
print("l04:", clock[3]["words"], "l12 ends", clock[11]["start"] + clock[11]["span"][1], [round((b["start"] - a["start"] - a["span"][1]) / TICKS, 2) for a, b in zip(clock, clock[1:])])
