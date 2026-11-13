#!/usr/bin/env python3
"""IRO's emotion bank: works out how the user feels from what they say.

  analyze("ahh it was such a long day")
    -> Reading(feeling="mind_tired", scene="tired_mind", level=2, cue="long day")

How it decides:
  1. CUES: phrases people use for each feeling ("long day", "my back hurts", "I did it").
     Each cue has a base level: 1 mild, 2 medium, 3 strong.
  2. The feeling with the most / longest cues wins.
  3. The level goes UP by one for: an intensifier ("so", "such", "really"...) or a
     sigh/cheer ("ahh", "ugh", "wow", "yay"); again for two separate medium/strong
     cues of the same feeling ("my back hurts and I have a headache"); and again for
     speaking loudly. Max 3.
  4. "not" / "never" right before a cue cancels it ("it wasn't a bad day").
  5. Questions and "what if" talk don't count as feeling it now:
       "are you happy?", "then I will be happy", "if I get tired"  -> ignored
     but wishing for a good feeling means you DON'T have it, so IRO comforts you:
       "will I ever be happy?", "I just want to be happy", "I wish I was happy" -> sad

To teach it more: add phrases to CUES. Words are matched in order, with up to two
other words allowed in between. A word ending in * matches any ending
("stress*" = stress, stressed, stressful).

Test on its own:  python3 emotion_bank.py   (type sentences, see what it decides)
"""
import re
from dataclasses import dataclass

# What the robot does for each feeling (a scene name in scenes.py).
# It responds like a caring friend: celebrates joy, comforts sadness, calms tiredness.
FEELING_TO_SCENE = {
    "content":    "happy",
    "joy":        "happy",
    "excited":    "excited",
    "sad":        "comfort",
    "body_tired": "tired",
    "mind_tired": "tired_mind",
}

# ---------------------------------------------------------------------------
# The bank:  feeling -> {level: [cue phrases]}
# ---------------------------------------------------------------------------
CUES = {
    # Calm, everyday happiness: the robot smiles with you.
    "content": {
        1: ["lovely", "nice day", "nice morning", "nice evening", "pretty good", "not bad",
            "feeling good", "feel good", "feel fresh", "relaxed", "relaxing", "peaceful",
            "calm", "cozy", "comfy", "glad", "smile", "smiling", "laugh*", "sunny",
            "good weather", "enjoy*", "that was nice", "it was nice", "had a good",
            "good time", "chill", "fun"],
        2: ["happy", "beautiful", "beautiful day", "lovely morning", "lovely evening",
            "lovely day", "wonderful", "great day", "great time", "good mood", "great mood",
            "had fun", "so much fun", "amazing", "awesome", "fantastic", "love this",
            "love it", "i love", "grateful", "thankful", "blessed", "energ*", "cheerful",
            "delighted", "good news", "made my day"],
        3: ["best mood", "so happy", "really happy", "happiest", "over the moon",
            "on top of the world", "great news", "perfect day", "everything is perfect"],
    },
    # Big happiness from an achievement: the robot celebrates.
    "joy": {
        2: ["i completed", "i finished", "finally done", "finally finished", "it worked",
            "i made it", "we made it", "got it done", "solved it", "figured it out",
            "i passed", "got accepted", "got in", "i got the", "success*"],
        3: ["i did it", "we did it", "i won", "we won", "got the job", "got promoted",
            "promotion", "passed my exam", "passed the exam", "best day", "best day ever",
            "so proud", "proud of", "dream come true", "nailed it", "celebrat*",
            "i got selected", "aced"],
    },
    # Looking forward to something: the robot gets excited too.
    "excited": {
        1: ["my trip", "vacation", "holiday", "party", "birthday", "concert", "weekend",
            "surprise", "guess what", "tomorrow is", "going to the"],
        2: ["excited", "exciting", "can't wait", "cannot wait", "let's go", "let's do this",
            "pumped", "hyped", "yay", "woohoo", "hooray", "this is huge", "big news",
            "looking forward", "so ready"],
        3: ["thrilled", "oh my god", "oh my gosh", "so excited", "really excited",
            "super excited", "going to be amazing", "this is insane", "i can't believe",
            "no way", "best news"],
    },
    # Sadness, loneliness, worry: the robot comforts you (scene "comfort").
    "sad": {
        1: ["bad day", "bad", "not my day", "alone", "by myself", "gloomy", "down", "feel down", "feeling down",
            "not great", "not good", "don't feel good", "meh", "bored", "worried", "nervous",
            "scared", "afraid", "anxious", "didn't go well", "didn't get", "sorry"],
        2: ["sad", "upset", "unhappy", "lonely", "awful day", "terrible day", "horrible day",
            "day bad", "day awful", "day terrible", "day horrible", "awful", "terrible",
            "horrible", "went wrong", "feel bad", "feeling bad",
            "miss", "missing", "homesick", "disappointed", "let me down", "i failed",
            "failed", "i lost", "rejected", "hate this", "hate my", "hurt my feelings",
            "feel empty", "not okay", "nobody understands", "no friends", "left out",
            "stay in bed", "no one to talk"],
        3: ["cry", "crying", "cried", "tears", "worst day", "heartbroken", "broke up",
            "nobody cares", "no one cares", "nobody likes me", "everything is going wrong",
            "nothing goes right", "hopeless", "worthless", "miserable", "depress*",
            "don't want to get up", "don't want to get out of bed", "can't stop crying",
            "falling apart", "so alone"],
    },
    # Physically tired, sore or unwell: the robot is sleepy and gentle with you.
    "body_tired": {
        1: ["yawn*", "nap", "need a nap", "stayed up", "my back", "my legs", "my feet",
            "my body", "hurts", "weak", "workout", "gym", "walked so much", "long walk"],
        2: ["tired", "sleepy", "sore", "pain", "paining", "painful", "headache",
            "head hurts", "back hurts", "back pain", "legs hurt", "feet hurt", "aching",
            "body aches", "didn't sleep", "couldn't sleep", "can't sleep", "no sleep",
            "need sleep", "need to sleep", "sick", "have a cold", "dizzy", "worn out",
            "eyes are closing", "cramp*"],
        3: ["exhausted", "migraine", "fever", "can't move", "dead tired", "so tired",
            "really tired", "keep my eyes open", "falling asleep", "barely awake",
            "hurts so much", "in so much pain"],
    },
    # Mentally drained, stressed, overwhelmed: the robot sighs with you, calm and slow.
    "mind_tired": {
        1: ["long day", "long week", "busy day", "busy week", "lots of work", "so much to do",
            "pressure", "deadline*", "studying", "meetings", "my brain", "mentally",
            "need a minute", "i'm done"],
        2: ["drained", "draining", "stress*", "too much work", "so much work", "hectic",
            "need a break", "need a vacation", "fried", "brain is fried", "can't think",
            "tough day", "rough day", "hard day", "so much going on", "tiring day",
            "mentally tired", "done for today", "had enough", "frustrat*", "annoyed",
            "fed up", "tiring"],
        3: ["burnt out", "burned out", "burnout", "overwhelmed", "can't take it",
            "can't do this anymore", "too much", "breaking point", "losing my mind",
            "exhausting day"],
    },
}

INTENSIFIERS = {"so", "such", "really", "very", "super", "extremely", "totally", "too",
                "incredibly", "absolutely", "completely", "truly", "seriously", "insanely"}
SIGHS = {"ahh", "ah", "aah", "ugh", "oof", "phew", "sigh", "argh", "uh", "oh"}
CHEERS = {"wow", "yay", "woo", "woohoo", "yes", "yesss", "hooray", "whoa"}
NEGATIONS = {"not", "never", "no", "isn't", "wasn't", "didn't", "don't", "doesn't",
             "aren't", "won't", "nothing", "hardly"}
MAX_GAP = 2   # other words allowed between the words of a cue

# Questions: "will i...", "are you...", "how can i...". (Vosk gives no "?", so we look
# at how the sentence starts.)
AUX = {"will", "would", "could", "can", "should", "shall", "do", "does", "did", "is",
       "are", "am", "was", "were", "have", "has", "may", "might"}
WH = {"why", "how", "what", "when", "where", "who", "which"}
SUBJECTS = {"i", "you", "we", "it", "he", "she", "they", "this", "that", "there", "iro"}
# Words that make a cue hypothetical / future, not how they feel right now.
HYPOTHETICAL = {"will", "i'll", "we'll", "you'll", "would", "i'd", "could", "might",
                "if", "maybe", "someday", "ever", "should", "wish",
                "hope", "until", "unless", "whether"}
HYPO_WINDOW = 5   # how many words before a cue to look for those
# Wishing for a good feeling = not having it -> comfort. Checked before the cue.
LONGING = [("ever",), ("wish", "i"), ("wish", "to"), ("want", "to", "be"),
           ("wanna", "be"), ("if", "only"), ("hope", "i"), ("just", "want")]

# Sighs fit tired/sad feelings; cheers fit happy/excited ones.
SIGH_FEELINGS = {"sad", "body_tired", "mind_tired"}
CHEER_FEELINGS = {"content", "joy", "excited"}


@dataclass
class Reading:
    feeling: str     # what the user feels, e.g. "mind_tired"
    scene: str       # how the robot responds, e.g. "tired_mind"
    level: int       # 1 mild, 2 medium, 3 strong
    cue: str         # the phrase that decided it
    text: str        # what was heard


def words_of(text):
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z']+", text)


def _word_match(pattern, word):
    if pattern.endswith("*"):
        return word.startswith(pattern[:-1])
    return word == pattern


def _find(cue_words, words):
    """Index of each cue word in the sentence (in order, small gaps allowed), or None."""
    for start in range(len(words)):
        if not _word_match(cue_words[0], words[start]):
            continue
        idx, pos = [start], start
        for cw in cue_words[1:]:
            nxt = None
            for j in range(pos + 1, min(pos + 2 + MAX_GAP, len(words))):
                if _word_match(cw, words[j]):
                    nxt = j
                    break
            if nxt is None:
                break
            idx.append(nxt)
            pos = nxt
        if len(idx) == len(cue_words):
            return idx
    return None


def _negated(words, first, cue_words):
    if set(cue_words) & NEGATIONS:          # the cue itself says "don't"/"not"
        return False
    return bool(set(words[max(0, first - 3):first]) & NEGATIONS)


def is_question(words):
    if len(words) < 2:
        return False
    w0, w1 = words[0], words[1]
    if w0 in AUX and w1 in SUBJECTS:                       # "will i...", "are you..."
        return True
    if w0 in WH and (w1 in AUX or (len(words) > 2 and words[2] in AUX and w1 not in SUBJECTS)):
        return True                                        # "how can i...", "why is it..."
    return False


def _has_seq(window, seq):
    n = len(seq)
    return any(tuple(window[i:i + n]) == seq for i in range(len(window) - n + 1))


def _context(words, first, question):
    """'now' (they feel it), 'longing' (they wish they did), or 'hypothetical'."""
    window = words[max(0, first - HYPO_WINDOW):first]
    longing = any(_has_seq(window, seq) for seq in LONGING)
    if longing:
        return "longing"
    if set(window) & HYPOTHETICAL:
        return "hypothetical"
    if question:
        # "why am I so tired?" = they ARE tired; "how can I be happy?" = they aren't happy
        return "self_question" if "i" in words[1:3] else "hypothetical"
    return "now"


def analyze(text, loud=False, word_conf=None, min_conf=0.0):
    """Work out the feeling in a sentence. Returns a Reading, or None if unsure.

    loud:      True if the user spoke loudly (raises the level)
    word_conf: optional list of (word, confidence) from the recognizer
    """
    words = words_of(text)
    if not words:
        return None
    conf = [c for _, c in word_conf] if word_conf and len(word_conf) == len(words) else None

    question = is_question(words)

    # matches[feeling] = list of (cue, base_level, n_words, positions)
    matches = {}
    for feeling, levels in CUES.items():
        for base, cues in levels.items():
            for cue in cues:
                cw = cue.split()
                pos = _find(cw, words)
                if pos is None or _negated(words, pos[0], cw):
                    continue
                if conf and min(conf[i] for i in pos) < min_conf:
                    continue
                ctx = _context(words, pos[0], question)
                if ctx == "self_question":
                    ctx = "longing" if feeling in CHEER_FEELINGS else "now"
                if ctx == "hypothetical":
                    continue                   # not how they feel right now
                if ctx == "longing":
                    if feeling not in CHEER_FEELINGS:
                        continue               # "I wish I was sad"?  ignore
                    # wishing to be happy = they're not: comfort them
                    lvl = 2 if "ever" in words[:pos[0]] or question else 1
                    matches.setdefault("sad", []).append(
                        (f"wishing for '{cue}'", lvl, len(cw), pos))
                    continue
                matches.setdefault(feeling, []).append((cue, base, len(cw), pos))
    if not matches:
        return None

    def score(feeling):
        ms = matches[feeling]
        return sum(n * 2 + base for _, base, n, _ in ms)

    feeling = max(matches, key=score)
    ms = sorted(matches[feeling], key=lambda m: (m[1], m[2]), reverse=True)
    cue, base, _, _ = ms[0]
    level = max(m[1] for m in ms)

    wordset = set(words)
    boost = bool(wordset & INTENSIFIERS)
    if feeling in SIGH_FEELINGS and wordset & SIGHS:
        boost = True
    if feeling in CHEER_FEELINGS and wordset & CHEERS:
        boost = True
    if boost:
        level += 1
    strong = [m for m in ms if m[1] >= 2]          # two separate medium/strong cues
    if len(strong) >= 2 and not _overlap(strong):
        level += 1
    if loud:
        level += 1
    level = max(1, min(3, level))
    return Reading(feeling, FEELING_TO_SCENE[feeling], level, cue, text)


def _overlap(ms):
    """True if all matched cues share words (e.g. 'tired' and 'so tired')."""
    sets = [set(m[3]) for m in ms]
    first = sets[0]
    return all(s & first for s in sets[1:])


def main():
    print("Type a sentence to see how IRO reads it (q to quit).")
    while True:
        try:
            line = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if line.lower() in ("q", "quit", "exit"):
            break
        r = analyze(line)
        if r:
            print(f"  feeling: {r.feeling}   robot: {r.scene}   level: {r.level}   (cue: '{r.cue}')")
        else:
            print("  (no clear feeling: robot just acknowledges)")


if __name__ == "__main__":
    main()
