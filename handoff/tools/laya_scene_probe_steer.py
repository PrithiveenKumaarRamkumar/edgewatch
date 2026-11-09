"""Laya choosing IRO's scene: all 25 at once vs a short menu. Run with edgewatch's venv."""
import sys, time, json
sys.path.insert(0, sys.argv[1] + "/src")
from edgewatch.decision.laya import LayaModel, build_sequence, to_internal

PAGE8 = {  # page 8: eyes, sound, movement
 "idle": "idle eyes, idle noises, head to centre", "hello": "happy eyes, hello sound, small turn and perk up",
 "bye": "mild happy, bye sound, slow wave shake", "yes": "mild happy, yes sound, nod", "no": "mild angry, no sound, no-no shake",
 "think": "thinking eyes, tilt and hold", "answer": "talking eyes, small talking moves", "huh": "confused eyes, puzzled tilt",
 "listen": "listening eyes, one gentle nod then hold", "happy": "happy eyes, perk up and happy wiggle", "laugh": "laughing, fast small shakes",
 "cheer": "very excited, lift up, fast shakes", "excited": "excited, fast shakes", "ooh": "mildly surprised, lift up a little",
 "shy": "blushing, turn away and lower", "surprised": "surprised, lift up", "tired": "tired eyes, head slowly sinks",
 "annoyed": "angry, puffs up, sharp shakes", "huff": "huff, turns away", "sad": "sad eyes, head lowers",
 "comfort": "caring eyes, slow caring nod", "sleep": "sleep, yawn, head down", "wake": "wake up, hello, head up",
 "tired_mind": "tired, head sinks", "ack": "blink and boop, I heard you"}
INS = "IRO is a caring robot. It never mirrors sadness or anger: it comforts a sad person and acts shy with an angry one. Which scene now?"
CASES = [  # (state, acceptable answers, short menu)
 ("A person just came into view 1 s ago and is smiling (happy 85%).", {"hello", "happy"}, ["hello", "happy", "ooh", "listen", "idle"]),
 ("The person in front of IRO has looked sad for 8 seconds (sad 78%).", {"comfort", "sad"}, ["comfort", "sad", "listen", "huh", "idle"]),
 ("The person is laughing: happy 95% for 6 seconds, big smile.", {"laugh", "happy", "cheer", "excited"}, ["laugh", "happy", "cheer", "listen", "idle"]),
 ("The person suddenly looks surprised (surprise 80%) and is staring at IRO.", {"ooh", "surprised", "huh"}, ["ooh", "surprised", "huh", "hello", "idle"]),
 ("The person who was here for 2 minutes is walking away and is leaving the room.", {"bye"}, ["bye", "sad", "idle", "listen", "huh"]),
 ("The person has looked angry at IRO for 5 seconds (angry 70%).", {"shy", "sad", "comfort", "huh"}, ["shy", "comfort", "sad", "huh", "annoyed"]),
 ("Nobody has been in view for 10 minutes and it is 11 pm.", {"sleep", "tired", "idle"}, ["sleep", "tired", "idle", "hello", "listen"]),
 ("A person with a neutral face (neutral 90%) has been quietly watching IRO for 20 seconds.", {"listen", "hello", "huh", "idle", "ooh"}, ["hello", "listen", "huh", "idle", "ooh"]),
]

m = LayaModel(sys.argv[2], precision=sys.argv[3] if len(sys.argv) > 3 else "int8")
def q(opts, desc):
    return {"type": "choice", "instructions": INS, "criteria": {k: (PAGE8[k] if desc else None) for k in opts}}
variants = {"25 names": lambda c: q(PAGE8, False), "25 + page-8 descriptions": lambda c: q(PAGE8, True),
            "5-option menu + descriptions": lambda c: q(c[2], True)}
# what the 25-option question keeps of its own text
for name, mk in variants.items():
    qi = to_internal(mk(CASES[0])); ids, mk_ = build_sequence(m.tok, CASES[0][0], qi, m.max_len, m.head_max_len)
    head = ids[:mk_[0]]; opt0 = ids[mk_[0]:mk_[1]]
    print(f"[{name}] instruction kept: {m.tok.tok.decode(head)!r}; first option kept: {m.tok.tok.decode(opt0)!r}")
print()
m.predict(CASES[0][0], {"w": variants["25 names"](CASES[0])})  # warm-up
for name, mk in variants.items():
    hits, ms, confs = 0, [], []
    for state, ok, menu in CASES:
        r = m.predict(state, {"s": mk((state, ok, menu))})
        a = r["answers"]["s"]; top = sorted(a["probabilities"].items(), key=lambda kv: -kv[1])[:3]
        hits += a["choice"] in ok; ms.append(r["timing_ms"]["total"]); confs.append(a["confidence"])
        print(f"  {'OK ' if a['choice'] in ok else 'BAD'} {a['choice']:<10} conf {a['confidence']:.2f} act {a['action']['act_probability']:.2f}  top3 {top}  {r['usage']['input_tokens']} tok")
    print(f"[{name}] {hits}/{len(CASES)} acceptable; median {sorted(ms)[len(ms)//2]:.0f} ms; mean confidence {sum(confs)/len(confs):.2f}\n")
