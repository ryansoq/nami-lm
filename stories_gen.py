#!/usr/bin/env python3
"""Stage-0 "understand the world" corpus: tiny fairy tales + everyday sentences.

TinyStories-style pretraining text for nami-lm in Traditional Chinese
(2026-12-18). Stories are composed, not filled in: a character with
abilities meets an obstacle that fits its kind, a helper whose ability
solves that obstacle (or the character's own idea), and an ending that
matches how it was solved. Other schemas: a mistake and its consequence,
season/animal behaviour with the reason, kindness, learning a skill, a plan
changed by the weather, a gift. Everyday sentences render cause-effect,
need-response, routine, weather, place-rule, animal and tool rules through
因為/所以/如果/就/只要/先/再/然後/後來 connectives. Hand-written seeds
(stories_seed.py) are always included once.

    python stories_gen.py --stories 20000 --everyday 20000 --out-dir DIR
    python stories_gen.py --scan 20000,100000,250000      # diversity at scale

Rows are {"text": ..., "src": "stories-v1:<schema>"}; train.py reads "text"
and appends EOS. Deterministic for a given --seed. Lines with a character
outside --vocab, or with a clause equal to an exam question, are dropped.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import AbstractSet, Any

import numpy as np

import everyday_lexicon as E
import stories_lexicon as L
import stories_seed

HERE = Path(__file__).parent
DEFAULT_VOCAB = HERE / "runs" / "stage1" / "tokenizer_vocab.json"
STORY_LEN = (40, 140)
EVERYDAY_LEN = (8, 63)   # + EOS fits the 64-token window
WINDOW = 64              # train.py keeps ids[:max_seq_len] of every row


def pick(rng, s):
    return rng.choice(s.split("|")) if isinstance(s, str) else rng.choice(s)


def fill(text, slots):
    for _ in range(4):
        new = re.sub(r"\{(\w+)\}", lambda m: slots.get(m.group(1), m.group(0)), text)
        if new == text:
            break
        text = new
    return text


# ---------------------------------------------------------------- characters
SPECIES = {s: dict(kind=k, abil=set(a.split()), nicks=n, mw=mw) for s, k, a, n, mw in L.ANIMALS}
BY_KIND = {}
for _s, _d in SPECIES.items():
    BY_KIND.setdefault(_d["kind"], []).append(_s)
KIDS = L.BOYS + L.GIRLS + L.KID_ROLES


class Char:
    def __init__(self, a0, a, m, kind, abil, species):
        self.a0, self.a, self.m, self.kind, self.abil, self.species = a0, a, m, kind, abil, species
        self.a0n = a0[2:] if a0.startswith("一") and len(a0) > 2 and a0[1] in "隻條匹" else a0


def animal_char(rng, species: str):
    d = SPECIES.get(species, dict(kind="land", abil=set(), nicks=[], mw="隻"))
    r = rng.random()
    if d["nicks"] and r < 0.45:
        nick = rng.choice(d["nicks"])
        a0, a = (species + nick, nick) if rng.random() < 0.7 else (f"名叫{nick}的{species}", nick)
    elif r < 0.7:
        a0 = a = species
    else:
        a0, a = f"一{d['mw']}{species}", species
    mom = species[1:] if species.startswith("小") else species
    mom = {"兔子": "兔", "猴子": "猴", "鴨子": "鴨", "蝦子": "蝦"}.get(mom, mom)
    return Char(a0, a, mom + "媽媽", d["kind"], d["abil"], species)


def kid_char(rng):
    name = rng.choice(KIDS)
    return Char(name, name, rng.choice(L.GROWNUPS), "kid", set(), name)


def make_char(rng, kinds, avoid=()):
    for _ in range(50):
        kind = rng.choice(kinds)
        if kind == "kid":
            c = kid_char(rng)
        else:
            c = animal_char(rng, rng.choice(BY_KIND[kind]))
        if not (c.abil & set(avoid)):
            return c
    return c


def friend_of(rng, a, same_kind=False):
    """Another character of a compatible kind, by species (or a child's name)."""
    if a.kind == "kid":
        return rng.choice([k for k in KIDS if k != a.species] + ["同學", "鄰居的小孩"])
    kinds = ["sea"] if a.kind == "sea" else ["land", "bird", "bug"] if a.kind in ("land", "bird", "bug") else [a.kind]
    pool = [s for k in kinds for s in BY_KIND[k] if s != a.species]
    if a.kind in ("land", "bug", "bird"):  # mostly same kind, sometimes cross-kind
        same = [s for s in BY_KIND[a.kind] if s != a.species]
        pool = same if (same_kind or rng.random() < 0.6) and same else pool
    return rng.choice(pool)


def assemble(rng, sents, a, lo, hi, optional=(), slots=None):
    """Join sentences, put the first-mention name in, and drop optional
    sentences (by index) until the story fits the length window."""
    keep = list(range(len(sents)))
    opt = [i for i in optional if i < len(sents)]
    rng.shuffle(opt)

    def render(idx):
        t = "".join(sents[i] for i in idx)
        if "{A0}" not in t and "{A0N}" not in t:
            t = t.replace("{A}", "{A0N}", 1)
        return t

    t = render(keep)
    preview = dict(slots or {}, A0=a.a0, A0N=a.a0n, A=a.a)
    while len(fill(t, preview)) > hi and opt:
        keep.remove(opt.pop())
        t = render(keep)
    return t


def sentence(s):
    s = s.strip()
    return s if s.endswith(("。", "！", "？", "」")) else s + "。"


def detail(rng, kind, t=""):
    """A scene sentence that fits the opener's season/weather, else the kind."""
    for key, words in (("winter", "冬雪冷北風"), ("autumn", "秋"), ("rain", "雨"), ("summer", "夏熱"), ("spring", "春")):
        if any(w in t for w in words):
            pool = L.DETAILS[key]
            break
    else:
        pool = L.DETAILS[kind if kind in L.DETAILS else "land"]
    return sentence(rng.choice(pool))


# ---------------------------------------------------------------- story schemas
OBST_W = {"high": 5, "narrow": 3, "heavy": 3, "across": 2, "far": 1, "lost": 4, "dark": 3, "stuck": 2, "cold": 2}
SELF_TOKENS = {"self", "round", "float", "cart", "bridge", "stones"}


def solve(obst, tok, kind):
    """Solution text, with a sea version where land wording would be wrong."""
    return L.SOLVE.get((obst, tok, kind), L.SOLVE[(obst, tok)])


def story_quest(rng):
    obst = rng.choice([o for o, w in OBST_W.items() for _ in range(w)])
    item = rng.choice(L.QUEST[obst])
    flags = set(item["f"].split())
    a = make_char(rng, item["k"].split(), avoid=L.TRIVIAL[obst])
    for _ in range(20):  # a sea item that says 游 needs a swimmer
        if a.kind != "sea" or "游" not in item["want"] + item["obs"] or "swim" in a.abil:
            break
        a = make_char(rng, item["k"].split(), avoid=L.TRIVIAL[obst])
    # helpers that can solve it
    if a.kind == "kid":
        helpers = [(n, set(t.split())) for n, t in L.HUMAN_HELPERS]
    else:
        kinds = ["sea"] if a.kind == "sea" else ["land", "bird", "bug"]
        helpers = [(s, SPECIES[s]["abil"]) for k in kinds for s in BY_KIND[k] if s != a.species]
    opts = []
    for name, ab in helpers:
        for tok in ab:
            if (obst, tok) not in L.SOLVE or tok in SELF_TOKENS:
                continue
            if tok == "shake" and "shake" not in flags:
                continue
            if tok == "magnet" and "metal" not in flags:
                continue
            opts.append((tok, name))
    selfs = ["self"] if (obst, "self") in L.SOLVE else []
    if "round" in flags and obst == "heavy":
        selfs.append("round")
    if "float" in flags:
        selfs.append("float")
    if obst == "heavy" and a.kind == "kid":
        selfs.append("cart")
    if obst == "across" and a.kind != "kid":
        selfs += ["bridge", "stones"]
    use_self = selfs and (not opts or rng.random() < 0.3)
    if use_self:
        tok, b = rng.choice(selfs), friend_of(rng, a)
    else:
        tok, b = rng.choice(opts)
    is_food = "food" in flags
    t = pick(rng, L.KID_TIMES + L.TIMES if a.kind == "kid" else L.TIMES)
    if obst == "cold":
        t = pick(rng, L.WINTER)
    want = pick(rng, item["want"])
    r = rng.random()
    if r < 0.3:
        s1 = f"{t}，{detail(rng, a.kind, t)}{{A0}}{want}。"
    elif r < 0.8:
        s1 = f"{t}，{{A0}}{want}。"
    else:
        s1 = f"{{A0}}{want}。"
    sents = [s1, sentence(pick(rng, item["obs"]))]
    if rng.random() < 0.3:
        sents.append(sentence(rng.choice(L.FEELINGS)))
    n_head = len(sents)
    if not use_self:
        lead = pick(rng, ["這時候，", "還好，", "正好", "就在這時，", "", ""])
        sents.append(sentence(lead + pick(rng, solve(obst, tok, a.kind))))
    else:
        lead = pick(rng, ["{A}不想放棄。", "{A}想了又想。", "", ""])
        sents.append(lead + sentence(pick(rng, solve(obst, tok, a.kind))))
    ends = []
    if "trash" in flags:
        ends.append(pick(rng, L.ENDINGS_TRASH[0]))
    if is_food and rng.random() < 0.6:
        ends.append(pick(rng, L.ENDINGS_FOOD[0]))
    if use_self and tok in ("self", "round", "float", "cart", "stones"):
        ends.append(pick(rng, L.ENDINGS_SELF[0]))
    else:
        ends.append(pick(rng, L.ENDINGS_HELP[0]))
        if rng.random() < 0.5:
            ends.append(pick(rng, L.ENDINGS_LATER[0]))
    sents += [sentence(e) for e in ends[:2]]
    slots = dict(X=pick(rng, item["x"]), ADJ=pick(rng, L.FRUIT_ADJ), UP=item.get("up", "樹"),
                 P=pick(rng, L.PLACES[a.kind]), Y=pick(rng, L.FOUND_AT[a.kind]), B=b, M=a.m)
    return finish(rng, sents, a, slots, optional=tuple(range(1, n_head)) + (len(sents) - 1,)), "quest"


def finish(rng, sents, a, slots, optional=()):
    text = assemble(rng, sents, a, *STORY_LEN, optional=optional, slots=slots)
    slots = dict(slots, A0=a.a0, A0N=a.a0n, A=a.a)
    text = fill(text, slots)
    text = text.replace("，，", "，").replace("。。", "。")
    return text


def chars_for(rng, spec):
    """spec: 'land kid' kinds, or species names, or 'BOYS GIRLS'."""
    toks = spec.split()
    if toks[0] in ("BOYS", "GIRLS"):
        return kid_char(rng)
    if toks[0] in SPECIES or toks[0].startswith("小"):
        return animal_char(rng, rng.choice(toks))
    return make_char(rng, toks)


def story_mistake(rng):
    kinds, beh, warn, cons, fix, lesson = rng.choice(L.MISTAKES)
    a = chars_for(rng, kinds)
    b = friend_of(rng, a)
    beh = pick(rng, beh)
    t = pick(rng, L.TIMES if a.kind != "kid" else L.TIMES + L.KID_TIMES)
    s1 = sentence(f"{t}，{beh}" if beh.startswith("{A}") and rng.random() < 0.5 else beh)
    warn = pick(rng, warn)
    ignore = pick(rng, ["{A}卻不聽。", "{A}說：「沒關係啦！」", "{A}假裝沒聽到。", "", ""])
    if not any(k in warn for k in ("說", "提醒", "叫")):  # not a warning: nothing to ignore
        ignore = ""
    sents = [s1, sentence(warn) + ignore, sentence(pick(rng, cons)),
             sentence(pick(rng, fix)), sentence(pick(rng, lesson))]
    return finish(rng, sents, a, dict(B=b, M=a.m), optional=(1, 3)), "mistake"


def story_nature(rng):
    who, trig, beh, why, end = rng.choice(L.NATURE)
    a = animal_char(rng, who)
    trig, beh, why = pick(rng, trig), pick(rng, beh), pick(rng, why)
    s1 = f"{trig}，{beh.replace('{A}', '{A0}', 1)}。"
    s2 = pick(rng, ["因為{why}。", "原來，{why}。", "{M}說，這是因為{why}。", "這是因為{why}。"]).replace("{why}", why)
    if who in ("小樹", "小毛毛蟲") and "{M}" in s2:
        s2 = f"因為{why}。"
    sents = [s1, s2, sentence(pick(rng, end))]
    r = rng.random()
    if r < 0.3:
        sents.insert(1, pick(rng, ["{B}在旁邊看著，好奇地問為什麼。", "{B}看到了，問{A}在做什麼。", "{B}覺得好奇怪。"]))
    if rng.random() < 0.3:
        sents.append(pick(rng, ["每一年，{A}都是這樣過的。", "{A}覺得好安心。", "大自然真是奇妙。", "{B}點點頭，說：「原來是這樣。」"]))
    return finish(rng, sents, a, dict(B=friend_of(rng, a), M=a.m), optional=(0, 1, len(sents) - 1)), "nature"


def story_kind(rng):
    kinds, trouble, help_, result = rng.choice(L.KIND)
    a = make_char(rng, kinds.split())
    b = friend_of(rng, a, same_kind=True)
    trouble = pick(rng, trouble)
    if rng.random() < 0.5:
        t = pick(rng, L.TIMES)
        s1 = f"{t}，{{A0N}}在{{P}}{pick(rng, L.ACTS[a.kind])}，看到{trouble}。"
    else:
        s1 = sentence(trouble) + pick(rng, ["{A0N}看到了，趕快跑過去。", "{A0N}剛好經過。", "{A0N}知道了，心裡很著急。"])
    sents = [s1, sentence(pick(rng, help_)), sentence(pick(rng, result))]
    if rng.random() < 0.3:
        sents.insert(1, sentence(pick(rng, ["{A}說：「別擔心，我來幫你。」", "{A}想了想，決定幫忙。", "{A}心裡想：要是我遇到這種事，一定也很難過。"])))
    if rng.random() < 0.5:
        sents.append(sentence(pick(rng, L.ENDINGS_LATER[0])))
    slots = dict(B=b, M=a.m, P=pick(rng, L.PLACES[a.kind]), FRUIT=pick(rng, L.FRUITS))
    return finish(rng, sents, a, slots, optional=(1, len(sents) - 1)), "kind"


def story_skill(rng):
    spec, skill, fail, advice, ok = rng.choice(L.SKILLS)
    a = chars_for(rng, spec)
    s1 = pick(rng, ["{A0}想" + skill + "。", "{A0}長大了，" + skill.replace("學", "要開始學", 1) + "了。",
                    pick(rng, L.TIMES) + "，{A0}第一次" + skill + "。", "{M}說，{A0}可以" + skill + "了。"])
    sents = [s1, sentence(pick(rng, fail)), sentence(pick(rng, advice)), sentence(pick(rng, ok))]
    if rng.random() < 0.35:
        sents.insert(2, sentence(pick(rng, ["{A}有點想放棄", "{A}難過地低下頭", "{A}不服氣，又試了一次，還是不行", "{A}看著別人做得那麼好，也好想做到"])))
    if rng.random() < 0.4:
        sents.append(pick(rng, ["{A}知道了，只要多練習，就能學會。", "{M}笑著說：「你看，多練習就做到了。」", "{A}開心得笑個不停。"]))
    return finish(rng, sents, a, dict(B=friend_of(rng, a), M=a.m), optional=(2, len(sents) - 1)), "skill"


def aligned(rng, *fields):
    """Pick the same alternative index in each "a|b" field (they belong together)."""
    alts = [f.split("|") for f in fields]
    i = rng.randrange(min(map(len, alts)))
    return [a[i] for a in alts]


def story_plan(rng):
    kinds, plan, prob, adapt, end = rng.choice(L.PLANS)
    a = make_char(rng, kinds.split())
    t = pick(rng, L.TIMES + L.KID_TIMES if a.kind == "kid" else L.TIMES)
    if "雪" in plan or "冰" in plan:
        t = pick(rng, L.WINTER)
    elif "冬" in t or "雪" in t:
        t = "有一天"
    prob, adapt, end = aligned(rng, prob, adapt, end)
    sents = [f"{t}，{{A0}}{plan}。", sentence(prob), sentence(adapt), sentence(end)]
    if rng.random() < 0.4:
        sents.insert(1, sentence(pick(rng, ["{A}前一天晚上就把東西準備好了", "{A}興奮得睡不著", "{A}一早就起床了", "{A}好期待那一天"])))
    if rng.random() < 0.3:
        sents.insert(-2, sentence(pick(rng, ["{A}有點失望", "{A}嘟著嘴，不太開心", "{A}想了一下，沒有哭"])))
    return finish(rng, sents, a, dict(B=friend_of(rng, a), M=a.m), optional=(1, 2)), "plan"


def story_gift(rng):
    kinds, occ, idea, prob, sol, end = rng.choice(L.GIFTS)
    a = make_char(rng, kinds.split())
    idea, prob, sol = aligned(rng, idea, prob, sol)
    sents = [sentence(pick(rng, occ)), sentence(idea), sentence(prob), sentence(sol), sentence(pick(rng, end))]
    return finish(rng, sents, a, dict(B=friend_of(rng, a), M=a.m), optional=(1,)), "gift"


STORY_SCHEMAS = [(story_quest, 40), (story_mistake, 16), (story_nature, 10), (story_kind, 12),
                 (story_skill, 9), (story_plan, 7), (story_gift, 6)]


# ---------------------------------------------------------------- everyday
ADULTS = {"爸爸", "媽媽", "爺爺", "奶奶", "叔叔", "阿姨", "外公", "外婆"}


def subject(rng):
    r = rng.random()
    if r < 0.4:
        s = rng.choice(E.SUBJECTS_M); return s, "他"
    if r < 0.8:
        s = rng.choice(E.SUBJECTS_F); return s, "她"
    s = rng.choice(E.SUBJECTS_SELF); return s, s


def grownup(rng, not_=""):
    return rng.choice([g for g in L.GROWNUPS if g != not_])


def strip_order(step):
    return re.sub(r"^(先|再)", "", step)


def ev_need(rng):
    st, r, r2, why = rng.choice(E.NEEDS)
    S, pron = subject(rng)
    gen = st[1:] if st.startswith("的") else st
    le = "" if st.endswith("的") or "很" in st or st.startswith("一直") else "了"
    ctx = rng.choice(E.NEED_CONTEXT) + "，" if rng.random() < 0.35 else ""
    forms = [f"{ctx}{S}{st}{le}，就{r}。", f"{S}{st}的時候，會{r}。", f"{ctx}因為{S}{st}{le}，所以{r}。",
             f"如果{gen}，就要{r}。", f"{pick(rng, E.PAST)}{S}{st}{le}，所以就{r}了。",
             f"{gen}的時候，{S}知道要{r}。", f"{gen}的時候要怎麼辦？{r}。"]
    if r2:
        forms += [f"{ctx}{S}{st}{le}，先{strip_order(r)}，再{strip_order(r2)}。"] * 2
    if why:
        forms += [f"{gen}的時候要{r}，因為{why}。", f"{S}{r}，因為{pron}{st}{le}。",
                  f"為什麼{gen}要{r}？因為{why}。"]
    return pick(rng, forms)


ACTION_START = ("把", "用", "對著", "吹", "拍", "搖", "走到", "站在", "跑", "不停", "大聲", "沒有", "一直",
                "在", "坐在", "冬天把", "早上不", "晚上太", "每天", "多吃", "打開", "先看", "手碰", "吃太")


def ev_world(rng):
    c, e, why = rng.choice(E.WORLD)
    ep = e.replace("*", "")
    ej = e.replace("*", "就") if "*" in e else ep
    S, _ = subject(rng)
    T = grownup(rng, S)
    forms = [f"如果{c}，{ej}。", f"只要{c}，{ej}。", f"{c}，{ep}。", f"{S}發現，{c}，{ep}。",
             f"{T}告訴{S}：「{c}，{ep}。」",
             f"老師說，{c}，{ep}。", f"你知道嗎？{c}，{ep}。"]
    if not c.startswith(ACTION_START):
        forms.append(f"因為{c}，所以{ep}。")
    if c.startswith(("把", "用", "往", "對著", "吹", "拍", "搖", "在冷")):
        forms.append(f"{S}{pick(rng, E.PAST)}試了一下，{c}，結果{ep.replace('會', '', 1)}。")
    if why:
        M = grownup(rng, S)
        forms += [f"{c}，{ep}，因為{why}。", f"為什麼{c}{ep}？因為{why}。",
                  f"{S}問：「為什麼{c}{ep}？」{M}說：「因為{why}。」", f"{c}{ep}，這是因為{why}。"]
    return pick(rng, forms)


def ev_routine(rng):
    ctx, steps = rng.choice(E.ROUTINES)
    steps = [strip_order(s) for s in steps]
    S, _ = subject(rng)
    i = rng.randrange(len(steps) - 1)
    a, b = steps[i], steps[i + 1]
    forms = [f"{ctx}，{S}先{a}，再{b}。", f"{S}{a}以後，就{b}。", f"{b}之前，{S}會先{a}。",
             f"{ctx}，要先{a}，然後{b}。"]
    if i + 2 < len(steps):
        c = steps[i + 2]
        forms += [f"{ctx}，{S}先{a}，再{b}，最後{c}。", f"{S}{pick(rng, E.PAST)}{a}，接著{b}，後來{c}。"]
    if len(steps) >= 4 and rng.random() < 0.15:
        forms = [f"{ctx}，{S}先{steps[0]}，再{steps[1]}，然後{steps[2]}，最後{steps[3]}。"]
    return pick(rng, forms)


def ev_weather(rng):
    fut, now, gear, why = rng.choice(E.WEATHER)
    S, _ = subject(rng)
    g = rng.choice(gear)
    while g.startswith("%") and S not in ADULTS:
        S = rng.choice(sorted(ADULTS))
    home = g.startswith("@")
    g = g.lstrip("@%")
    go = rng.choice([x for x in E.GOING if x != "去上班" or S in ADULTS])
    when = rng.choice(E.WHEN_FUT)
    why_c = why if not why.startswith("因為") else why
    forms = [f"外面{now}，{S}{'' if g.startswith('待在') else '趕快'}{g}。", f"{S}看到外面{now}，就{g}，{why_c}。",
             f"因為{when}{fut}，{grownup(rng, S)}提醒{S}要{g}。"]
    if not home:
        forms += [f"{when}{fut}，所以{S}{go}要{g}。", f"如果{when}{fut}，{S}{go}就要{g}，{why_c}。",
                  f"{S}{go}以前先看天氣預報，知道{when}{fut}，就{g}。"]
    return pick(rng, forms)


def ev_place(rng):
    p, rule, why = rng.choice(E.PLACE_RULES)
    S, _ = subject(rng)
    loc = p if p.endswith(("的時候", "上", "裡", "邊")) else "在" + p
    loc = loc if not p.endswith("的時候") else p
    forms = [f"{loc}{rule}，因為{why}。", f"{S}知道，{loc}{rule}。", f"為什麼{loc}{rule}？因為{why}。",
             f"{grownup(rng, S)}告訴{S}，{loc}{rule}。"]
    return pick(rng, forms)


def ev_animal(rng):
    a, f, why = rng.choice(E.ANIMAL_FACTS)
    S, _ = subject(rng)
    seen = rng.choice(E.SEEN_SEA if a in E.SEA_ANIMALS else E.SEEN_ZOO if a in E.ZOO_ANIMALS else E.SEEN_ANY)
    forms = [f"你知道嗎？{a}{f}。", f"{S}在{seen}看到{a}，才知道{a}{f}。",
             f"{S}{pick(rng, E.PAST)}去{seen}，{grownup(rng, S)}說{a}{f}。", f"老師告訴大家，{a}{f}。"]
    if why:
        M = grownup(rng, S)
        forms += [f"{a}{f}，因為{why}。", f"為什麼{a}{f}？因為{why}。",
                  f"{S}問{M}：「為什麼{a}{f}？」{M}說：「因為{why}。」"]
    return pick(rng, forms)


def ev_tool(rng):
    tool, use = rng.choice(E.TOOLS)
    S, _ = subject(rng)
    forms = [f"{tool}是用來{use}的。", f"沒有{tool}，就不容易{use}。"]
    if not use.startswith(("叫", "讓")):
        forms += [f"要{use}的時候，{S}會拿{tool}。", f"{S}拿{tool}來{use}。"]
    return pick(rng, forms)


def ev_chain(rng):
    steps = rng.choice(E.CHAINS)
    temporal = steps[0].startswith("~")
    steps = [x.lstrip("~") for x in steps]
    i = rng.randrange(len(steps) - 1)
    a, b = steps[i], steps[i + 1]
    forms = [f"{a}以後，{b}。", f"{a}，後來{b}。"]
    if not temporal:
        forms += [f"{a}，所以{b}。", f"因為{a}，所以{b}。"]
    if i + 2 < len(steps):
        c = steps[i + 2]
        forms += [f"{a}，{b}，後來{c}。", f"先是{a}，接著{b}，最後{c}。"]
        if not temporal:
            forms.append(f"因為{a}，所以{b}，然後{c}。")
    if len(steps) == 4 and rng.random() < 0.3:
        forms = [f"{steps[0]}，{steps[1]}，然後{steps[2]}，最後{steps[3]}。"]
        if not temporal:
            forms.append(f"因為{steps[0]}，所以{steps[1]}；後來{steps[2]}，{steps[3]}。")
    return pick(rng, forms)


EVERYDAY_SCHEMAS = [(ev_chain, 12), (ev_need, 25), (ev_world, 30), (ev_routine, 15), (ev_weather, 12),
                    (ev_place, 6), (ev_animal, 8), (ev_tool, 4)]


# ---------------------------------------------------------------- skeletons
def _slot_words():
    w = set(SPECIES) | {x[1:] for x in SPECIES if len(x) > 2} | set(KIDS) | set(L.GROWNUPS)
    for d in SPECIES.values():
        w.update(d["nicks"])
    w.update(n for n, _ in L.HUMAN_HELPERS)
    w.update(E.SUBJECTS_M + E.SUBJECTS_F + E.SUBJECTS_SELF + E.PAST + E.WHEN_FUT + E.GOING + E.NEED_CONTEXT)
    w.update(L.TIMES + L.KID_TIMES + L.WINTER + L.FRUITS + L.FRUIT_ADJ + E.ANIMALS_SEEN_AT)
    for v in list(L.PLACES.values()) + list(L.FOUND_AT.values()) + list(L.ACTS.values()):
        w.update(v)
    for items in L.QUEST.values():
        for it in items:
            w.update(it["x"].split("|"))
    for v in L.DETAILS.values():
        w.update(v)
    w.update(f.replace("{A}", "") for f in L.FEELINGS)
    return sorted((x for x in w if x), key=len, reverse=True)


_SKEL_RE = None


def skeleton(text):
    """The text with names, places, times and item words masked: two rows
    with the same skeleton differ only in what fills the slots."""
    global _SKEL_RE
    if _SKEL_RE is None:
        _SKEL_RE = re.compile("|".join(map(re.escape, _slot_words())))
    return _SKEL_RE.sub("@", text)


# ---------------------------------------------------------------- generation
def load_vocab(path):
    if not path or not Path(path).exists():
        return None
    return set(json.loads(Path(path).read_text(encoding="utf-8"))["vocab"])


def exam_clauses():
    try:
        sys.path.insert(0, str(HERE))
        import exam
        return {exam._norm(q) for q, _, _ in exam.items()}
    except Exception:  # exam bank unavailable: no ban
        return set()


def oov_chars(text, vocab):
    return {c for c in text if c not in vocab and not c.isascii()} | (
        {c for c in text if c.isascii() and not c.isalnum() and c not in vocab})


def generate(kind, n, seed, vocab=None, banned: AbstractSet[str] = frozenset(), skeleton_cap=1):
    """n unique rows of kind 'stories' or 'everyday' (seeds first). Returns
    (rows, stats) with stats counting OOV / banned / length rejects."""
    rng = random.Random(f"{kind}-{seed}")
    schemas = STORY_SCHEMAS if kind == "stories" else EVERYDAY_SCHEMAS
    lo, hi = STORY_LEN if kind == "stories" else EVERYDAY_LEN
    funcs = [f for f, w in schemas for _ in range(w)]
    seeds = stories_seed.STORIES if kind == "stories" else stories_seed.EVERYDAY + E.TIME_FACTS
    rows, seen = [], set()
    stats: dict[str, Any] = dict(oov_lines=0, oov_chars={}, banned=0, length=0, tries=0, dup=0, skeleton=0)
    skel = {}

    def offer(text, src):
        if text in seen:
            stats["dup"] += 1
            return
        seen.add(text)
        if "{" in text or "}" in text:
            raise ValueError(f"unfilled slot in {text!r}")
        if not (lo <= len(text) <= hi) and not src.endswith("seed"):
            stats["length"] += 1
            return
        if vocab is not None:
            bad = oov_chars(text, vocab)
            if bad:
                stats["oov_lines"] += 1
                for c in bad:
                    stats["oov_chars"][c] = stats["oov_chars"].get(c, 0) + 1
                return
        clauses = {c.strip() for c in re.split(r"[。？！，「」：]", text) if c.strip()}
        if clauses & banned:
            stats["banned"] += 1
            return
        if skeleton_cap and not src.endswith("seed"):
            k = skeleton(text)
            if skel.get(k, 0) >= skeleton_cap:
                stats["skeleton"] += 1
                return
            skel[k] = skel.get(k, 0) + 1
        rows.append({"text": text, "src": f"stories-v1:{src}"})

    for s in seeds:
        offer(s, f"{kind}-seed")
    while len(rows) < n and stats["tries"] < n * 40 + 200000:
        stats["tries"] += 1
        f = rng.choice(funcs)
        out = f(rng)
        text, src = out if isinstance(out, tuple) else (out, f.__name__.replace("ev_", "everyday-"))
        offer(text, src)
    return rows[:n], stats


# ---------------------------------------------------------------- trainer format
def split_sentences(text):
    return [m.group() for m in re.finditer(r".+?(?:[。！？]」?|$)", text) if m.group()]


def windows(text, size=WINDOW):
    """Rows for train.py, which appends EOS and then keeps the first `size`
    tokens (one CJK char = one token). A story longer than size-1 becomes
    rows that each start at a sentence: every sentence is complete inside
    some row, each row after the first repeats the previous row's last
    complete sentence as context, rows that are not the story's end are cut
    to exactly `size` chars (so their EOS is cut off too), and only the
    real ending keeps its EOS."""
    if len(text) <= size - 1:
        return [text]
    sents = split_sentences(text)
    starts, offs, pos = [], [], 0
    for x in sents:
        offs.append(pos)
        pos += len(x)
    i = 0
    while True:
        starts.append(i)
        suffix_len = len(text) - offs[i]
        if suffix_len <= size - 1:
            break
        j = i  # last sentence fully inside this row
        while j + 1 < len(sents) and offs[j + 1] + len(sents[j + 1]) - offs[i] <= size:
            j += 1
        nxt = j if j > i else i + 1   # overlap one sentence of context
        if nxt >= len(sents):
            break
        i = nxt
    rows = []
    for k in starts:
        suffix = text[offs[k]:]
        rows.append(suffix if len(suffix) <= size - 1 else suffix[:size])
    return rows


def trainer_rows(stories, everyday, seed):
    """One shuffled list of {"text", "src"} rows that train.py can read as is."""
    out = [dict(r, text=w) for r in stories for w in windows(r["text"])]
    out += [r for r in everyday if len(r["text"]) <= WINDOW - 1]
    random.Random(seed).shuffle(out)
    return out


# ---------------------------------------------------------------- diversity
def distinct_ngram_ratio(texts, n=3):
    total, uniq = 0, set()
    for t in texts:
        grams = [t[i:i + n] for i in range(len(t) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / max(total, 1)


def _shingles(t, k=5):
    return {t[i:i + k] for i in range(max(len(t) - k + 1, 1))}


def near_dup_rate(texts, threshold=0.8, k=5, num_perm=32, bands=8, seed=0, max_cmp=8,
                  flags=False) -> Any:  # float, or list[bool] with flags=True
    """Fraction of texts that have another text with char-k-gram Jaccard >=
    threshold. MinHash-LSH (bands x rows) proposes candidates, exact Jaccard
    confirms; each text is compared with at most max_cmp bucket mates, so the
    rate is a lower bound when buckets are huge."""
    n = len(texts)
    if n < 2:
        return [False] * n if flags else 0.0
    P = (1 << 61) - 1
    rs = np.random.RandomState(seed)
    a = rs.randint(1, 1 << 31, size=num_perm, dtype=np.int64).astype(np.uint64)
    b = rs.randint(0, 1 << 31, size=num_perm, dtype=np.int64).astype(np.uint64)
    sig = np.empty((n, num_perm), dtype=np.uint64)
    chunk = 20000
    for s0 in range(0, n, chunk):
        part = texts[s0:s0 + chunk]
        hs, offs = [], [0]
        for t in part:
            h = [hash(g) & 0x7FFFFFFF for g in _shingles(t, k)]
            hs.extend(h)
            offs.append(len(hs))
        x = np.asarray(hs, dtype=np.uint64)
        starts = np.asarray(offs[:-1])
        for j in range(num_perm):
            v = (x * a[j] + b[j]) % np.uint64(P)
            sig[s0:s0 + len(part), j] = np.minimum.reduceat(v, starts)
    rows = num_perm // bands
    flagged = np.zeros(n, dtype=bool)
    rng = random.Random(seed)
    cache = {}

    def sh(i):
        if i not in cache:
            if len(cache) > 200000:
                cache.clear()
            cache[i] = _shingles(texts[i], k)
        return cache[i]

    checked = set()
    for bnd in range(bands):
        keys = sig[:, bnd * rows:(bnd + 1) * rows]
        kh = [hash(r.tobytes()) for r in keys]
        buckets = {}
        for i, h in enumerate(kh):
            buckets.setdefault(h, []).append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in members:
                if flagged[i]:
                    continue
                others = members if len(members) <= max_cmp + 1 else rng.sample(members, max_cmp + 1)
                for j in others:
                    if j == i or (min(i, j), max(i, j)) in checked:
                        continue
                    checked.add((min(i, j), max(i, j)))
                    si, sj = sh(i), sh(j)
                    if len(si & sj) / len(si | sj) >= threshold:
                        flagged[i] = flagged[j] = True
                        break
    return flagged.tolist() if flags else float(flagged.mean())


def report(name, rows) -> dict[str, Any]:
    texts = [r["text"] for r in rows]
    chars = sum(map(len, texts))
    return dict(name=name, rows=len(texts), chars=chars, avg_len=round(chars / max(len(texts), 1), 1),
                distinct_trigram=round(distinct_ngram_ratio(texts, 3), 4),
                distinct_5gram=round(distinct_ngram_ratio(texts, 5), 4),
                near_dup_0_8=round(near_dup_rate(texts, 0.8), 4),
                near_dup_0_6=round(near_dup_rate(texts, 0.6, bands=16), 4))


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cap_for(a, kind):
    return a.skeleton_cap if kind == "stories" else a.skeleton_cap_everyday


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stories", type=int, default=20000)
    ap.add_argument("--everyday", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--out-dir", default=None, help="write stories/everyday jsonl + sample here")
    ap.add_argument("--tag", default="draft-2026-12-18")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--scan", default="", help="comma list of sizes: diversity report only")
    ap.add_argument("--no-stats", action="store_true")
    ap.add_argument("--skeleton-cap", type=int, default=1,
                    help="stories: max rows per skeleton (slot words masked); 0 = no cap")
    ap.add_argument("--skeleton-cap-everyday", type=int, default=10,
                    help="everyday: same, higher because a sentence has fewer slots")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    vocab = load_vocab(a.vocab)
    if vocab is None:
        print(f"warning: vocab {a.vocab} missing, no OOV filter")
    banned = exam_clauses()
    if a.scan:
        for size in [int(s) for s in a.scan.split(",")]:
            for kind in ("stories", "everyday"):
                rows, st = generate(kind, size, a.seed, vocab, banned, cap_for(a, kind))
                rep = report(f"{kind}@{size}", rows)
                rep.update(short=size - len(rows), oov_lines=st["oov_lines"], tries=st["tries"], skeleton_rejects=st["skeleton"])
                print(json.dumps(rep, ensure_ascii=False), flush=True)
        return
    out = {}
    for kind, n in (("stories", a.stories), ("everyday", a.everyday)):
        rows, st = generate(kind, n, a.seed, vocab, banned, cap_for(a, kind))
        out[kind] = rows
        offered = len(rows) + st["oov_lines"] + st["banned"] + st["length"]
        st_out = dict(kind=kind, rows=len(rows), tries=st["tries"], dup_draws=st["dup"],
                      oov_lines=st["oov_lines"], oov_rate=round(st["oov_lines"] / max(offered, 1), 5),
                      oov_chars="".join(sorted(st["oov_chars"])), banned=st["banned"], length_rejects=st["length"],
                      skeleton_rejects=st["skeleton"])
        if not a.no_stats:
            st_out.update(report(kind, rows))
        print(json.dumps(st_out, ensure_ascii=False), flush=True)
        if a.out_dir:
            write_jsonl(Path(a.out_dir) / f"{kind}-{a.tag}.jsonl", rows)
    if a.out_dir:
        tr = trainer_rows(out["stories"], out["everyday"], a.seed)
        write_jsonl(Path(a.out_dir) / f"stage0-train-{a.tag}.jsonl", tr)
        print(json.dumps(dict(trainer_rows=len(tr), trainer_tokens_max=sum(min(len(r["text"]) + 1, WINDOW) for r in tr)),
                         ensure_ascii=False))
        rng = random.Random(a.seed + 1)
        half = a.sample // 2
        lines = [f"[story] {r['text']}" for r in rng.sample(out["stories"], min(half, len(out["stories"])))]
        lines += [f"[everyday] {r['text']}" for r in rng.sample(out["everyday"], min(a.sample - half, len(out["everyday"])))]
        Path(a.out_dir, f"sample-{a.tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
