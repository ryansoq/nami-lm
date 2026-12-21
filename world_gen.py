#!/usr/bin/env python3
"""Bigger stage-0 corpus (2026-12-20): everyday sentences, stories and QA
composed from world_lexicon.py, on top of stories_gen.py (v1).

stories_gen.py's everyday rules saturate at ~21.6k distinct sentences and
its stories reach 8 % near-duplicates at 100k. This adds compositional
schemas (places x activities x companions x times, feelings with causes and
responses, computed counting sums, comparisons stated only in the true
direction, categories with an odd one out, jobs, food, body, seasons,
manners, road rules, chores, growth chains) for both sentences and
multi-sentence stories, and a QA set built from the same tables plus
question paraphrases of the world-knowledge teacher QA (teacher-qa-2026-12-16,
no persona / Ryan / Nami rows). Every row is checked against the frozen
vocab, exam v1 questions, the v1 held-out set and exam v2 (near-duplicate
test from exam.py), so the exams stay held out.

    python world_gen.py --scan 100000,500000          # diversity per kind
    python world_gen.py --everyday 1500000 --stories 600000 --qa 300000 --out-dir DIR

Rows: {"text": ..., "src": "world-v1:<schema>"} or {"q", "a", "src"}.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import stories_gen as SG
import world_lexicon as W

HERE = Path(__file__).parent


def pick(rng, s):
    return rng.choice(s.split("|")) if isinstance(s, str) else rng.choice(s)


# ---------------------------------------------------------------- subjects
def person(rng, kids_only=False):
    """(name, pronoun). Kids most of the time; family members otherwise."""
    r = rng.random()
    if r < 0.35 or kids_only and r < 0.5:
        return rng.choice(W.BOYS), "他"
    if r < 0.7 or kids_only:
        return rng.choice(W.GIRLS), "她"
    if r < 0.85:
        return rng.choice(W.FAMILY_M), "他"
    return rng.choice(W.FAMILY_F), "她"


def grownup(rng, not_=""):
    return rng.choice([g for g in sorted(W.ADULTS) if g != not_])


def companion(rng, s):
    return rng.choice([c for c in W.COMPANIONS if c != s])


def when(rng):
    r = rng.random()
    if r < 0.35:
        return rng.choice(W.TIMES_PAST)
    if r < 0.6:
        return rng.choice(W.TIMES_WEEK)
    if r < 0.85:
        return rng.choice(W.TIMES_DAY)
    return rng.choice(W.TIMES_PAST) + rng.choice(["早上", "下午", "晚上"])


HOME = {"廚房", "客廳", "房間", "浴室", "陽台"}
NOT_FUN = HOME | {"醫院", "牙醫診所", "郵局"}


def place(rng, s="", outing=False):
    p = rng.choice([x for x in W.PLACE_NAMES if not outing or x not in NOT_FUN])
    acts, sees, events, rules = W.PLACES[p]
    acts = [a for a in acts.split("|") if a not in W.GROWNUP_ONLY_ACTS or s in W.ADULTS]
    return p, acts, sees.split("|"), events.split("|"), [r for r in rules.split("|") if r]


def at(p):
    return p if p.endswith(("上", "裡", "邊", "下")) else "在" + p


# ---------------------------------------------------------------- everyday sentences
def ev_outing(rng):
    S, pron = person(rng)
    p, acts, sees, events, rules = place(rng, S)
    if p in HOME:
        act = rng.choice(acts)
        return pick(rng, [f"{S}在{p}{act}。", f"{when(rng)}，{S}在{p}{act}，{rng.choice(events)}。".replace("{S}", S),
                          f"在{p}可以{act}。", f"{S}在{p}看到{rng.choice(sees)}。"] +
                    [f"在{p}，{r}。" for r in rules])
    act = rng.choice(acts)
    act2 = rng.choice([a for a in acts if a != act] or acts)
    T = when(rng)
    C = companion(rng, S)
    loc = at(p)
    go = "去" + p if not p.endswith(("上", "裡")) else "到" + p
    forms = [f"{T}，{S}和{C}{go}{act}。", f"{T}，{S}{loc}{act}，看到{rng.choice(sees)}。",
             f"{S}最喜歡{go}{act}。", f"{loc}可以{act}，也可以{act2}。",
             f"{S}{loc}{act}的時候，{rng.choice(events)}。", f"{T}，{S}{go}，先{act}，再{act2}。",
             f"{S}問{C}：「我們可以{go}{act}嗎？」", f"{loc}，{S}看到了{rng.choice(sees)}。",
             f"{T}{S}去了哪裡？{pron}{go}{act}了。"]
    if rules:
        rule = rng.choice(rules)
        forms += [f"{loc}，{rule}。", f"{grownup(rng, S)}告訴{S}，{loc}{rule}。", f"{S}知道{loc}{rule}。"]
    return pick(rng, forms).replace("{S}", S)


def feeling(rng):
    f = rng.choice(list(W.FEELINGS))
    causes, resps, signs = (x.split("|") for x in W.FEELINGS[f])
    return f, causes, resps, signs


def ev_feel(rng):
    S, pron = person(rng, kids_only=True)
    f, causes, resps, signs = feeling(rng)
    c, r, sg = rng.choice(causes), rng.choice(resps), rng.choice(signs)
    M = grownup(rng, S)
    forms = [f"因為{c}，{S}覺得很{f}。", f"{c}的時候，{S}會覺得{f}。", f"{S}覺得{f}的時候，會{r}。",
             f"{S}{sg}，因為{pron}很{f}。", f"{S}{sg}，原來是{c}。", f"覺得{f}的時候，可以{r}。",
             f"{M}問{S}：「你怎麼了？」{S}說：「我好{f}，因為{c}。」",
             f"{S}{c}，所以{sg}。", f"{c}，{S}好{f}，就{r}。"]
    out = pick(rng, forms)
    if "「" in out:
        out = out.replace("{pron}", "我")
    return out.replace("{pron}", pron).replace("{S}", S)


EDIBLE = {"蘋果", "橘子", "糖果", "餅乾", "香蕉", "草莓"}


def n_(k):
    return W.NUM[k]


def ev_count(rng):
    obj, mw = rng.choice(W.COUNTABLES)
    S, pron = person(rng, kids_only=True)
    r = rng.random()
    if r < 0.3:
        n, m = rng.randint(1, 10), rng.randint(1, 9)
        g = rng.choice([x for x in W.GIVERS if x != S])
        return pick(rng, [f"{S}有{n_(n)}{mw}{obj}，{g}又給了{pron}{n_(m)}{mw}，現在一共有{n_(n + m)}{mw}。",
                          f"{S}本來有{n_(n)}{mw}{obj}，後來又多了{n_(m)}{mw}，變成{n_(n + m)}{mw}了。",
                          f"{n_(n)}{mw}{obj}加上{n_(m)}{mw}{obj}，一共是{n_(n + m)}{mw}。",
                          f"{n_(n)}{mw}{obj}再加{n_(m)}{mw}是幾{mw}？是{n_(n + m)}{mw}。"])
    if r < 0.6:
        n = rng.randint(2, 15)
        m = rng.randint(1, n)
        takers = [t for t in W.TAKERS if obj in EDIBLE or "吃" not in t]
        t = rng.choice(takers)
        left = f"還剩下{n_(n - m)}{mw}" if n > m else f"一{mw}都不剩了"
        return pick(rng, [f"{S}有{n_(n)}{mw}{obj}，{t}{n_(m)}{mw}，{left}。",
                          f"桌上有{n_(n)}{mw}{obj}，拿走{n_(m)}{mw}以後，{left}。",
                          f"{n_(n)}{mw}{obj}少了{n_(m)}{mw}，{left}。"])
    if r < 0.85:
        S2, _ = person(rng, kids_only=True)
        if S2 == S:
            return ev_count(rng)
        n, m = rng.sample(range(1, 16), 2)
        more, d = (S, n - m) if n > m else (S2, m - n)
        return pick(rng, [f"{S}有{n_(n)}{mw}{obj}，{S2}有{n_(m)}{mw}，{more}的比較多，多了{n_(d)}{mw}。",
                          f"{S}有{n_(n)}{mw}{obj}，{S2}有{n_(m)}{mw}。誰的{obj}比較多？{more}的比較多。"])
    a, b = rng.randint(2, 5), rng.randint(2, 4)
    box = rng.choice(["盤子", "籃子", "袋子", "盒子"])
    return pick(rng, [f"每個{box}裡有{n_(a)}{mw}{obj}，{n_(b)}個{box}一共有{n_(a * b)}{mw}。",
                      f"{S}把{n_(a * b)}{mw}{obj}平分給{n_(b)}個人，每個人可以拿到{n_(a)}{mw}。"])


def ev_compare(rng):
    adj = rng.choice(list(W.COMPARE))
    idx, more, less = W.COMPARE[adj]
    for _ in range(50):
        x, y = rng.sample(W.THINGS, 2)
        if abs(x[idx] - y[idx]) >= 2:
            break
    else:
        return None
    if x[idx] < y[idx]:
        x, y = y, x
    X, Y = x[0], y[0]
    forms = [f"{X}比{Y}{more}。", f"{Y}比{X}{less}。", f"{Y}沒有{X}那麼{more}。",
             f"{X}和{Y}比起來，{X}比較{more}，{Y}比較{less}。", f"{X}和{Y}，哪一個比較{more}？{X}比較{more}。",
             f"{Y}和{X}，誰比較{less}？{Y}比較{less}。"]
    z = rng.choice(W.THINGS)
    vals = sorted([x, y, z], key=lambda t: t[idx])
    if z[0] not in (X, Y) and vals[2][idx] - vals[1][idx] >= 2 and vals[1][idx] - vals[0][idx] >= 2:
        trio = [x, y, z]
        rng.shuffle(trio)
        names = f"{trio[0][0]}、{trio[1][0]}和{trio[2][0]}"
        forms += [f"{names}裡面，{vals[2][0]}最{more}，{vals[0][0]}最{less}。",
                  f"{names}，誰最{more}？{vals[2][0]}最{more}。"]
    return pick(rng, forms)


CAT_IS = {"身體的部位": "{x}是身體的一部分", "季節": "{x}是一個季節", "顏色": "{x}是一種顏色",
          "天氣": None}


def ev_category(rng):
    cat = rng.choice(list(W.CATEGORIES))
    mem = W.CATEGORIES[cat].split()
    x, y, z = rng.sample(mem, 3)
    other = rng.choice([c for c in W.CATEGORIES if c != cat])
    w = rng.choice(W.CATEGORIES[other].split())
    is_ = CAT_IS.get(cat, "{x}是一種{cat}")
    four = [x, y, z, w]
    rng.shuffle(four)
    S, _ = person(rng, kids_only=True)
    forms = [f"{x}和{y}都是{cat}。", f"{x}、{y}和{z}都是{cat}，可是{w}不是。",
             f"{'、'.join(four[:3])}和{four[3]}，哪一個不是{cat}？是{w}。",
             f"說到{cat}，{S}會想到{x}和{y}。", f"{x}、{y}、{z}都是{cat}，{w}是{other}。"]
    if is_:
        forms += [is_.format(x=x, cat=cat) + "。", f"{w}不是{cat}，" + is_.format(x=w, cat=other) + "。"]
    return pick(rng, forms)


MADE_OF = {"麵粉", "黃豆", "糯米", "麵粉和雞蛋"}
BORN_OF = {"母雞": "雞蛋是母雞生的", "蜜蜂": "蜂蜜是蜜蜂做的", "乳牛": "牛奶是從乳牛來的"}


def ev_food(rng):
    food, mw, taste, cat, src = rng.choice(W.FOODS)
    S, pron = person(rng)
    T = when(rng)
    if src in BORN_OF:
        origin = BORN_OF[src]
    elif src in MADE_OF:
        origin = f"{food}是用{src}做的"
    elif src in ("土裡",):
        origin = f"{food}是從土裡挖出來的"
    elif src.endswith(("樹", "藤")):
        origin = f"{food}長在{src}上"
    elif src.endswith(("田", "園")):
        origin = f"{food}是從{src}採來的"
    else:
        origin = f"{food}是在{src}買的"
    n = rng.randint(1, 3)
    forms = [f"{food}吃起來{taste}。", f"{origin}。", f"{T}，{S}吃了{n_(n)}{mw}{food}，{taste}。",
             f"{S}最喜歡吃{food}，因為{food}{taste}。", f"{food}{taste}，{S}一口就吃完了。"]
    if cat in ("水果", "蔬菜", "點心", "飲料"):
        forms += [f"{food}是一種{cat}。"]
    adv = W.FOOD_CATS.get(cat)
    if adv:
        forms += [f"{food}是{cat}，{adv}。"]
    return pick(rng, forms)


def ev_job(rng):
    job = rng.choice(list(W.JOBS))
    wp, does, tool = W.JOBS[job]
    d = pick(rng, does)
    S, _ = person(rng, kids_only=True)
    forms = [f"{job}在{wp}工作。", f"{job}的工作是{d}。", f"{S}長大想當{job}，因為{job}可以{d}。",
             f"{job}會用{tool}來工作。", f"{job}每天都要{d}，好辛苦。", f"{S}問：「{job}在做什麼？」{grownup(rng)}說：「{job}{d}。」",
             f"謝謝{job}{d}。"]
    return pick(rng, forms)


def ev_body(rng):
    if rng.random() < 0.5:
        part, use = rng.choice(W.BODY)
        forms = [f"我們用{part}{use}。", f"{part}是用來{use}的。"]
        if part not in ("頭髮", "皮膚", "骨頭", "心臟", "肺", "胃"):
            forms.append(f"如果把{part}遮起來，就不能{use}了。")
        return pick(rng, forms)
    a, b = rng.choice(W.HEALTH)
    S, _ = person(rng)
    M = grownup(rng, S)
    return pick(rng, [f"{a}，{b}。", f"要{a}，這樣{b}。", f"{M}說要{a}，因為這樣{b}。",
                      f"為什麼要{a}？因為這樣{b}。", f"{S}每天都{a}，{b}。"])


def ev_season(rng):
    s = rng.choice(list(W.SEASONS))
    weather, nature, acts, clothes = (W.SEASONS[s][i] for i in range(4))
    wt, nt, ac = pick(rng, weather), pick(rng, nature), pick(rng, acts)
    S, _ = person(rng)
    return pick(rng, [f"{s}的時候，{wt}。", f"{s}到了，{nt}。", f"{s}可以{ac}。", f"{s}要穿{clothes}。",
                      f"{S}最喜歡{s}，因為{s}可以{ac}。", f"{s}{wt}，{nt}。", f"{s}{wt}，所以要穿{clothes}。",
                      f"你知道{s}有什麼特別的嗎？{nt}。"])


SOUND_VERB = {"雷": "響", "雨": "下", "時鐘": "走", "風": "吹", "門鈴": "響", "火車": "開過去", "溪水": "流"}


def ev_sound(rng):
    x, snd = rng.choice(W.SOUNDS)
    v = SOUND_VERB.get(x, "叫")
    S, _ = person(rng)
    return pick(rng, [f"{x}{snd}地{v}。", f"{S}聽到{snd}的聲音，原來是{x}。", f"{x}的聲音是{snd}。",
                      f"什麼東西會{snd}地{v}？是{x}。"])


def ev_opposite(rng):
    a, b, ea, eb = rng.choice(W.OPPOSITES)
    if rng.random() < 0.5:
        a, b, ea, eb = b, a, eb, ea
    return pick(rng, [f"{a}的相反是{b}。", f"{ea}很{a}，{eb}很{b}。", f"{ea}比{eb}{a}。",
                      f"{eb}比{ea}{b}。", f"{ea}和{eb}，一個{a}，一個{b}。"])


def ev_manners(rng):
    sit, rule = rng.choice(W.MANNERS)
    S, _ = person(rng, kids_only=True)
    M = grownup(rng, S)
    return pick(rng, [f"{sit}，{rule}。", f"{M}告訴{S}，{sit}{rule}。", f"{S}知道{sit}{rule}。",
                      f"老師說，{sit}{rule}。", f"{sit}應該怎麼做？{rule}。"])


def ev_transport(rng):
    t, verb, rules, good = rng.choice(W.TRANSPORT)
    S, _ = person(rng)
    p = rng.choice(W.PLACE_NAMES)
    if rng.random() < 0.4:
        sit, rule, why = rng.choice(W.ROAD_RULES)
        return pick(rng, [f"{sit}，{rule}，因為{why}。", f"{grownup(rng, S)}說{sit}{rule}。",
                          f"為什麼{sit}{rule}？因為{why}。"])
    return pick(rng, [f"{when(rng)}，{S}{verb}{t}去{p}。", f"{verb}{t}的時候，{pick(rng, rules)}。",
                      f"{t}的好處是{good}。", f"{S}第一次{verb}{t}，覺得好新奇。"])


def ev_chore(rng):
    c, tool, why = rng.choice(W.CHORES)
    S, _ = person(rng, kids_only=True)
    M = grownup(rng, S)
    forms = [f"{S}幫忙{c}，{why}。", f"{when(rng)}，{S}在家幫{M}{c}。", f"要{c}，{why}。",
             f"{S}{c}以後，{M}誇{S}是好幫手。"]
    if tool:
        forms += [f"{S}用{tool}{c}。", f"{c}要用{tool}。"]
    return pick(rng, forms)


def ev_holiday(rng):
    h = rng.choice(W.HOLIDAYS)
    act = pick(rng, W.HOLIDAY_ACTS[h])
    S, _ = person(rng)
    return pick(rng, [f"{h}的時候，{act}。", f"{S}最喜歡{h}，因為{act}。", f"每年{h}，{act}。"])


DAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期天"]
MONTHS = ["一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "十一月", "十二月"]


def ev_time(rng):
    r = rng.random()
    if r < 0.4:
        i = rng.randrange(7)
        return pick(rng, [f"今天是{DAYS[i]}，明天是{DAYS[(i + 1) % 7]}。",
                          f"今天是{DAYS[i]}，昨天是{DAYS[i - 1]}。",
                          f"{DAYS[i]}的下一天是{DAYS[(i + 1) % 7]}。"])
    if r < 0.6:
        i = rng.randrange(12)
        return pick(rng, [f"{MONTHS[i]}的下一個月是{MONTHS[(i + 1) % 12]}。",
                          f"{MONTHS[i]}過完，就是{MONTHS[(i + 1) % 12]}了。"])
    S, _ = person(rng, kids_only=True)
    h = rng.randint(6, 8)
    k = rng.randint(1, 3)
    act1, act2 = rng.choice([("起床", "出門"), ("吃早餐", "去上學"), ("寫完功課", "去洗澡"), ("到公園", "回家")])
    return f"{S}{n_(h)}點{act1}，過了{n_(k)}個小時，{n_(h + k)}點{act2}。"


def ev_chain2(rng):
    steps = rng.choice(W.CHAINS2)
    temporal = steps[0].startswith("~")
    steps = [x.lstrip("~") for x in steps]
    i = rng.randrange(len(steps) - 1)
    a, b = steps[i], steps[i + 1]
    forms = [f"{a}以後，{b}。", f"{a}，後來{b}。", f"先{a}，然後{b}。"]
    if i + 2 < len(steps):
        c = steps[i + 2]
        forms += [f"{a}，{b}，後來{c}。", f"先是{a}，接著{b}，最後{c}。"]
    if rng.random() < 0.3:
        forms = [f"{steps[0]}，{steps[1]}，然後{steps[2]}，最後{steps[3]}。"]
    if not temporal and rng.random() < 0.3:
        forms.append(f"因為{a}，所以{b}。")
    return pick(rng, forms)


POS_FEEL = ["開心", "高興", "快樂", "滿足"]


def ev_diary(rng):
    S, pron = person(rng)
    p, acts, sees, events, _ = place(rng, S, outing=True)
    if len(acts) < 2:
        return None
    a1, a2 = rng.sample(acts, 2)
    C = companion(rng, S)
    T = rng.choice(W.TIMES_PAST)
    e = rng.choice(events).replace("{S}", S)
    end = pick(rng, [f"{S}覺得好{rng.choice(POS_FEEL)}", "回家的時候天都黑了", f"{S}好想再去一次",
                     f"{S}把這件事寫進了日記", "大家都玩得很開心"])
    go = "去" + p if not p.endswith(("上", "裡")) else "到" + p
    return pick(rng, [f"{T}，{S}和{C}{go}。他們先{a1}，再{a2}。{end}。",
                      f"{T}，{S}和{C}{go}{a1}。{e}。{end}。",
                      f"{T}{S}{go}{a1}，還看到{rng.choice(sees)}。{end}。"])


EVERYDAY2 = [(ev_outing, 16), (ev_feel, 12), (ev_count, 10), (ev_compare, 6), (ev_category, 7), (ev_food, 7),
             (ev_job, 5), (ev_body, 5), (ev_season, 5), (ev_sound, 3), (ev_opposite, 3), (ev_manners, 4),
             (ev_transport, 4), (ev_chore, 4), (ev_holiday, 3), (ev_time, 3), (ev_chain2, 5), (ev_diary, 10)]


# ---------------------------------------------------------------- stories
def sent(s):
    return SG.sentence(s)


def st_outing(rng):
    S, pron = person(rng, kids_only=True)
    p, acts, sees, events, rules = place(rng, S, outing=True)
    if len(acts) < 2:
        return None
    a1, a2 = rng.sample(acts, 2)
    C = companion(rng, S)
    T = rng.choice(W.TIMES_PAST + W.TIMES_WEEK + W.HOLIDAYS)
    go = "去" + p if not p.endswith(("上", "裡")) else "到" + p
    s = [pick(rng, [f"{T}，{S}和{C}{go}", f"{T}，{C}帶{S}{go}", f"{T}天氣很好，{S}和{C}一起{go}"]),
         pick(rng, [f"一到那裡，{S}就看到{rng.choice(sees)}", f"那裡有{rng.choice(sees)}"]),
         pick(rng, [f"他們先{a1}，再{a2}", f"{S}先{a1}，接著又{a2}", f"{S}{a1}，{C}在旁邊看著"]),
         rng.choice(events).replace("{S}", S)]
    if rules and rng.random() < 0.5:
        s.append(pick(rng, [f"{C}提醒{S}，{at(p)}{rng.choice(rules)}", f"{S}記得{at(p)}{rng.choice(rules)}"]))
    s.append(pick(rng, [f"回家的路上，{S}說：「今天真好玩，下次還要再來！」", f"那天晚上，{S}把今天的事畫成了一張畫",
                        f"{S}累得在車上睡著了", f"{S}覺得這是最{rng.choice(POS_FEEL)}的一天",
                        f"睡覺前，{S}把這件事告訴了{grownup(rng)}"]))
    return "".join(sent(x) for x in s)


SCENE_DETAILS = ["外面的太陽好大", "窗外下著小雨", "天上飄著白白的雲", "風輕輕地吹著", "院子裡的花開得好漂亮",
                 "樹上的小鳥一直在唱歌", "天氣有一點冷", "天空藍藍的", "路邊的樹葉一片一片掉下來",
                 "遠遠傳來狗叫聲", "家裡飄著飯菜的香味", "時鐘滴答滴答地走著"]


def detail(rng, p=0.35):
    return [rng.choice(SCENE_DETAILS)] if rng.random() < p else []


def st_feel(rng):
    S, pron = person(rng, kids_only=True)
    f, causes, resps, signs = feeling(rng)
    c, r, sg = rng.choice(causes), rng.choice(resps), rng.choice(signs)
    M = grownup(rng, S)
    C = companion(rng, S)
    T = when(rng)
    neg = f in ("難過", "生氣", "害怕", "緊張", "累", "無聊", "失望")
    subj_first = not c.startswith(("晚上", "下雨", "有人", "最喜歡", "積木", "冰淇淋", "好朋友", "養的", "同學", "爸爸",
                                   "朋友", "明天", "聖誕", "新的", "想要", "比賽", "生病", "雨停", "媽媽", "外婆", "放暑假"))
    s = [f"{T}，{S}{c}" if subj_first and rng.random() < 0.6 else f"{T}，{c}"] + detail(rng)
    s.append(pick(rng, [f"{S}{sg}", f"{S}覺得好{f}，{sg}", f"{S}心裡好{f}"]))
    if neg:
        s += [pick(rng, [f"{M}看到了，摸摸{S}的頭，問{pron}怎麼了", f"{M}走過來，輕輕抱住{S}",
                         f"{C}發現{S}不太對勁，走過來陪{pron}", f"{M}坐到{S}旁邊，什麼都沒說，只是陪著{pron}"]),
              pick(rng, [f"{S}說：「我好{f}。」", f"{S}小聲地說出了心裡的話", f"{S}把事情一五一十地說了出來", ""]),
              pick(rng, [f"{M}說：「覺得{f}沒有關係，我們可以{r}。」", f"{M}陪著{S}一起{r}",
                         f"{M}教{S}，{f}的時候可以{r}", f"{S}想了想，決定{r}"]),
              pick(rng, [f"過了一會兒，{S}覺得好多了", f"後來，{S}又笑了", f"{S}知道了，{f}的時候可以{r}",
                         f"那天晚上，{S}睡得很好", f"第二天，{S}又開開心心地出門了"])]
    else:
        s += [pick(rng, [f"{S}{r}", f"{S}忍不住{r}", f"{S}馬上{r}"]),
              pick(rng, [f"{C}問{S}：「什麼事這麼{f}？」", f"{M}看到{S}這麼{f}，也跟著笑了", ""]),
              pick(rng, [f"那天晚上，{S}一直想著這件事", f"{S}覺得今天真是太棒了", f"{S}把這件事寫進了日記",
                         f"{S}希望每天都能這麼{f}", f"{S}決定明天也要把這件事告訴老師"])]
    out = "".join(sent(x) for x in s if x)
    return out.replace("{pron}", pron)


def st_lost(rng):
    S, pron = person(rng, kids_only=True)
    obj, mw, _, use = rng.choice(W.OBJECTS)
    p1, p2 = rng.sample(["沙發底下", "書包裡", "床底下", "桌子下面", "門口的鞋櫃", "外套口袋", "玩具箱裡",
                         "陽台", "廚房的櫃子", "洗衣籃裡", "車子的座位下面", "院子裡"], 2)
    M = grownup(rng, S)
    T = when(rng)
    s = [pick(rng, [f"{T}，{S}要{use}，卻找不到{pron}的{obj}", f"{T}，{S}的{obj}不見了"]),
         pick(rng, [f"{S}急得到處找", f"{S}翻來翻去，怎麼都找不到"]),
         f"{pron}先找了{p1}，沒有",
         pick(rng, [f"{M}說：「想一想，你最後一次用它是在哪裡？」", f"{M}叫{S}先別急，慢慢想"]),
         pick(rng, [f"{S}想起來了，跑到{p2}一看，{obj}果然在那裡", f"最後，{S}在{p2}找到了{obj}"]),
         pick(rng, [f"從此以後，{S}用完東西都會放回原來的地方", f"{S}鬆了一口氣，把{obj}收好",
                    f"{S}說：「下次我要把東西放好。」"])]
    return "".join(sent(x) for x in s)


def st_count(rng):
    S, pron = person(rng, kids_only=True)
    obj, mw = rng.choice(W.COUNTABLES)
    n, m = rng.randint(2, 8), rng.randint(1, 6)
    k = rng.randint(1, n + m - 1)
    C = companion(rng, S)
    g = rng.choice([x for x in W.GIVERS if x != S])
    s = [f"{when(rng)}，{S}有{n_(n)}{mw}{obj}",
         f"{g}又給了{pron}{n_(m)}{mw}，{S}數了數，一共有{n_(n + m)}{mw}",
         pick(rng, [f"{pron}把{n_(k)}{mw}分給了{C}", f"{C}沒有{obj}，{S}就分了{n_(k)}{mw}給{C}"]),
         f"現在{S}還有{n_(n + m - k)}{mw}{obj}",
         pick(rng, [f"{C}笑著說謝謝", f"{S}覺得，和朋友分享比自己一個人有更開心", f"{S}和{C}一起開心地玩了起來"])]
    return "".join(sent(x) for x in s)


def st_job(rng):
    S, pron = person(rng, kids_only=True)
    job = rng.choice(list(W.JOBS))
    wp, does, tool = W.JOBS[job]
    d1 = pick(rng, does)
    M = grownup(rng, S)
    T = when(rng)
    intro = [f"{T}，{M}帶{S}去{wp}看{job}工作", f"{T}，{S}在路上遇到一位{job}",
             f"{T}，{S}問{M}：「{job}每天都在做什麼？」"]
    if job != "老師":
        intro.append(f"{T}，學校請來一位{job}和大家說話")
    s = [pick(rng, intro)] + detail(rng, 0.25)
    s.append(pick(rng, [f"{job}的工作是{d1}", f"原來{job}要{d1}", f"{M}說，{job}每天都要{d1}"]))
    s.append(pick(rng, [f"{job}還讓{S}看了{tool}", f"{S}第一次看到{tool}，覺得好神奇", f"{S}看到{job}用{tool}工作",
                        f"{S}在旁邊看了好久", ""]))
    s.append(pick(rng, [f"{S}問：「做這個工作累不累？」{job}笑著說：「累，可是很開心。」",
                        f"{S}問了好多問題，{job}都耐心地回答", f"{S}聽得好認真", f"{S}向{job}說了一聲謝謝", ""]))
    s.append(pick(rng, [f"回家以後，{S}說：「我長大也想當{job}。」", f"{S}知道了，每一種工作都很重要",
                        f"從那天起，{S}看到{job}都會說謝謝", f"那天晚上，{S}畫了一張{job}工作的圖",
                        f"{S}覺得{job}真的好厲害"]))
    return "".join(sent(x) for x in s if x)


def st_season(rng):
    S, pron = person(rng, kids_only=True)
    seasons = list(W.SEASONS)
    i = rng.randrange(4)
    s1, s2 = seasons[i], seasons[(i + 1) % 4]
    w1, n1, a1, _ = W.SEASONS[s1]
    w2, n2, a2, c2 = W.SEASONS[s2]
    C = companion(rng, S)
    s = [pick(rng, [f"{s1}的時候，{pick(rng, w1)}", f"{s1}來了，{pick(rng, w1)}"]),
         pick(rng, [f"{S}最喜歡{pick(rng, a1)}", f"{S}常常和{C}一起{pick(rng, a1)}", f"{S}每個週末都{pick(rng, a1)}"]),
         pick(rng, [f"{S}發現{pick(rng, n1)}", f"{pick(rng, n1)}", ""]),
         pick(rng, [f"慢慢地，{s2}來了，{pick(rng, w2)}", f"過了幾個月，{s2}到了", f"有一天，{S}發現{pick(rng, n2)}，原來{s2}到了"]),
         pick(rng, [f"{grownup(rng, S)}幫{S}拿出了{c2}", f"{S}換上了{c2}", ""]),
         pick(rng, [f"{S}又可以{pick(rng, a2)}了", f"{S}說：「每個季節都有好玩的事。」", f"{S}好期待{s2}可以{pick(rng, a2)}"])]
    return "".join(sent(x) for x in s if x)


def st_chore(rng):
    S, pron = person(rng, kids_only=True)
    c, tool, why = rng.choice(W.CHORES)
    M = grownup(rng, S)
    s = [pick(rng, [f"{when(rng)}，{M}好忙", f"{when(rng)}，{M}生病了，躺在床上休息", f"{when(rng)}，{M}下班回來好累"])]
    s += detail(rng, 0.25)
    s += [pick(rng, [f"{S}說：「我來幫忙{c}！」", f"{S}決定自己{c}", f"{S}想幫{M}{c}"]),
          (f"{pron}拿來{tool}，" if tool else "") + pick(rng, ["一開始有點手忙腳亂", "做得好認真", "一下子就做好了", "慢慢地做"]),
          pick(rng, [f"{S}知道，{why}", f"做完以後，{S}累得滿頭大汗", ""]),
          pick(rng, [f"{M}看到了，誇{S}是好幫手", f"{M}摸摸{S}的頭說：「謝謝你，你長大了。」", f"{M}笑著說：「有你幫忙真好。」"]),
          pick(rng, [f"{S}覺得好驕傲", f"從那天起，{S}每天都幫忙{c}", f"{S}心裡甜甜的"])]
    return "".join(sent(x) for x in s if x)


def st_grow(rng):
    steps = [x.lstrip("~") for x in rng.choice(W.CHAINS2)]
    S, pron = person(rng, kids_only=True)
    s = [pick(rng, [f"{S}在書上讀到一件有趣的事", f"{grownup(rng, S)}告訴{S}一件有趣的事",
                    f"{S}在{rng.choice(['院子', '學校', '鄉下', '外婆家', '公園', '電視上'])}看到一件有趣的事",
                    f"{S}問{grownup(rng, S)}一個問題"]),
         f"{steps[0]}", pick(rng, [f"{steps[1]}", f"接著{steps[1]}"]), f"然後{steps[2]}", f"最後{steps[3]}",
         pick(rng, [f"{S}說：「原來是這樣！」", f"{S}覺得大自然好奇妙", f"{S}把這件事說給同學聽",
                    f"{S}決定明天再去看一看", f"{S}點點頭，又學到了一件事"])]
    return "".join(sent(x) for x in s if x)


MANNER_SCENES = {
    "別人幫忙的時候": "{C}幫{S}撿起了掉在地上的鉛筆", "做錯事的時候": "{S}不小心把{C}的水打翻了",
    "早上見到老師": "{S}走進學校，看到老師站在門口", "想借別人的東西": "{S}想用{C}的彩色筆",
    "別人在說話的時候": "{C}正在講一個故事，{S}好想插話", "進別人房間以前": "{S}想去姊姊的房間拿書",
    "吃飯以前": "飯菜都端上桌了，{S}肚子好餓", "打噴嚏的時候": "{S}的鼻子好癢，想打噴嚏",
    "撿到別人的東西": "{S}在操場上撿到一個水壺", "出門以前": "{S}想去找{C}玩",
    "坐公車的時候": "{S}坐上公車，看到一位老奶奶站著", "玩完玩具以後": "{S}玩完積木，積木散了一地",
    "收到禮物的時候": "{C}送給{S}一份小禮物", "排隊的時候": "大家在排隊買冰淇淋，{S}好想站到前面去",
}


def st_manners(rng):
    S, pron = person(rng, kids_only=True)
    sit, rule = rng.choice(W.MANNERS)
    M = grownup(rng, S)
    C = companion(rng, S)
    scene = MANNER_SCENES.get(sit, "{S}遇到一件事").replace("{S}", S).replace("{C}", C)
    s = [f"{when(rng)}，{scene}"] + detail(rng, 0.2)
    s.append(pick(rng, [f"{S}有點不知道該怎麼做", f"{S}差一點忘了該怎麼做", f"{S}想了一下", ""]))
    s.append(pick(rng, [f"{M}輕聲提醒{S}：「{sit}，{rule}喔。」", f"{S}想起{M}說過，{sit}{rule}",
                        f"{S}記得老師說過，{sit}{rule}"]))
    s.append(pick(rng, [f"{S}點點頭，馬上照著做", f"{S}不好意思地笑了，趕快照著做", f"{S}就照著做了"]))
    s.append(pick(rng, [f"大家都說{S}是有禮貌的好孩子", f"{S}覺得心裡暖暖的", f"從此以後，{S}都記得{sit}{rule}",
                        f"{C}對{S}笑了笑", f"{M}誇{S}好懂事"]))
    return "".join(sent(x) for x in s if x)


STORIES2 = [(st_outing, 20), (st_feel, 16), (st_lost, 10), (st_count, 8), (st_job, 7), (st_season, 6),
            (st_chore, 8), (st_grow, 2), (st_manners, 6)]


# ---------------------------------------------------------------- QA
def qa_world(rng):
    """(q, a) from the world tables (one fact per pair)."""
    r = rng.random()
    if r < 0.14:
        adj = rng.choice(list(W.COMPARE))
        idx, more, less = W.COMPARE[adj]
        x, y = rng.sample(W.THINGS, 2)
        if abs(x[idx] - y[idx]) < 2:
            return None
        big, small = (x, y) if x[idx] > y[idx] else (y, x)
        if rng.random() < 0.5:
            return f"{x[0]}比{y[0]}{more}嗎？", (f"對，{x[0]}比{y[0]}{more}。" if x is big else f"不對，{y[0]}比{x[0]}{more}。")
        return f"{x[0]}和{y[0]}，哪一個比較{more}？", f"{big[0]}比較{more}。"
    if r < 0.26:
        obj, mw = rng.choice(W.COUNTABLES)
        n, m = rng.randint(1, 10), rng.randint(1, 10)
        if rng.random() < 0.5:
            return f"{n_(n)}{mw}{obj}加{n_(m)}{mw}是幾{mw}？", f"是{n_(n + m)}{mw}。"
        n, m = max(n, m), min(n, m)
        if n == m:
            return None
        return f"{n_(n)}{mw}{obj}拿走{n_(m)}{mw}，還剩幾{mw}？", f"還剩{n_(n - m)}{mw}。"
    if r < 0.36:
        job = rng.choice(list(W.JOBS))
        wp, does, tool = W.JOBS[job]
        return pick(rng, [(f"{job}做什麼工作？", f"{job}{pick(rng, does)}。"), (f"{job}在哪裡工作？", f"{job}在{wp}工作。")])
    if r < 0.48:
        f, causes, resps, signs = feeling(rng)
        return pick(rng, [(f"覺得{f}的時候可以怎麼做？", f"可以{rng.choice(resps)}。"),
                          (f"什麼時候會覺得{f}？", f"像是{rng.choice(causes)}的時候。".replace("{pron}", "你"))])
    if r < 0.58:
        food, mw, taste, cat, src = rng.choice(W.FOODS)
        return pick(rng, [(f"{food}吃起來怎麼樣？", f"{food}吃起來{taste}。")] +
                    ([(f"{food}是水果還是蔬菜？", f"{food}是{cat}。")] if cat in ("水果", "蔬菜") else []))
    if r < 0.68:
        cat = rng.choice(list(W.CATEGORIES))
        x, y, z = rng.sample(W.CATEGORIES[cat].split(), 3)
        other = rng.choice([c for c in W.CATEGORIES if c != cat])
        w = rng.choice(W.CATEGORIES[other].split())
        four = [x, y, z, w]
        rng.shuffle(four)
        return pick(rng, [(f"{'、'.join(four)}，哪一個不是{cat}？", f"{w}不是{cat}，它是{other}。"),
                          (f"說出兩種{cat}。", f"{x}和{y}。")])
    if r < 0.76:
        part, use = rng.choice(W.BODY)
        return pick(rng, [(f"我們用什麼{use}？", f"用{part}。"), (f"{part}有什麼用？", f"{part}可以用來{use}。")])
    if r < 0.84:
        s = rng.choice(list(W.SEASONS))
        weather, nature, acts, clothes = W.SEASONS[s]
        return pick(rng, [(f"{s}的天氣怎麼樣？", f"{s}{pick(rng, weather)}。"), (f"{s}要穿什麼？", f"{s}要穿{clothes}。"),
                          (f"{s}可以做什麼？", f"{s}可以{pick(rng, acts)}。")])
    if r < 0.9:
        sit, rule = rng.choice(W.MANNERS)
        return f"{sit}要怎麼做？", f"{rule}。"
    if r < 0.95:
        sit, rule, why = rng.choice(W.ROAD_RULES)
        return pick(rng, [(f"{sit}要怎麼做？", f"{rule}，因為{why}。"), (f"為什麼{sit}{rule}？", f"因為{why}。")])
    a, b = rng.choice(W.HEALTH)
    return f"為什麼要{a}？", f"因為這樣{b}。"


def qa_v1_rules(rng):
    """(q, a) from everyday_lexicon v1 rules that carry a reason."""
    import everyday_lexicon as E
    r = rng.random()
    if r < 0.45:
        c, e, why = rng.choice(E.WORLD)
        if not why:
            return None
        ep = e.replace("*", "")
        return pick(rng, [(f"為什麼{c}{ep}？", f"因為{why}。"), (f"{c}會怎麼樣？", f"{ep}。")])
    if r < 0.75:
        st, resp, _, why = rng.choice(E.NEEDS)
        gen = st[1:] if st.startswith("的") else st
        return pick(rng, [(f"{gen}的時候要怎麼辦？", f"可以{resp}。")] + ([(f"{gen}為什麼要{resp}？", f"因為{why}。")] if why else []))
    a, f, why = rng.choice(E.ANIMAL_FACTS)
    if not why:
        return f"{a}有什麼特別的？", f"{a}{f}。"
    return pick(rng, [(f"為什麼{a}{f}？", f"因為{why}。"), (f"{a}有什麼特別的？", f"{a}{f}。")])


Q_WRAP = ["{q}", "請問{q}", "我想問，{q}", "你知道{q}", "{q}呢", "可以告訴我{q}", "{q}你知道嗎", "老師，{q}"]
PERSONA = re.compile(r"Ryan|Nami|nami|妳|你是|你叫|名字|主人|自己|模型|AI|電腦")


def teacher_paraphrases(root):
    """(q, a) question rewrites of the world-knowledge teacher QA
    (teacher-qa-2026-12-16: food/body/nature/... categories, no persona)."""
    path = Path(root) / "memory" / "nami-lm-corpus" / "teacher-qa-2026-12-16.jsonl"
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        q, a = d.get("q", "").strip(), d.get("a", "").strip()
        if not q or not a or PERSONA.search(q + a) or any(c.isascii() and c.isalpha() for c in q + a):
            continue
        out.append((q.rstrip("?？"), a, d.get("reason", "")))
    return out


def qa_para(rng, base):
    q, a, reason = rng.choice(base)
    wrap = rng.choice(Q_WRAP)
    q2 = wrap.format(q=q)
    if not q2.endswith(("嗎", "呢")):
        q2 += "？"
    if reason and rng.random() < 0.3:
        a = f"{reason}{a}" if not a.startswith(reason) else a
    return q2, a


# ---------------------------------------------------------------- filters + driver
class Gate:
    """Vocab / exam filters shared by every kind."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.v1 = SG.exam_clauses()
        try:
            import exam
            self.exam = exam
        except Exception:
            self.exam = None
        self.stats = dict(oov=0, banned=0, v2=0)

    def ok(self, text, question=None):
        if self.vocab is not None and SG.oov_chars(text, self.vocab):
            self.stats["oov"] += 1
            return False
        clauses = {c.strip() for c in re.split(r"[。？！，「」：]", text) if c.strip()}
        if clauses & self.v1:
            self.stats["banned"] += 1
            return False
        if self.exam is not None:
            for c in ([question] if question else []) + [c for c in clauses if len(c) >= 4]:
                if self.exam.holdout_collides(c) or self.exam.v2_collides(c):
                    self.stats["v2"] += 1
                    return False
        return True


_MASK = None


def mask(text):
    """Names, pronouns and number words masked: rows with the same mask
    differ only in who or how many (char-5-gram near-duplicates)."""
    global _MASK
    if _MASK is None:
        words = set(W.BOYS + W.GIRLS + W.FAMILY_M + W.FAMILY_F + W.COMPANIONS + W.GROUPS + W.GIVERS) | W.ADULTS
        words |= set(W.NUM[1:]) | {"他", "她"}
        _MASK = re.compile("|".join(map(re.escape, sorted(words, key=len, reverse=True))))
    return _MASK.sub("@", text)


def gen_text(kind, n, seed, gate, v1_share, cap=0):
    """n unique rows: kind 'everyday' or 'stories'. v1_share of draws use
    stories_gen.py's own schemas (with its skeleton cap) so the old rules
    stay in the mix."""
    rng = random.Random(f"world-{kind}-{seed}")
    if kind == "everyday":
        funcs = [f for f, w in EVERYDAY2 for _ in range(w)]
        lo, hi = SG.EVERYDAY_LEN
        v1_funcs = [f for f, w in SG.EVERYDAY_SCHEMAS for _ in range(w)]
    else:
        funcs = [f for f, w in STORIES2 for _ in range(w)]
        lo, hi = SG.STORY_LEN
        v1_funcs = [f for f, w in SG.STORY_SCHEMAS for _ in range(w)]
    rows, seen = [], set()
    st = dict(tries=0, dup=0, length=0, none=0, capped=0)
    skel = {}
    v1_cap = 1 if kind == "stories" else 10
    v1_dead = 0
    while len(rows) < n and st["tries"] < n * 30 + 100000:
        st["tries"] += 1
        use_v1 = v1_dead < 20000 and rng.random() < v1_share
        f = rng.choice(v1_funcs if use_v1 else funcs)
        out = f(rng)
        if out is None:
            st["none"] += 1
            continue
        text, src = out if isinstance(out, tuple) else (out, f.__name__)
        text = text.replace("，，", "，").replace("。。", "。")
        if "{" in text or "}" in text:
            raise ValueError(f"unfilled slot in {text!r} ({src})")
        if text in seen:
            st["dup"] += 1
            v1_dead += use_v1
            continue
        seen.add(text)
        if not (lo <= len(text) <= hi):
            st["length"] += 1
            continue
        if cap and not use_v1:
            k = mask(text)
            if skel.get(k, 0) >= cap:
                st["capped"] += 1
                continue
            skel[k] = skel.get(k, 0) + 1
        if use_v1:
            k = SG.skeleton(text)
            if skel.get(k, 0) >= v1_cap:
                v1_dead += 1
                continue
            skel[k] = skel.get(k, 0) + 1
            v1_dead = 0
        if not gate.ok(text):
            continue
        rows.append({"text": text, "src": f"world-v1:{'v1-' if use_v1 else ''}{src}"})
    return rows, st


def gen_qa(n, seed, gate, root):
    rng = random.Random(f"world-qa-{seed}")
    base = teacher_paraphrases(root)
    rows, seen = [], set()
    st = dict(tries=0, dup=0, none=0, teacher_base=len(base))
    while len(rows) < n and st["tries"] < n * 30 + 100000:
        st["tries"] += 1
        r = rng.random()
        if r < 0.15 and base:
            out, src = qa_para(rng, base), "teacher-para"
        elif r < 0.35:
            out, src = qa_v1_rules(rng), "v1-rules"
        else:
            out, src = qa_world(rng), "world"
        if out is None:
            st["none"] += 1
            continue
        q, a = out
        a = a.replace("。。", "。")
        if (q, a) in seen:
            st["dup"] += 1
            continue
        seen.add((q, a))
        if len(q) + len(a) + 2 > SG.WINDOW:
            continue
        if not gate.ok(q + "？" + a, question=q.rstrip("?？")):
            continue
        rows.append({"q": q, "a": a, "src": f"world-v1:qa-{src}"})
    return rows, st


def qa_texts(rows):
    return [f"{r['q'].rstrip('?？')}？{r['a']}" for r in rows]


def report(name, texts, near_dup=True) -> dict[str, Any]:
    chars = sum(map(len, texts))
    rep: dict[str, Any] = dict(name=name, rows=len(texts), chars=chars, avg_len=round(chars / max(len(texts), 1), 1))
    for k in (2, 3, 4):
        rep[f"distinct_{k}"] = round(SG.distinct_ngram_ratio(texts, k), 4)
    if near_dup:
        rep["near_dup_0_8"] = round(SG.near_dup_rate(texts, 0.8), 4)
        rep["near_dup_0_6"] = round(SG.near_dup_rate(texts, 0.6, bands=16), 4)
    starts = {}
    for t in texts:
        starts[t[:4]] = starts.get(t[:4], 0) + 1
    top = sorted(starts.items(), key=lambda kv: -kv[1])[:3]
    rep["top_openers"] = [(k, round(v / max(len(texts), 1), 3)) for k, v in top]
    return rep


def cap_of(a, kind):
    return a.cap_everyday if kind == "everyday" else a.cap_stories


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--everyday", type=int, default=200000)
    ap.add_argument("--stories", type=int, default=100000)
    ap.add_argument("--qa", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--vocab", default=str(SG.DEFAULT_VOCAB))
    ap.add_argument("--root", default="D:/Nami", help="memory root for teacher-qa (read only)")
    ap.add_argument("--v1-share", type=float, default=0.25, help="share of draws from stories_gen v1 schemas")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default="big-2026-12-20")
    ap.add_argument("--cap-everyday", type=int, default=3, help="max new-schema rows per name/number mask")
    ap.add_argument("--cap-stories", type=int, default=0)
    ap.add_argument("--kinds", default="everyday,stories,qa")
    ap.add_argument("--scan", default="", help="comma list of sizes: diversity report per kind only")
    ap.add_argument("--no-near-dup", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    vocab = SG.load_vocab(a.vocab)
    if vocab is None:
        print(f"warning: vocab {a.vocab} missing, no OOV filter")
    gate = Gate(vocab)
    if a.scan:
        for size in [int(s) for s in a.scan.split(",")]:
            for kind in [k for k in ("everyday", "stories") if k in a.kinds]:
                rows, st = gen_text(kind, size, a.seed, gate, a.v1_share, cap_of(a, kind))
                rep = report(f"{kind}@{size}", [r["text"] for r in rows], not a.no_near_dup)
                rep.update(short=size - len(rows), **st, gate=dict(gate.stats))
                print(json.dumps(rep, ensure_ascii=False), flush=True)
            if "qa" not in a.kinds:
                continue
            rows, st = gen_qa(size, a.seed, gate, a.root)
            rep = report(f"qa@{size}", qa_texts(rows), not a.no_near_dup)
            rep.update(short=size - len(rows), **st, gate=dict(gate.stats))
            print(json.dumps(rep, ensure_ascii=False), flush=True)
        return
    out = {}
    for kind, n in (("everyday", a.everyday), ("stories", a.stories)):
        rows, st = gen_text(kind, n, a.seed, gate, a.v1_share, cap_of(a, kind))
        out[kind] = rows
        rep = report(kind, [r["text"] for r in rows], not a.no_near_dup)
        rep.update(**st, gate=dict(gate.stats))
        print(json.dumps(rep, ensure_ascii=False), flush=True)
    rows, st = gen_qa(a.qa, a.seed, gate, a.root)
    out["qa"] = rows
    rep = report("qa", qa_texts(rows), not a.no_near_dup)
    rep.update(**st, gate=dict(gate.stats))
    print(json.dumps(rep, ensure_ascii=False), flush=True)
    if a.out_dir:
        d = Path(a.out_dir)
        for kind, rows in out.items():
            SG.write_jsonl(d / f"world-{kind}-{a.tag}.jsonl", rows)
        tr = SG.trainer_rows(out["stories"], out["everyday"], a.seed)
        tr += [dict(r) for r in out["qa"]]
        random.Random(a.seed + 7).shuffle(tr)
        SG.write_jsonl(d / f"stage0-train-{a.tag}.jsonl", tr)
        toks = sum(min(len(r.get("text") or (r["q"] + "？" + r["a"])) + 1, SG.WINDOW) for r in tr)
        print(json.dumps(dict(trainer_rows=len(tr), trainer_tokens_max=toks), ensure_ascii=False))
        rng = random.Random(a.seed + 1)
        lines = []
        for kind, rows in out.items():
            for r in rng.sample(rows, min(15, len(rows))):
                lines.append(f"[{kind}:{r['src'].split(':')[1]}] " + (r.get("text") or f"{r['q']} → {r['a']}"))
        (d / f"sample-{a.tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
