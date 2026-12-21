#!/usr/bin/env python3
"""Generate everyday Traditional Chinese sentences for pretraining nami-lm.

Templates with slot lists (people, places, foods, drinks, times, weather,
feelings, actions, the ocean, curiosity and learning) and connectives
(因為…所以…, 雖然…但是…, 如果…就…, 先…然後…, 一邊…一邊…, 不但…而且…,
只要…就…), plus questions with matching answers on the same line. Slots that
must agree are drawn as pairs (a place with something you do there, a cause
with its effect), so the sentences stay sensible.

    python gen_sentences.py                     # 50k lines -> data/gen_sentences.txt
    python gen_sentences.py --n 20000 --seed 7 --out data/x.txt

Deterministic for a given --seed. No line contains an exam or held-out
question (exam.py) as one of its clauses, so the exam stays a test of
generalisation. Output is not in git (regenerate it from the seed).
"""
import argparse
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent

# ---------------------------------------------------------------- slot lists
PEOPLE = ["我", "你", "他", "她", "我們", "他們", "媽媽", "爸爸", "哥哥", "姊姊",
          "弟弟", "妹妹", "奶奶", "爺爺", "老師", "同學", "朋友", "鄰居", "小明",
          "小美", "阿姨", "叔叔", "表姊", "小華", "阿傑", "小玲"]
NAMED = [p for p in PEOPLE if p not in ("我", "你", "他", "她", "我們", "他們")]

PAST = ["昨天", "昨天晚上", "前天", "上個星期", "上個週末", "去年夏天", "剛才",
        "今天早上", "上個月", "前幾天"]
FUTURE = ["明天", "明天早上", "明天下午", "後天", "下個星期", "這個週末", "下個月",
          "等一下", "晚一點", "放假的時候", "明年春天"]
# whole days only: safe next to a meal or a clock time
PAST_DAY = ["昨天", "前天", "上星期天", "上個週末", "前幾天"]
NEXT_DAY = ["明天", "後天", "這個週末", "下星期一"]
HABIT = ["每天", "常常", "每個週末", "每天早上", "每天晚上", "有空的時候", "偶爾",
         "下班以後", "放學以後", "每個星期三"]

# place -> things you do there
PLACE_ACTS = {
    "公園": ["散步", "跑步", "野餐", "放風箏", "騎腳踏車", "看花"],
    "學校": ["上課", "打球", "找老師", "參加社團"],
    "圖書館": ["看書", "借書", "寫報告", "查資料", "安靜地讀書"],
    "超市": ["買菜", "買水果", "買牛奶", "買麵包"],
    "市場": ["買魚", "買青菜", "買水果", "逛逛"],
    "海邊": ["看海", "撿貝殼", "看夕陽", "散步", "玩水", "聽海浪的聲音"],
    "山上": ["爬山", "看雲", "看日出", "呼吸新鮮空氣"],
    "河邊": ["散步", "釣魚", "騎腳踏車", "看鴨子"],
    "車站": ["等朋友", "搭火車", "買車票"],
    "餐廳": ["吃飯", "慶祝生日", "跟家人聚餐"],
    "咖啡店": ["喝咖啡", "看書", "跟朋友聊天", "寫日記"],
    "書店": ["買書", "找字典", "看新書"],
    "夜市": ["吃小吃", "逛街", "買衣服"],
    "博物館": ["看展覽", "認識歷史", "看恐龍化石"],
    "動物園": ["看大象", "看猴子", "看企鵝"],
    "水族館": ["看鯨鯊", "看水母", "看海龜", "認識海裡的生物"],
    "港口": ["看船", "看漁夫回來", "吹海風"],
    "沙灘": ["堆沙堡", "曬太陽", "撿貝殼", "看潮水"],
    "游泳池": ["游泳", "練習換氣"],
    "醫院": ["看醫生", "探望奶奶", "拿藥"],
}
FOODS = ["牛肉麵", "炒飯", "水餃", "便當", "蛋餅", "三明治", "湯圓", "稀飯", "火鍋",
         "滷肉飯", "小籠包", "蘿蔔糕", "蛋糕", "餅乾", "豆花", "烤地瓜", "番茄炒蛋",
         "蔥油餅", "鍋貼", "陽春麵", "飯糰", "壽司", "披薩", "玉米濃湯"]
FRUITS = ["蘋果", "香蕉", "西瓜", "芒果", "葡萄", "橘子", "草莓", "鳳梨", "芭樂", "木瓜"]
DRINKS = ["熱茶", "綠茶", "咖啡", "牛奶", "豆漿", "果汁", "熱可可", "檸檬水", "溫水", "奶茶"]
MEALS = ["早餐", "午餐", "晚餐", "點心", "宵夜"]
TASTES = {"甜": ["蛋糕", "豆花", "湯圓", "芒果", "西瓜", "草莓"],
          "鹹": ["滷肉飯", "蘿蔔糕", "鍋貼", "蔥油餅"],
          "香": ["烤地瓜", "蔥油餅", "咖啡", "小籠包"],
          "清淡": ["稀飯", "陽春麵", "豆漿"],
          "熱騰騰": ["牛肉麵", "火鍋", "玉米濃湯", "水餃"]}

FEELINGS = {  # feeling -> reasons
    "開心": ["收到朋友的信", "考試考得很好", "週末可以去海邊", "吃到喜歡的蛋糕",
             "學會了一件新的事", "看到彩虹", "見到好久不見的朋友"],
    "難過": ["小狗生病了", "好朋友搬家了", "比賽輸了", "把喜歡的杯子打破了"],
    "緊張": ["明天要考試", "要上台報告", "第一次自己搭火車", "要去面試"],
    "累": ["走了很多路", "爬了一整天的山", "工作到很晚", "搬了很多箱子"],
    "興奮": ["明天要去旅行", "要去水族館看鯨鯊", "收到新的書", "第一次看到海豚"],
    "放心": ["家人平安到家了", "問題終於解決了", "考試準備好了"],
    "感動": ["朋友記得自己的生日", "看到很美的日出", "收到一張手寫卡片"],
    "無聊": ["一直下雨不能出門", "等公車等了很久"],
    "害怕": ["外面在打雷", "晚上停電了", "看到很大的蜘蛛"],
    "好奇": ["想知道潮汐為什麼會漲退", "想知道鯨魚怎麼睡覺", "想知道雲是怎麼來的",
             "想知道星星有多遠", "想知道海水為什麼是鹹的"],
    "平靜": ["坐在海邊聽浪聲", "下雨天在家看書", "早上慢慢喝一杯茶"],
}

# cause -> effects (subject goes before the effect)
CAUSES = {
    "下雨了": ["帶了雨傘", "待在家裡看書", "改天再去公園", "搭公車去上班"],
    "下大雨": ["沒有出門", "把衣服收進來", "穿了雨鞋"],
    "天氣很冷": ["多穿了一件外套", "喝了一杯熱可可", "早一點回家"],
    "天氣很熱": ["多喝了很多水", "去游泳", "開了電風扇", "吃了一碗剉冰"],
    "颳大風": ["把窗戶關好", "沒有去海邊", "把雨傘收起來"],
    "起霧了": ["開車開得很慢", "晚一點才出門"],
    "天氣很好": ["去公園散步", "把棉被拿出去曬", "去海邊看夕陽"],
    "肚子餓了": ["先吃了一個麵包", "去買便當", "煮了一碗麵"],
    "太累了": ["很早就睡了", "坐下來休息一下", "請朋友幫忙"],
    "路上塞車": ["遲到了", "改搭捷運", "提早出門"],
    "今天放假": ["睡到很晚", "去看電影", "跟家人去郊遊"],
    "練習了很久": ["進步了很多", "終於學會了游泳", "考試考得很好"],
    "手機沒電了": ["先去充電", "借朋友的手機打電話"],
    "明天要考試": ["今天晚上很早就讀書", "把筆記再看一次"],
    "潮水退了": ["在沙灘上撿到很多貝殼", "看到很多小螃蟹"],
    "月亮很圓": ["晚上去海邊看潮水", "在陽台上賞月"],
    "實驗失敗了": ["把步驟寫下來重新試一次", "一次只改一個地方再試"],
}
# 雖然 X，但是 S 還是 Y
DESPITE = {
    "下雨了": ["去跑步", "準時到學校", "出門買菜"],
    "很累": ["把工作做完", "陪妹妹玩", "去運動"],
    "很冷": ["去海邊散步", "早起出門"],
    "題目很難": ["想再試一次", "慢慢把它做完"],
    "失敗了很多次": ["沒有放棄", "每次都學到一點新東西"],
    "路很遠": ["走路過去", "騎腳踏車去"],
    "很忙": ["抽空打電話回家", "每天寫日記"],
}
# 如果 cond，S 就 plan
IF_THEN = {
    "明天天氣好": ["去海邊", "去爬山", "去公園野餐"],
    "明天下雨": ["在家看書", "改天再去", "去圖書館"],
    "有空": ["去看奶奶", "一起去看電影", "幫你整理房間"],
    "你累了": ["先休息一下", "早點睡"],
    "有問題": ["先查一查", "問老師", "做個小實驗試試看"],
    "多練習": ["會越來越好", "會越來越熟練"],
    "測試通過了": ["把它留下來", "再做下一步"],
    "測試沒通過": ["退回去重來", "先找出哪裡錯了"],
}
SEQUENCES = [("洗手", "吃飯"), ("寫功課", "看電視"), ("刷牙", "睡覺"),
             ("看地圖", "出發"), ("暖身", "跑步"), ("把菜洗好", "下鍋炒"),
             ("把問題寫下來", "一個一個解決"), ("想清楚", "動手做"),
             ("測試", "提交"), ("讀說明", "開始組裝"), ("買票", "上車"),
             ("把衣服洗好", "拿去曬"), ("做一個小實驗", "看看結果"),
             ("觀察潮水", "記錄時間")]
TOGETHER = ["聽音樂", "哼歌", "看風景", "聊天", "吃點心", "做筆記", "喝茶"]
TOGETHER_MAIN = ["走路", "煮飯", "寫功課", "打掃", "看書", "畫畫", "整理房間", "散步"]
SKILLS = ["唱歌", "畫畫", "游泳", "煮飯", "彈鋼琴", "彈吉他", "說英文", "寫書法",
          "騎腳踏車", "下棋", "折紙", "拍照"]
ROUTINE_CLOCK = {
    "起床": ["六點", "六點半", "七點", "七點半"],
    "吃早餐": ["七點", "七點半", "八點"],
    "出門": ["七點半", "八點", "八點半"],
    "吃午餐": ["十二點", "十二點半", "一點"],
    "回家": ["五點", "五點半", "六點", "六點半"],
    "吃晚餐": ["六點", "六點半", "七點"],
    "洗澡": ["八點", "八點半", "九點"],
    "睡覺": ["十點", "十點半", "十一點"],
}
OBJECTS = ["書", "雨傘", "鉛筆", "筆記本", "杯子", "帽子", "外套", "鑰匙", "背包",
           "手套", "地圖", "相機", "水壺"]
COLORS = ["紅色", "藍色", "綠色", "黃色", "白色", "黑色", "粉紅色", "淺藍色"]

# ocean, water and curiosity
SEA_ANIMALS = {
    "鯨魚": ["是哺乳動物，要浮上水面呼吸", "會唱很長的歌", "是海裡最大的動物之一"],
    "海豚": ["很聰明，會用聲音跟同伴說話", "常常成群一起游泳", "會跳出水面"],
    "海龜": ["會游很遠的路回到出生的沙灘", "可以活很久"],
    "珊瑚": ["看起來像石頭，其實是活的小動物", "是很多小魚的家"],
    "水母": ["身體大部分是水", "沒有骨頭，會隨著海流漂"],
    "章魚": ["有八隻腳", "會改變身體的顏色"],
    "螃蟹": ["會橫著走路", "喜歡躲在石頭下面"],
    "海星": ["斷了一隻腳還能再長出來", "常常貼在礁石上"],
    "小丑魚": ["住在海葵裡面", "身上有白色的條紋"],
}
OCEAN_FACTS = [
    "潮汐會漲會退，是因為月亮在拉著海水",
    "月亮和太陽一起拉的時候，潮水會特別大",
    "海水是鹹的，因為河流把陸地上的鹽帶進了海裡",
    "太陽把海水曬成水蒸氣，水蒸氣變成雲，雲再下成雨",
    "雨水流進河裡，最後又回到大海",
    "水可以是冰，可以是水，也可以是雲",
    "地球表面大約七成是海洋",
    "深海很暗，有些魚會自己發光",
    "海浪是風吹過海面造成的",
    "一天裡通常有兩次漲潮和兩次退潮",
    "雲是很多很小的水滴聚在一起",
    "海水會吸收熱，所以海邊的天氣比較溫和",
]
WAVES = ["很大", "很小", "很溫柔", "一波一波的", "很急", "很平靜"]
SKY = ["雲很多", "雲很少", "天空很藍", "天空灰灰的", "有一點起霧"]
CURIOUS = ["潮汐", "雲", "鯨魚", "星星", "下雨", "海浪", "珊瑚", "月亮", "彩虹", "水的循環"]
TRY = ["做一個小實驗", "換一個方法", "先寫測試", "把問題拆小一點", "一次只改一件事",
       "把結果記下來", "問問看別人", "查一下資料"]
LEARN_HOW = ["一次只改一件事", "先測試再提交", "做錯了就把教訓寫下來", "每天學一點點",
             "不懂就說不知道，再去查", "多問為什麼"]


def pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def pick_kv(rng, d):
    k = pick(rng, list(d))
    return k, pick(rng, d[k])


# ------------------------------------------------------------------ templates
def t_place(rng):
    p = pick(rng, PEOPLE)
    place, act = pick_kv(rng, PLACE_ACTS)
    form = rng.randrange(6)
    if form == 0:
        return f"{p}{pick(rng, FUTURE)}要去{place}{act}。"
    if form == 1:
        return f"{p}{pick(rng, PAST)}去{place}{act}了。"
    if form == 2:
        return f"{p}{pick(rng, HABIT)}去{place}{act}。"
    if form == 3:
        return f"{p}想去{place}{act}。"
    if form == 4:
        return f"{pick(rng, FUTURE)}你要去哪裡？我要去{place}{act}。"
    q = pick(rng, NAMED)
    return f"{q}在{place}做什麼？{q}在{place}{act}。"


def t_food(rng):
    p = pick(rng, PEOPLE)
    form = rng.randrange(8)
    if form == 0:
        return f"{p}{pick(rng, PAST_DAY)}{pick(rng, MEALS)}吃了{pick(rng, FOODS)}。"
    if form == 1:
        return f"{p}最喜歡吃{pick(rng, FOODS)}，也喜歡吃{pick(rng, FRUITS)}。"
    if form == 2:
        taste, food = pick_kv(rng, TASTES)
        return f"這家店的{food}很{taste}。"
    if form == 3:
        return f"你{pick(rng, MEALS)}想吃什麼？我想吃{pick(rng, FOODS)}。"
    if form == 4:
        a, b = rng.sample(DRINKS, 2)
        return f"你要喝{a}還是{b}？我要喝{pick(rng, [a, b])}。"
    if form == 5:
        return f"{p}{pick(rng, HABIT)}喝一杯{pick(rng, DRINKS)}。"
    if form == 6:
        return f"{pick(rng, FRUITS)}要洗乾淨再吃。"
    return f"{p}{pick(rng, FUTURE)}想煮{pick(rng, FOODS)}給家人吃。"


def t_cause(rng):
    p = pick(rng, PEOPLE)
    form = rng.randrange(4)
    if form == 0:
        c, e = pick_kv(rng, CAUSES)
        return f"因為{c}，所以{p}{e}。"
    if form == 1:
        c, e = pick_kv(rng, DESPITE)
        return f"雖然{c}，但是{p}還是{e}。"
    if form == 2:
        c, e = pick_kv(rng, IF_THEN)
        return f"如果{c}，{p}就{e}。"
    c, e = pick_kv(rng, CAUSES)
    return f"{p}{e}，因為{c}。"


def t_feel(rng):
    p = pick(rng, PEOPLE)
    feel, why = pick_kv(rng, FEELINGS)
    form = rng.randrange(5)
    if form == 0:
        return f"{p}今天很{feel}，因為{why}。"
    if form == 1:
        return f"因為{why}，所以{p}覺得很{feel}。"
    if form == 2:
        return f"{p}為什麼很{feel}？因為{why}。"
    if form == 3:
        return f"{p}覺得有一點{feel}。"
    return f"{p}{pick(rng, PAST)}很{feel}，因為{why}。"


def t_time(rng):
    p = pick(rng, PEOPLE)
    routine, clock = pick_kv(rng, ROUTINE_CLOCK)
    form = rng.randrange(4)
    if form == 0:
        return f"{p}每天{clock}{routine}。"
    if form == 1:
        return f"{p}幾點{routine}？{p}{clock}{routine}。"
    if form == 2:
        return f"{p}{pick(rng, PAST_DAY)}{clock}才{routine}。"
    return f"{p}{pick(rng, NEXT_DAY)}要{clock}{routine}。"


def t_connect(rng):
    p = pick(rng, PEOPLE)
    form = rng.randrange(5)
    if form == 0:
        a, b = pick(rng, SEQUENCES)
        return f"{p}先{a}，然後{b}。"
    if form == 1:
        a, b = pick(rng, SEQUENCES)
        return f"{a}以後，{p}才{b}。"
    if form == 2:
        return f"{p}一邊{pick(rng, TOGETHER_MAIN)}，一邊{pick(rng, TOGETHER)}。"
    if form == 3:
        a, b = rng.sample(SKILLS, 2)
        return f"{p}不但會{a}，而且會{b}。"
    c = pick(rng, ["多練習", "有空", "有問題"])
    return f"只要{c}，{p}就{pick(rng, IF_THEN[c])}。"


def t_qa(rng):
    p = pick(rng, NAMED)
    form = rng.randrange(6)
    if form == 0:
        place, _ = pick_kv(rng, PLACE_ACTS)
        return f"{p}在哪裡？{p}在{place}。"
    if form == 1:
        return f"{p}什麼時候回來？{p}{pick(rng, FUTURE)}回來。"
    if form == 2:
        o = pick(rng, OBJECTS)
        return f"這是誰的{o}？這是{p}的{o}。"
    if form == 3:
        s = pick(rng, SKILLS)
        return f"{p}會{s}嗎？{pick(rng, ['會，', '會一點點，', '還不太會，'])}{p}正在學{s}。"
    if form == 4:
        o = pick(rng, OBJECTS)
        return f"{p}的{o}是什麼顏色？是{pick(rng, COLORS)}的。"
    return f"{p}{pick(rng, PAST)}去了哪裡？{p}去了{pick(rng, list(PLACE_ACTS))}。"


def t_ocean(rng):
    p = pick(rng, PEOPLE)
    form = rng.randrange(8)
    if form == 0:
        a, fact = pick_kv(rng, SEA_ANIMALS)
        return f"{a}{fact}。"
    if form == 1:
        a, fact = pick_kv(rng, SEA_ANIMALS)
        return f"{p}{pick(rng, PAST)}在水族館看到了{a}，才知道{a}{fact}。"
    if form == 2:
        return f"{pick(rng, OCEAN_FACTS)}。"
    if form == 3:
        return f"{pick(rng, PAST + FUTURE)}的海浪{pick(rng, WAVES)}。"
    if form == 4:
        return f"{p}站在沙灘上看潮水，{pick(rng, SKY)}。"
    if form == 5:
        a, fact = pick_kv(rng, SEA_ANIMALS)
        return f"你知道{a}嗎？知道，{a}{fact}。"
    if form == 6:
        return "為什麼會有潮汐？因為月亮在拉著海水。"
    return f"雲是從哪裡來的？{pick(rng, ['海水被太陽曬成水蒸氣，水蒸氣變成了雲', '水蒸氣在天上冷下來，變成很多小水滴'])}。"


def t_curious(rng):
    p = pick(rng, PEOPLE)
    form = rng.randrange(6)
    if form == 0:
        return f"{p}對{pick(rng, CURIOUS)}很好奇。"
    if form == 1:
        return f"{p}不知道答案，所以想{pick(rng, TRY)}試試看。"
    if form == 2:
        a, b = rng.sample(TRY, 2)
        return f"做實驗的時候，{p}先{a}，再{b}。"
    if form == 3:
        return f"{p}學東西的方法是{pick(rng, LEARN_HOW)}。"
    if form == 4:
        return f"先測試再提交，因為{pick(rng, ['這樣比較不會出錯', '錯了也容易退回去', '才知道是哪裡變好了'])}。"
    return f"{p}覺得{pick(rng, CURIOUS)}很有趣，想多學一點。"


TEMPLATES = [(t_place, 16), (t_food, 12), (t_cause, 14), (t_feel, 10), (t_time, 8),
             (t_connect, 10), (t_qa, 10), (t_ocean, 10), (t_curious, 8)]


def exam_questions() -> set[str]:
    sys.path.insert(0, str(HERE))
    import exam
    return {exam._norm(q) for q, _, _ in exam.items()}


def generate(n: int, seed: int, banned: set[str]) -> tuple[list[str], int]:
    rng = random.Random(seed)
    funcs = [f for f, w in TEMPLATES for _ in range(w)]
    seen, out, rejected = set(), [], 0
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        line = pick(rng, funcs)(rng)
        if line in seen:
            continue
        seen.add(line)
        clauses = {c.strip() for c in re.split(r"[。？！，]", line) if c.strip()}
        if clauses & banned:
            rejected += 1
            continue
        out.append(line)
    return out, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", default=str(HERE / "data" / "gen_sentences.txt"))
    ap.add_argument("--samples", type=int, default=20)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    banned = exam_questions()
    lines, rejected = generate(a.n, a.seed, banned)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    chars = sorted({ch for ln in lines for ch in ln})
    print(f"wrote {len(lines)} unique lines to {a.out} "
          f"({rejected} rejected for matching an exam question; "
          f"{len(chars)} distinct characters; "
          f"avg {sum(map(len, lines)) / max(len(lines), 1):.1f} chars/line)")
    for ln in random.Random(a.seed + 1).sample(lines, min(a.samples, len(lines))):
        print("  " + ln)


if __name__ == "__main__":
    main()
