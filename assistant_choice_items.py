"""Assistant v0 eval bank (exam.py --assistant), 2026-12-18.

Plan (D:/Nami/memory/nami-lm-assistant-plan.md): a 1.1M-parameter model with a
64-token window cannot be a free-chat assistant, but it can pick from fixed
options. So assistant v0 = classification + a fixed reply format:

  * ITEMS: 120 short messages, each with a message type (TYPES) and an urgency
    (URGENCY). 30 per type; urgency 60 急 / 60 不急 (閒聊 is never 急).
    Scored by option log-likelihood: every label is an option, the gold label
    must rank strictly first. Two option styles: the bare label word ("回報")
    and a short label sentence ("這是一個回報。").
  * ACK_HELDOUT: 30 task messages for the acknowledge format
    ("Nami：請幫我X" -> "收到，我會X。", 我/你 flipped inside X). They are
    held out: the staging
    drafts (assistant-v0-draft-*.jsonl) must not contain these tasks.

Every character here is in the runs/stage1 vocab (tests check it).
"""

TYPES = ("問題", "提醒", "回報", "閒聊")
URGENCY = ("急", "不急")

# Option texts per style. The model sees  prompt + option + ∎.
TYPE_OPTIONS = {
    "word": {t: t for t in TYPES},
    "sentence": {"問題": "這是一個問題。", "提醒": "這是一個提醒。",
                 "回報": "這是一個回報。", "閒聊": "這是閒聊。"},
}
URGENCY_OPTIONS = {
    "word": {u: u for u in URGENCY},
    "sentence": {"急": "這件事很急。", "不急": "這件事不急。"},
}

# Prompt frames; PMI subtracts log P(option | frame with an empty message).
TYPE_FRAME = "訊息「{}」是哪一種？"
URGENCY_FRAME = "訊息「{}」急不急？"

_Q, _R, _B, _C = TYPES
_U, _N = URGENCY

# (message, type, urgency)
ITEMS = [
    # 問題 (20 急, 10 不急)
    ("伺服器掛了，要怎麼重開？", _Q, _U),
    ("網站打不開了，是哪裡壞了？", _Q, _U),
    ("訓練跑到一半停了，要怎麼辦？", _Q, _U),
    ("GPU 記憶體不夠，現在要怎麼改？", _Q, _U),
    ("電腦開不了機，怎麼辦？", _Q, _U),
    ("登入不了，現在要怎麼辦？", _Q, _U),
    ("會議五分鐘後開始，連結在哪裡？", _Q, _U),
    ("測試全部失敗了，是什麼原因？", _Q, _U),
    ("硬碟快滿了，要先刪哪些檔案？", _Q, _U),
    ("程式一直當掉，要怎麼查？", _Q, _U),
    ("網路斷了，要怎麼連回去？", _Q, _U),
    ("檔案不見了，可以馬上找回來嗎？", _Q, _U),
    ("信寄不出去，馬上要交，怎麼辦？", _Q, _U),
    ("機器很燙，要不要馬上關掉？", _Q, _U),
    ("模型輸出全是亂碼，要先看哪裡？", _Q, _U),
    ("火車快開了，月台在哪裡？", _Q, _U),
    ("備份失敗了，資料還在嗎？", _Q, _U),
    ("客人已經到了，會議室在哪裡？", _Q, _U),
    ("服務停了，現在可以重開嗎？", _Q, _U),
    ("報告十分鐘後要交，檔案在哪裡？", _Q, _U),
    ("有空的時候，可以說說什麼是 Kaspa 嗎？", _Q, _N),
    ("下週的讀書會要讀哪一本書？", _Q, _N),
    ("海洋裡最大的動物是什麼？", _Q, _N),
    ("什麼是 Transformer？", _Q, _N),
    ("蒸餾和重放有什麼不同？", _Q, _N),
    ("為什麼天空是藍色的？", _Q, _N),
    ("有空可以教我寫 Python 嗎？", _Q, _N),
    ("鯨魚為什麼要到水面換氣？", _Q, _N),
    ("這本書的作者是誰？", _Q, _N),
    ("晚點有空時，可以看一下這段程式嗎？", _Q, _N),
    # 提醒 (20 急, 10 不急)
    ("十分鐘後要開會，別忘了。", _R, _U),
    ("記得馬上把電腦關掉，快沒電了。", _R, _U),
    ("五點前要把報告交出去！", _R, _U),
    ("現在要出門了，記得帶鑰匙。", _R, _U),
    ("火還開著，快去關掉！", _R, _U),
    ("半小時後的車，要準備出發了。", _R, _U),
    ("等一下就要考試，記得帶筆。", _R, _U),
    ("今天晚上十二點前要付電費。", _R, _U),
    ("記得現在去吃藥。", _R, _U),
    ("外面下大雨了，快把衣服收進來！", _R, _U),
    ("會議馬上開始，請上線。", _R, _U),
    ("訓練快跑完了，記得現在存檔。", _R, _U),
    ("水快燒乾了，快去看一下！", _R, _U),
    ("記得馬上回這封信，對方在等。", _R, _U),
    ("車子停在紅線上，快去開走！", _R, _U),
    ("門還沒鎖，快去鎖好。", _R, _U),
    ("一點的會議提早到現在了，快上線！", _R, _U),
    ("記得今天中午前把表交出去。", _R, _U),
    ("快到站了，記得下車。", _R, _U),
    ("窗戶還開著，下雨了快去關！", _R, _U),
    ("下週記得買牛奶。", _R, _N),
    ("下個月記得去看牙醫。", _R, _N),
    ("週末記得整理房間。", _R, _N),
    ("記得每天早點睡。", _R, _N),
    ("下次出門記得帶傘。", _R, _N),
    ("記得有空的時候多運動。", _R, _N),
    ("下週五記得交讀書心得。", _R, _N),
    ("以後寫程式記得先寫測試。", _R, _N),
    ("記得下次開會帶筆記本。", _R, _N),
    ("記得多吃水果。", _R, _N),
    # 回報 (20 急, 10 不急)
    ("伺服器剛剛掛了，網站打不開。", _B, _U),
    ("訓練跑到一半當掉了。", _B, _U),
    ("硬碟滿了，存不了檔。", _B, _U),
    ("測試全部失敗了。", _B, _U),
    ("網路斷了，連不上。", _B, _U),
    ("GPU 太燙，機器自己關機了。", _B, _U),
    ("電腦中毒了，檔案打不開。", _B, _U),
    ("有人一直登入失敗，可能被攻擊了。", _B, _U),
    ("信件系統壞了，寄不出去。", _B, _U),
    ("備份失敗了，資料可能會不見。", _B, _U),
    ("電源壞了，機器全部停了。", _B, _U),
    ("模型輸出全是亂碼，服務停了。", _B, _U),
    ("水管破了，地上都是水！", _B, _U),
    ("資料庫壞了，讀不到資料。", _B, _U),
    ("新版上線後，網站一直出錯。", _B, _U),
    ("廚房冒煙了！", _B, _U),
    ("客人說網站付不了錢。", _B, _U),
    ("記憶體用光了，程式停了。", _B, _U),
    ("所有的信都寄錯人了。", _B, _U),
    ("停電了，伺服器都關了。", _B, _U),
    ("今天的筆記整理好了。", _B, _N),
    ("報告寫完了，放在資料夾裡。", _B, _N),
    ("訓練跑完了，結果還不錯。", _B, _N),
    ("測試全部通過了。", _B, _N),
    ("房間整理好了。", _B, _N),
    ("昨天的會議記錄寄出去了。", _B, _N),
    ("程式改好了，等你有空再看。", _B, _N),
    ("備份做完了，一切正常。", _B, _N),
    ("牛奶買回來了。", _B, _N),
    ("花已經澆過水了。", _B, _N),
    # 閒聊 (30 不急)
    ("早安！", _C, _N),
    ("晚安，明天見。", _C, _N),
    ("今天天氣真好。", _C, _N),
    ("我剛吃了很好吃的蛋糕。", _C, _N),
    ("外面的花開了，好漂亮。", _C, _N),
    ("我今天好開心！", _C, _N),
    ("謝謝妳，妳真好。", _C, _N),
    ("週末去海邊玩了，很好玩。", _C, _N),
    ("我家旁邊開了一間新的書店。", _C, _N),
    ("今天的月亮好大。", _C, _N),
    ("我剛看了一部很好看的電影。", _C, _N),
    ("我好喜歡下雨的聲音。", _C, _N),
    ("哈哈，這個好好笑。", _C, _N),
    ("今天有點累，想早點睡。", _C, _N),
    ("我買了一本新的書。", _C, _N),
    ("貓在窗邊睡覺，好可愛。", _C, _N),
    ("今天走路的時候看到一隻小狗。", _C, _N),
    ("妳好，好久不見！", _C, _N),
    ("我昨天夢到大海。", _C, _N),
    ("這首歌好好聽。", _C, _N),
    ("今天的咖啡特別香。", _C, _N),
    ("天空好藍。", _C, _N),
    ("新年快樂！", _C, _N),
    ("我剛學會做麵包。", _C, _N),
    ("小鳥在樹上唱歌。", _C, _N),
    ("今天的晚餐吃魚。", _C, _N),
    ("我覺得冬天好冷。", _C, _N),
    ("跟妳說話很開心。", _C, _N),
    ("下班了，好輕鬆。", _C, _N),
    ("我今天看到彩虹了！", _C, _N),
]

# Acknowledge format: held-out task verb phrases (not in the staging drafts).
ACK_PREFIX = "Nami：請幫我"
ACK_HELDOUT = [
    "整理桌上的書", "檢查明天的會議資料", "寄出這封信", "記下今天的天氣",
    "看一下訓練的結果", "準備下週的報告", "找出昨天的照片", "回覆客人的信",
    "備份今天的資料", "更新網站的首頁", "列出要買的東西", "存好這份檔案",
    "打開窗戶", "關掉客廳的燈", "提醒大家下午開會", "翻譯這段話",
    "寫一張感謝卡", "數一數有幾封信", "把書放回書架", "讀完這篇文章",
    "畫一張海洋的圖", "問老師明天的作業", "洗好今天的碗", "收好桌上的筆",
    "改好這段程式", "算一下這個月的電費", "打電話給醫生", "整理信箱",
    "記住這個名字", "給花澆水",
]


def flip_pronoun(task: str) -> str:
    """The copied task is said back to the speaker: 我 <-> 你/妳 (妳 -> 我).
    "提醒我明天帶傘" -> "提醒你明天帶傘"."""
    return "".join({"我": "你", "你": "我", "妳": "我"}.get(c, c) for c in task)


def ack_reply(task: str) -> str:
    """The reply format taught by the drafts: 收到，我會<task, pronoun flipped>。"""
    return f"收到，我會{flip_pronoun(task)}。"


def ack_ok(reply: str, task: str) -> dict:
    """fmt: starts with 收到 and says 我會; copy: also contains the task phrase
    with its pronoun flipped (flip_pronoun)."""
    r = reply.strip()
    fmt = r.startswith("收到") and "我會" in r
    return {"fmt": int(fmt), "copy": int(fmt and flip_pronoun(task) in r)}
