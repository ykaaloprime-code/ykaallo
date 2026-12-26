import io, os, re, ast, json, time, zlib, base64, hashlib, asyncio, operator, statistics
from collections import deque
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import aiohttp
from aiohttp import web
from PIL import Image
from yarl import URL
from telethon import TelegramClient, events, functions, utils
from telethon.tl.types import PeerChannel, ChannelParticipantsAdmins
from telethon.sessions import StringSession
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def env(name, default=""):
    return os.environ.get(name, default).strip().strip('"').strip("'")


API_ID = int(env("API_ID"))
API_HASH = env("API_HASH")
SESSION = env("SESSION_STRING")
GROQ_KEY = env("GROQ_API_KEY")
GEMINI_KEY = env("GEMINI_API_KEY")
GROQ_MODEL = env("GROQ_MODEL", "qwen/qwen3.8-27b")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODEL_2 = env("GEMINI_MODEL_2", "gemini-3.1-flash-lite")
HEDGE = float(env("HEDGE_SECONDS", "0.4"))
TIMEOUT = float(env("AI_TIMEOUT", "8"))
READ_TOKENS = int(env("READ_TOKENS", "60"))
ANSWER_TOKENS = int(env("ANSWER_TOKENS", "60"))
READ_PX = int(env("READ_PX", "900"))
ANSWER_ALL = env("ANSWER_ALL", "0") == "1"
TZ = ZoneInfo(env("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = env("EXN_API_KEY")
EXN_PRIV = env("EXN_PRIVATE_KEY")
EXN_ACC = env("EXN_ACCOUNT_ID")
EXN_HOST = env("EXN_HOST", "https://api.exness.com")
TABLE_EVERY = int(env("TABLE_EVERY", "60"))
TABLE_MAX_AGE = max(int(env("TABLE_MAX_AGE", "180")), TABLE_EVERY + 60)
EXNESS = bool(EXN_KEY and EXN_PRIV and EXN_ACC)

SYSTEM = env("SYSTEM_PROMPT") or "Reply with ONLY the final answer, as short as possible."
READ_SYSTEM = "You read images accurately and answer in the exact format asked."
READ_PROMPT = (
    "This image contains a question. If it asks about the HIGH, LOW, OPEN or CLOSE price of a market "
    "instrument for a period, reply with ONLY one line: INSTRUMENT|METRIC|PERIOD, for example "
    "XAUUSD|HIGH|LAST_WEEK. PERIOD is THIS_WEEK, LAST_WEEK, TODAY or YESTERDAY. For any other "
    "question, reply with ONLY the question text. If there is no question, reply: NO_QUESTION.")

http = None       # aiohttp session
client = None     # Telegram client
st = {"routes": [], "groups": [], "mode": "on"}
cfg_msg = None
seen = deque(maxlen=4000)
stats = deque(maxlen=50)
bad_think = set()
errors = {}
background = set()


def spawn(coro):
    task = asyncio.create_task(coro)
    background.add(task)
    task.add_done_callback(background.discard)
    return task


# ================= AI =================

async def post_json(url, headers, body):
    async with http.post(url, headers=headers, json=body,
                         timeout=aiohttp.ClientTimeout(total=TIMEOUT)) as r:
        return r.status, await r.text()


async def groq(system, text, img, tokens):
    content = text
    if img:
        url = f"data:{img[1]};base64,{base64.b64encode(img[0]).decode()}"
        content = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": url}}]
    body = {"model": GROQ_MODEL, "temperature": 0, "max_completion_tokens": tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
    if "groq" not in bad_think:
        body["reasoning_effort"] = "none"
    head = {"Authorization": "Bearer " + GROQ_KEY}
    url = "https://api.groq.com/openai/v1/chat/completions"
    status, raw = await post_json(url, head, body)
    if status == 400 and body.pop("reasoning_effort", None):
        bad_think.add("groq")
        status, raw = await post_json(url, head, body)
    if status != 200:
        raise RuntimeError(f"{status}: {raw[:150]}")
    out = json.loads(raw)["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()


async def gemini(model, system, text, img, tokens):
    parts = [{"text": text}]
    if img:
        parts.append({"inline_data": {"mime_type": img[1], "data": base64.b64encode(img[0]).decode()}})
    gc = {"temperature": 0, "maxOutputTokens": tokens}
    if model not in bad_think:
        gc["thinkingConfig"] = {"thinkingBudget": 0}
    body = {"system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}], "generationConfig": gc}
    head = {"x-goog-api-key": GEMINI_KEY}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    status, raw = await post_json(url, head, body)
    if status == 400 and gc.pop("thinkingConfig", None):
        bad_think.add(model)
        status, raw = await post_json(url, head, body)
    if status != 200:
        raise RuntimeError(f"{status}: {raw[:150]}")
    cand = json.loads(raw)["candidates"][0]
    ps = (cand.get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()


def providers():
    out = []
    if GROQ_KEY:
        out.append(("groq", lambda *a: groq(*a)))
    if GEMINI_KEY:
        for m in (GEMINI_MODEL, GEMINI_MODEL_2):
            if m:
                out.append((m, lambda *a, m=m: gemini(m, *a)))
    return out


async def guarded(name, fn, args):
    try:
        out = await fn(*args)
        if not out:
            errors[name] = "empty answer"
        return name, out
    except asyncio.CancelledError:
        raise
    except Exception as e:
        errors[name] = str(e)[:160] or type(e).__name__
        return name, None


async def ask(system, text, img=None, tokens=ANSWER_TOKENS):
    """Fastest good answer wins. Backups start after HEDGE seconds or on failure."""
    waiting = providers()
    running = set()
    try:
        while waiting or running:
            if waiting:
                name, fn = waiting.pop(0)
                running.add(asyncio.create_task(guarded(name, fn, (system, text, img, tokens))))
            done, running = await asyncio.wait(
                running, timeout=HEDGE if waiting else None, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                name, out = task.result()
                if out:
                    return out, name
        return None, "-"
    finally:
        for task in running:
            task.cancel()


# ================= Instant maths =================

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def solve_math(text):
    s = re.sub(r"(?i)^\s*(what\s+is|what's|calculate|solve)\b", "", text).strip(" ?=\n")
    s = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", "*", s).replace("÷", "/")
    if len(s) > 60 or not re.fullmatch(r"[\d\s.+\-*/()]+", s) or not re.search(r"\d\s*[+\-*/]", s):
        return None

    def walk(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -walk(n.operand)
        raise ValueError

    try:
        v = walk(ast.parse(s, mode="eval").body)
        return str(int(v)) if v == int(v) else f"{v:.6f}".rstrip("0")
    except Exception:
        return None


# ================= Giveaway helpers =================

ONLY_MARKED = env("ONLY_MARKED", "0") == "1"
MARKED = re.compile(r"❓|\bquestion\s*:", re.I)


def solve_forex(text):
    """Pips and profit for XXX/USD questions, calculated without AI."""
    low = text.lower()
    if "pip" not in low or not re.search(r"\b(EUR|GBP|AUD|NZD)\s*/?\s*USD\b", text, re.I):
        return None
    prices = [float(x) for x in re.findall(r"(?<![\d.])\d\.\d{2,5}(?!\.?\d)", text)
              if float(x) >= 0.1]
    if len(prices) != 2:
        return None
    short = bool(re.search(r"\b(short position|sells?|sold|goes short)\b", low))
    move = round((prices[1] - prices[0]) * 10000, 1)
    if not re.search(r"\b(profit|loss)\b", low):
        return f"{abs(move):g} pips"
    lots = re.search(r"(\d+(?:\.\d+)?)\s*(?:standard\s+)?lots?\b", low)
    if not lots or "mini" in low or "micro" in low:
        return None
    money = (-move if short else move) * 10 * float(lots[1])
    sign = "-" if money < 0 else ""
    return f"{abs(move):g} pips, {sign}${abs(money):,.0f}"


# ================= Picture memory and answer bank =================

memory = []          # [fingerprint, question, saved message]
learning = False
learn_lock = asyncio.Lock()
FP_W, FP_H = 320, 128

BANK = [(re.compile(q, re.I), a) for q, a in (
    (r"what does (a |the )?['\"]?pip['\"]? stand for", "Percentage in point"),
    (r"(how many units|size).{0,30}\bstandard lot\b", "100,000 units"),
    (r"(how many units|size).{0,30}\bmini lot\b", "10,000 units"),
    (r"(how many units|size).{0,30}\bmicro lot\b", "1,000 units"),
    (r"what does ['\"]?BE['\"]? (mean|stand for)", "Break even"),
    (r"what does ['\"]?SL['\"]? (mean|stand for)", "Stop loss"),
    (r"what does ['\"]?TP['\"]? (mean|stand for)", "Take profit"),
)]


def bank_answer(text):
    low = text.lower()
    for keys, answer in st.get("qa", []):
        if all(k in low for k in keys):
            return answer
    return next((a for rx, a in BANK if rx.search(text)), None)


def fingerprint(data):
    """Black and white copy of the question area of the picture, as one big number."""
    im = Image.open(io.BytesIO(data)).convert("L")
    w, h = im.size
    im = im.crop((0, int(h * 0.17), w, int(h * 0.58))).resize((FP_W, FP_H), Image.BILINEAR)
    bits = im.point(lambda v: 255 if v > 110 else 0).convert("1").tobytes()
    return int.from_bytes(bits, "big")


def recall(fp):
    best = (1.0, None)
    for known, question, _ in memory:
        diff = bin(fp ^ known).count("1") / max(bin(fp | known).count("1"), 1)
        best = min(best, (diff, question), key=lambda x: x[0])
    total = bin(fp).count("1")
    return best[1] if total > 200 and best[0] < 0.03 else None


async def learn(msg):
    async with learn_lock:
        img, _ = await fetch_image(msg)
        fp = fingerprint(img[0])
        known = recall(fp)
        if known:
            return f"Already learned: {known}"
        raw, _ = await ask(READ_SYSTEM, READ_PROMPT, img, READ_TOKENS)
        question = parse_read(raw)
        if not question or not parse_price(question):
            return f"Not learned, I couldn't read a price question: {question}"
        packed = base64.b64encode(zlib.compress(fp.to_bytes(FP_W * FP_H // 8, "big"), 9)).decode()
        saved = await client.send_message(
            "me", "FP:" + json.dumps({"q": question, "f": packed}), parse_mode=None)
        memory.append([fp, question, saved])
        return f"🧠 Learned #{len(memory)}: **{question}**"


async def load_memory():
    async for m in client.iter_messages("me", search="FP:", limit=100):
        if m.raw_text.startswith("FP:"):
            d = json.loads(m.raw_text[3:])
            fp = int.from_bytes(zlib.decompress(base64.b64decode(d["f"])), "big")
            memory.append([fp, d["q"], m])


# ================= Exness =================

priv_key = None
gateway = None
instruments = []
instr_at = 0
TABLE = {}        # instrument -> (time, candles)

READY = {
    "BTCUSD": r"\b(btc|bitcoin)\b|btc\s*/?\s*usd",
    "ETHUSD": r"\b(eth|ethereum)\b|eth\s*/?\s*usd",
    "XAUUSD": r"\b(xau|gold)\b|xau\s*/?\s*usd",
    "XAGUSD": r"\b(xag|silver)\b|xag\s*/?\s*usd",
    "USOIL": r"\b(usoil|crude|wti|oil)\b",
    "USDJPY": r"usd\s*/?\s*jpy|\byen\b",
    "EURUSD": r"eur\s*/?\s*usd|\beuro\b",
    "GBPUSD": r"gbp\s*/?\s*usd",
    "USTEC": r"ustec|us\s*tech|nas(daq)?\s*-?\s*100|\bus\s*100\b|\bndx\b",
}
READY = {k: re.compile(v, re.I) for k, v in READY.items()}
PAIR_RE = re.compile(r"\b(US30|SPX500|US500|[A-Z]{3}\s*/?\s*USD|USD\s*/?\s*[A-Z]{3}|[A-Z]{6})\b")
METRICS = [(m, re.compile(rf"\b({w})\b", re.I)) for m, w in (
    ("low", "low|lowest|bottom"), ("high", "high|highest|top"), ("open", "open|opened|opening"),
    ("close", "close|closed|closing"), ("range", "range"),
    ("move", "move|moved|movement|change|changed|drop|dropped|pips?"))]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def b64u(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def load_key():
    s = EXN_PRIV.replace("\\n", "\n")
    if "BEGIN" in s:
        return serialization.load_pem_private_key(s.encode(), password=None)
    h = "".join(s.split())
    try:
        raw = bytes.fromhex(h)
    except ValueError:
        raw = base64.urlsafe_b64decode(h + "=" * (-len(h) % 4))
    return Ed25519PrivateKey.from_private_bytes(raw[:32])


async def exn_get(host, path):
    global priv_key
    priv_key = priv_key or load_key()
    ts = int(time.time() * 1000)
    payload = json.dumps({"api_key": EXN_KEY, "idempotency_key": "", "timestamp": ts,
                          "sign_version": 1, "method": "GET", "path": path,
                          "body_hash": b64u(hashlib.sha256(b"").digest())},
                         separators=(",", ":")).encode()
    head = {"EXN-API-KEY": EXN_KEY, "EXN-IDEMPOTENCY-KEY": "", "EXN-TIMESTAMP": str(ts),
            "EXN-SIGN-VERSION": "1", "EXN-DATA": b64u(payload),
            "EXN-SIGN": b64u(priv_key.sign(payload))}
    async with http.get(URL(host.rstrip("/") + path, encoded=True), headers=head,
                        timeout=aiohttp.ClientTimeout(total=15)) as r:
        if r.status != 200:
            raise RuntimeError(f"Exness {r.status}: {(await r.text())[:150]}")
        return await r.json(content_type=None)


def walk_strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, (list, dict)):
        for v in (o.values() if isinstance(o, dict) else o):
            yield from walk_strings(v)


async def exn_setup():
    global gateway, instruments, instr_at
    if instruments and time.time() - instr_at < 1800:
        return
    try:
        data = await exn_get(EXN_HOST, f"/v1/trading/access-point?account_id={EXN_ACC}")
        gateway = next((s if s.startswith("http") else "https://" + s for s in walk_strings(data)
                        if s.startswith("http") or re.match(r"^[\w.-]+\.exness[\w.-]*\.[a-z]+", s)),
                       EXN_HOST)
    except Exception as e:
        errors["exness"] = str(e)
        gateway = EXN_HOST
    data = await exn_get(gateway, f"/v1/configuration/accounts/{EXN_ACC}/instruments")
    instruments = sorted({s for s in walk_strings(data) if 0 < len(s) < 20})
    instr_at = time.time()


def resolve(name):
    c = re.sub(r"[/\s]", "", name).upper()
    c = {"US500": "SPX500"}.get(c, c)
    return (next((n for n in instruments if n.upper() == c), None)
            or next((n for n in instruments if n.upper().startswith(c)), None))


def ts_of(v):
    if isinstance(v, (int, float)):
        return v / 1000 if v > 1e11 else v
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0


def parse_candles(data):
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    out = []
    for c in data:
        src = c
        if "high" not in c and "h" not in c:
            src = next((c[k] for k in ("bid", "mid", "ask") if isinstance(c.get(k), dict)), c)
        try:
            ohlc = [float(src[k] if k in src else src[k[0]]) for k in ("open", "high", "low", "close")]
        except (KeyError, TypeError, ValueError):
            continue
        t = ts_of(c.get("time") or c.get("timestamp") or c.get("t") or 0)
        out.append((datetime.fromtimestamp(t, timezone.utc).date(), t, *ohlc))
    return sorted(out, key=lambda r: r[1])


async def candles(inst, first, last):
    q = urlencode({"instrument": inst, "timeframe": "D1", "from": f"{first}T00:00:00Z",
                   "to": f"{last + timedelta(days=1)}T00:00:00Z", "price_type": "bid"})
    return parse_candles(await exn_get(gateway, f"/v1/market-data/accounts/{EXN_ACC}/candles?{q}"))


async def refresh_table():
    await exn_setup()
    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=today.weekday() + 7)

    async def one(label):
        inst = resolve(label)
        if not inst:
            return
        try:
            TABLE[label] = (time.time(), await candles(inst, start, today))
        except Exception as e:
            errors["exness"] = f"{label}: {e}"

    await asyncio.gather(*(one(label) for label in READY))


def parse_price(text):
    """Returns (instrument, metric, first_day, last_day) or None."""
    found = [(m.start(), name) for name, rx in METRICS if (m := rx.search(text))]
    if not found:
        return None
    metric = min(found)[1]
    label = next((k for k, rx in READY.items() if rx.search(text)), None)
    if not label:
        m = PAIR_RE.search(text.upper())
        label = resolve(m.group(1)) if m else None
    if not label:
        return None
    low = text.lower()
    today = datetime.now(timezone.utc).date()
    monday = today - timedelta(days=today.weekday())
    if "last week" in low:
        first, last = monday - timedelta(days=7), monday - timedelta(days=3)
    elif "week" in low:
        first, last = monday, min(today, monday + timedelta(days=4))
    elif "yesterday" in low:
        first = last = today - timedelta(days=1)
    elif "today" in low:
        first = last = today
    else:
        day = next((i for i, d in enumerate(DAYS) if d in low), None)
        if day is None:
            return None
        first = last = today - timedelta(days=(today.weekday() - day) % 7 or 7)
    return label, metric, first, last


def price_value(rows, inst, metric):
    if not rows:
        return None
    hi, lo = max(r[3] for r in rows), min(r[4] for r in rows)
    op, cl = rows[0][2], rows[-1][5]
    pip = 0.1 if inst.startswith("XAUUSD") else 0.001 if inst.startswith("XAGUSD") else \
        0.01 if "JPY" in inst else 0.0001 if inst[:6] in ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD",
                                                         "USDCAD", "USDCHF") else None
    if metric in ("range", "move"):
        v = hi - lo if metric == "range" else abs(op - cl)
        if pip:
            return str(round(v / pip))
    else:
        v = {"high": hi, "low": lo, "open": op, "close": cl}[metric]
    return f"{v:.5f}".rstrip("0").rstrip(".")


def table_hit(plan):
    label, metric, first, last = plan
    cached = TABLE.get(label)
    if not cached or time.time() - cached[0] > TABLE_MAX_AGE:
        return None
    if first < datetime.now(timezone.utc).date() - timedelta(days=14):
        return None
    return price_value([r for r in cached[1] if first <= r[0] <= last], label, metric)


async def solve(text):
    """Returns (answer, source). Never lets the AI guess a market price."""
    answer = bank_answer(text)
    if answer:
        return answer, "bank"
    answer = solve_math(text)
    if answer:
        return answer, "math"
    answer = solve_forex(text)
    if answer:
        return answer, "forex"
    plan = parse_price(text) if EXNESS else None
    if plan:
        answer = table_hit(plan)
        if answer:
            return answer, "table"
        try:
            await exn_setup()
            inst = resolve(plan[0])
            rows = await candles(inst, plan[2], plan[3])
            return price_value(rows, inst, plan[1]), "exness"
        except Exception as e:
            errors["exness"] = str(e)
            return None, "exness"
    return await ask(SYSTEM, text)


# ================= Images =================

def has_image(msg):
    return bool(msg.photo or (msg.document and (msg.document.mime_type or "").startswith("image/")))


async def fetch_image(msg, small=True):
    if msg.photo:
        sizes = [s for s in msg.photo.sizes if 500 <= getattr(s, "w", 0) <= READ_PX]
        if small and sizes:
            best = max(sizes, key=lambda s: s.w)
            return (await msg.download_media(bytes, thumb=best), "image/jpeg"), True
        return (await msg.download_media(bytes), "image/jpeg"), False
    if msg.document.size > 15_000_000:
        return None, False
    return (await msg.download_media(bytes), msg.document.mime_type), False


def parse_read(raw):
    raw = (raw or "").replace("`", "").strip()
    if not raw or "NO_QUESTION" in raw.upper():
        return None
    m = re.search(r"^\s*([A-Za-z0-9/ ]{2,20}?)\s*\|\s*(HIGH|LOW|OPEN|CLOSE)\s*\|\s*(\w+)\s*$",
                  raw, re.I | re.M)
    if m:
        return f"{m[1]} {m[2].lower()} {m[3].lower().replace('_', ' ')}?"
    return raw


async def read_image(msg):
    img, small = await fetch_image(msg)
    if not img:
        return None, "-"
    if memory:
        known = recall(fingerprint(img[0]))
        if known:
            return known, "memory"
    raw, who = await ask(READ_SYSTEM, READ_PROMPT, img, READ_TOKENS)
    if not raw and small:
        img, _ = await fetch_image(msg, False)
        raw, who = await ask(READ_SYSTEM, READ_PROMPT, img, READ_TOKENS)
    return parse_read(raw), who


# ================= Channel handler =================

async def discussion(chat, msg_id):
    try:
        peer = await client.get_input_entity(chat)
        r = await client(functions.messages.GetDiscussionMessageRequest(peer=peer, msg_id=msg_id))
        m = r.messages[0]
        group = next(c for c in r.chats if c.id == m.peer_id.channel_id)
        return utils.get_input_peer(group), m.id
    except Exception as e:
        errors["discussion"] = str(e)[:160]
        return None


admins = {}      # group id -> (time, admin ids)


async def is_admin(event):
    cached = admins.get(event.chat_id)
    if not cached or time.time() - cached[0] > 600:
        try:
            people = await client.get_participants(await event.get_input_chat(),
                                                   filter=ChannelParticipantsAdmins())
            cached = admins[event.chat_id] = (time.time(), {u.id for u in people})
        except Exception as e:
            errors["group"] = f"can't read admins: {str(e)[:120]}"
            return False
    return event.sender_id in cached[1]


async def on_post(event):
    t0 = time.perf_counter()
    if st["mode"] == "off" or not (event.is_channel or event.is_group):
        return
    chat = event.chat or await event.get_chat()
    name = f"{getattr(chat, 'title', '')} {getattr(chat, 'username', '') or ''}".lower()
    comment = any(g in name for g in st["groups"])
    targets = list(dict.fromkeys(r["target"] for r in st["routes"] if r["watch"] in name))
    in_group = event.is_group
    if not comment and not targets:
        return
    if in_group:
        # Channel posts, anonymous admins and named admins, never ordinary members.
        sender = event.message.from_id
        if sender is not None and not isinstance(sender, PeerChannel) and not await is_admin(event):
            errors["group"] = f"skipped a post in {name.strip()[:30]}: sender is not an admin"
            return
    key = (chat.id, event.id)
    if key in seen:
        return

    text = event.raw_text or ""
    image = has_image(event.message)
    if ONLY_MARKED and not image and not MARKED.search(text):
        return
    quick = bool(bank_answer(text) or solve_math(text)) or bool(EXNESS and (p := parse_price(text)) and table_hit(p))
    if not image and not quick and not (
            ANSWER_ALL or "?" in text or (EXNESS and parse_price(text))):
        return
    seen.append(key)
    disc = spawn(discussion(chat, event.id)) if comment and not in_group else None

    reader = "-"
    question = text
    if image and not quick:
        parsed, reader = await read_image(event.message)
        if parsed:
            question = parsed
        elif "?" not in text:
            return
    t1 = time.perf_counter()

    answer, source = await solve(question)
    if not answer:
        return
    answer = answer[:4000]
    t2 = time.perf_counter()

    async def send_comment():
        if in_group:
            return await event.reply(answer)
        d = await disc
        if d:
            try:
                return await client.send_message(d[0], answer, reply_to=d[1])
            except Exception as e:
                errors["comment"] = str(e)[:160]
        return await client.send_message(chat, answer, comment_to=event.id)

    jobs = ([send_comment()] if comment else []) + [client.send_message(g, answer) for g in targets]
    results = await asyncio.gather(*jobs, return_exceptions=True)
    failed = [r for r in results if isinstance(r, Exception)]
    if failed:
        errors["send"] = str(failed[0])[:160]
    t3 = time.perf_counter()

    total = int((t3 - t0) * 1000)
    stats.append(total)
    spawn(client.send_message("me", (
        f"{'⚠️' if failed else '⚡'} **{total} ms** · {name.strip()[:30]}\n"
        f"read {int((t1 - t0) * 1000)} ({reader}) · answer {int((t2 - t1) * 1000)} ({source}) · "
        f"send {int((t3 - t2) * 1000)}\n→ `{answer[:60]}`")))


# ================= Saved Messages control panel =================

HELP = ("Commands: /add watching, target | /remove watching | /clear | /run | /close | "
        "/exness USTEC | /list | /addgroup name | /removegroup name | /ready | /dc | /ai\n\n"
        "Extra: /learn | /learned | /forget 1 | /qa word1, word2 = answer | /qaclear")


def norm(s):
    s = re.sub(r"^(https?://)?((t|telegram)\.me/)?", "", s.strip().lower())
    return s.lstrip("@").strip("/ ")


def status():
    routes = "\n".join(f"  • {r['watch']} → {r['target']}" for r in st["routes"]) or "  none"
    groups = "\n".join(f"  • {g}" for g in st["groups"]) or "  none"
    return (f"**{'🟢 ON' if st['mode'] == 'on' else '🔴 OFF'}**\n\n**Commenting**\n{groups}\n\n"
            f"**Routes**\n{routes}\n\nHedge {HEDGE}s · table: {len(TABLE)} symbols")


async def load():
    global cfg_msg
    async for m in client.iter_messages("me", search="CONFIG:", limit=20):
        if m.raw_text.startswith("CONFIG:"):
            data = json.loads(m.raw_text[7:])
            st.update(qa=data.get("qa", []), routes=data.get("routes", []), mode=data.get("mode", "on"),
                      groups=data.get("groups", data.get("comment", [])))
            cfg_msg = m
            return


async def save():
    global cfg_msg
    text = "CONFIG:" + json.dumps(st)
    try:
        if cfg_msg:
            await cfg_msg.edit(text, parse_mode=None)
            return
    except Exception as e:
        if "not modified" in str(e).lower():
            return
    cfg_msg = await client.send_message("me", text, parse_mode=None)


async def run_command(cmd, arg):
    global learning
    if cmd == "/learn":
        learning = arg.lower() != "off"
        return ("🧠 Learning ON. Send or forward the question pictures here, then /learn off."
                if learning else f"Learning off. {len(memory)} pictures saved.")
    if cmd == "/learned":
        return "\n".join(f"{i}. {m[1]}" for i, m in enumerate(memory, 1)) or "Nothing learned yet."
    if cmd == "/forget" and arg.isdigit() and 0 < int(arg) <= len(memory):
        item = memory.pop(int(arg) - 1)
        await item[2].delete()
        return f"Forgot: {item[1]}"
    if cmd == "/qa" and "=" in arg:
        keys, _, value = arg.partition("=")
        keys = [k.strip().lower() for k in keys.split(",") if k.strip()]
        if keys and value.strip():
            st.setdefault("qa", []).append([keys, value.strip()])
            await save()
            return f"Saved: {', '.join(keys)} → {value.strip()}"
    if cmd == "/qaclear":
        st["qa"] = []
        await save()
        return "Your saved answers are cleared."
    words = [norm(w) for w in re.split(r"\s*(?:->|,|>)\s*|\s+", arg) if w]
    if cmd in ("/help", "/start"):
        return HELP
    if cmd in ("/status", "/list"):
        return status()
    if cmd in ("/on", "/run"):
        st["mode"] = "on"
    elif cmd in ("/off", "/close"):
        st["mode"] = "off"
    elif cmd in ("/comment", "/addgroup") and arg:
        st["groups"] = list(dict.fromkeys(
            st["groups"] + [n for x in arg.split(",") if (n := norm(x))]))
    elif cmd in ("/uncomment", "/removegroup") and arg:
        st["groups"] = [g for g in st["groups"] if g != norm(arg)]
    elif cmd == "/add" and len(words) == 2:
        route = {"watch": words[0], "target": words[1]}
        if route not in st["routes"]:
            st["routes"].append(route)
    elif cmd == "/remove" and words:
        st["routes"] = [r for r in st["routes"]
                        if r["watch"] != words[0] or (len(words) > 1 and r["target"] != words[1])]
    elif cmd == "/clear":
        st["routes"] = []
    elif cmd == "/stats":
        if not stats:
            return "No answers yet since the last restart."
        return (f"**📊 Last {len(stats)} answers**\nMedian {int(statistics.median(stats))} ms\n"
                f"Best {min(stats)} ms · Worst {max(stats)} ms")
    elif cmd == "/test" and arg:
        t = time.perf_counter()
        answer, source = await solve(arg)
        return f"`{answer}`\n{int((time.perf_counter() - t) * 1000)} ms ({source})"
    elif cmd == "/ai":
        async def one(n, fn):
            t = time.perf_counter()
            _, out = await guarded(n, fn, ("Reply with OK.", "ping", None, 30))
            ms = int((time.perf_counter() - t) * 1000)
            return f"✅ {n}: {ms} ms" if out else f"❌ {n}: {errors.get(n)}"
        return "\n".join(await asyncio.gather(*(one(*p) for p in providers())))
    elif cmd in ("/ping", "/dc"):
        times = []
        for _ in range(7):
            t = time.perf_counter()
            dc = await client(functions.help.GetNearestDcRequest())
            times.append((time.perf_counter() - t) * 1000)
        return f"Account DC{dc.this_dc} · median round trip {int(statistics.median(times))} ms"
    elif cmd in ("/table", "/ready"):
        if not EXNESS:
            return "Exness keys are not set."
        await refresh_table()
        lines = []
        for k in TABLE:
            day = datetime.now(timezone.utc).date()
            monday = day - timedelta(days=day.weekday())
            rows = [r for r in TABLE[k][1] if r[0] >= monday]
            lines.append(f"{k}: H {price_value(rows, k, 'high')} · L {price_value(rows, k, 'low')}")
        ready = []
        for i, m in enumerate(memory, 1):
            plan = parse_price(m[1])
            ready.append(f"{i}. {m[1]} → {plan and table_hit(plan) or 'not ready'}")
        return ("**This week**\n" + "\n".join(lines)
                + f"\n\n**Learned pictures: {len(memory)}**\n" + "\n".join(ready))
    elif cmd == "/exness":
        if not EXNESS:
            return "Exness keys are not set."
        await exn_setup()
        inst = resolve(arg or "USTEC")
        if not inst:
            return "Instrument not found."
        today = datetime.now(timezone.utc).date()
        t = time.perf_counter()
        rows = await candles(inst, today - timedelta(days=7), today)
        ms = int((time.perf_counter() - t) * 1000)
        lines = [f"{r[0]} O {r[2]} H {r[3]} L {r[4]} C {r[5]}" for r in rows[-5:]]
        return f"{inst}: {len(rows)} candles ({ms} ms)\n" + "\n".join(lines)
    elif cmd == "/errors":
        return "\n".join(f"{k}: {v}" for k, v in errors.items()) or "No errors 👌"
    else:
        return HELP
    await save()
    return status()


async def on_command(event):
    text = (event.raw_text or "").strip()
    if learning and has_image(event.message):
        try:
            await event.reply(await learn(event.message))
        except Exception as e:
            await event.reply(f"⚠️ {e}")
        return
    if not text.startswith("/"):
        return
    cmd, _, arg = text.partition(" ")
    try:
        reply = await run_command(cmd.lower(), arg.strip())
    except Exception as e:
        reply = f"⚠️ {e}"
    await event.edit(reply[:4000])


# ================= Startup =================

async def keep_warm():
    while True:
        try:
            if GROQ_KEY:
                async with http.get("https://api.groq.com/openai/v1/models",
                                    headers={"Authorization": "Bearer " + GROQ_KEY}) as r:
                    await r.read()
        except Exception as e:
            errors["warm"] = str(e)[:160]
        await asyncio.sleep(25)


async def table_loop():
    while True:
        try:
            await refresh_table()
        except Exception as e:
            errors["exness"] = str(e)[:160]
        await asyncio.sleep(TABLE_EVERY)


async def main():
    global http, client
    app = web.Application()

    async def ok(request):
        return web.Response(text="ok")

    app.router.add_get("/", ok)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", int(os.environ.get("PORT", 10000))).start()

    http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(keepalive_timeout=60))
    client = TelegramClient(StringSession(SESSION), API_ID, API_HASH,
                            connection_retries=-1, retry_delay=1)
    await client.connect()
    while not await client.is_user_authorized():
        print("SESSION_STRING is invalid: create a new one and update it in Render.")
        await asyncio.sleep(600)
    await load()
    await load_memory()
    client.add_event_handler(on_command, events.NewMessage(chats="me"))
    client.add_event_handler(on_post, events.NewMessage(incoming=True))
    spawn(keep_warm())
    if EXNESS:
        spawn(table_loop())
    await client.send_message("me", "✅ **Bot started**\n\n" + status() + "\n\n" + HELP)
    await client.run_until_disconnected()


if __name__ == "__main__":
    try:
        import uvloop
        loop = uvloop.new_event_loop()
    except ImportError:
        loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(main())
