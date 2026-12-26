import os, re, json, time, base64, hashlib, asyncio, threading, requests
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, HTTPServer
from requests.adapters import HTTPAdapter

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.set_default_executor(ThreadPoolExecutor(max_workers=16))

from telethon import TelegramClient, events, functions, utils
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
HEDGE = float(env("HEDGE_SECONDS", "1.0"))
TIMEOUT = float(env("AI_TIMEOUT", "8"))
READ_TOKENS = int(env("READ_TOKENS", "60"))
ANSWER_TOKENS = int(env("ANSWER_TOKENS", "200"))
READ_PX = int(env("READ_PX", "900"))
ANSWER_ALL = env("ANSWER_ALL", "0") == "1"
PLAN_AI = env("PLAN_AI", "0") == "1"
TZ = ZoneInfo(env("TIMEZONE", "Africa/Addis_Ababa"))
EXN_KEY = env("EXN_API_KEY")
EXN_PRIV = os.environ.get("EXN_PRIVATE_KEY", "").strip()
EXN_ACC = env("EXN_ACCOUNT_ID")
EXN_HOST = env("EXN_HOST", "https://api.exness.com")
TABLE_EVERY = int(env("TABLE_EVERY", "30"))
TABLE_MAX_AGE = int(env("TABLE_MAX_AGE", "180"))
SYSTEM = (os.environ.get("SYSTEM_PROMPT", "").strip()
          or "You answer questions. Reply with ONLY the final answer, as short as possible.")
CACHE_TTL = 45

READ_SYSTEM = "You read images accurately and answer in the exact format asked."
READ_PROMPT = (
    "This image contains a question. If it asks about the HIGH, LOW, OPEN or CLOSE price of a market "
    "instrument for a period, reply with ONLY one line: INSTRUMENT|METRIC|PERIOD, where INSTRUMENT is "
    "the symbol as written (like USDJPY, XAUUSD, USTEC, BTCUSD), METRIC is HIGH, LOW, OPEN or CLOSE, "
    "and PERIOD is THIS_WEEK, LAST_WEEK, TODAY or YESTERDAY. For any other kind of question, reply "
    "with ONLY the question text. If there is no question, reply exactly: NO_QUESTION.")
COMPACT_RE = re.compile(
    r"^\s*([A-Za-z0-9/ ]{2,20}?)\s*\|\s*(HIGH|LOW|OPEN|CLOSE)\s*\|\s*"
    r"(THIS_WEEK|LAST_WEEK|TODAY|YESTERDAY)\s*$", re.I)
PRICE_RE = re.compile(
    r"\b(price|high|low|open|close|range|pip|pips|move|moved|candle|gold|xau|xag|eur|usd|"
    r"gbp|jpy|chf|aud|nzd|cad|btc|eth|oil|nas|us30|ustec|spx|dxy)\b", re.I)

LAST_ERR = {"gemini": "", "groq": ""}
THINK_BAD = set()
S = requests.Session()
S.mount("https://", HTTPAdapter(pool_connections=8, pool_maxsize=16))
POOL = ThreadPoolExecutor(max_workers=8)

PLAN_SYSTEM = (
    "You convert a trading question into JSON. Today is {date} ({weekday}), Ethiopia time. "
    "Weeks run Monday to Friday. On Saturday or Sunday, 'this week' means the Monday-Friday that "
    "just ended, and 'last week' means the one before it. "
    "If the question asks about the price, high, low, open, close, range or pip move of a market "
    "instrument over some period, reply ONLY with JSON like: "
    '{"price":true,"instrument":"<exact name from the list>","from":"YYYY-MM-DD","to":"YYYY-MM-DD",'
    '"metric":"low|high|open|close|range|move","pip_size":<number or null>}. '
    "'to' is the last day included. Pip size: gold XAUUSD 0.1, JPY pairs 0.01, other forex pairs "
    "0.0001, otherwise null. If the question is not about market prices, reply ONLY {\"price\":false}. "
    "Instruments: {list}")

def norm(s):
    s = s.strip().lower()
    for p in ("https://", "http://"):
        if s.startswith(p):
            s = s[len(p):]
    for p in ("t.me/", "telegram.me/"):
        if s.startswith(p):
            s = s[len(p):]
    return s.lstrip("@").strip("/").strip()

# ---------------- AI: Groq first, Gemini as backup (fastest answer wins) ----------------

def race(items, hedge):
    pending = {}
    nxt = 0
    while True:
        if nxt < len(items) and not pending:
            lb, fn = items[nxt]
            pending[POOL.submit(fn)] = lb
            nxt += 1
        if not pending:
            return None, None
        done, _ = wait(list(pending), timeout=(hedge if nxt < len(items) else None),
                       return_when=FIRST_COMPLETED)
        for f in done:
            lb = pending.pop(f)
            try:
                r = f.result()
            except Exception:
                r = None
            if r:
                return r, lb
        if not done and nxt < len(items):
            lb, fn = items[nxt]
            pending[POOL.submit(fn)] = lb
            nxt += 1

def groq_call(system, text, img, tokens):
    if not GROQ_KEY:
        LAST_ERR["groq"] = "no GROQ_API_KEY set"
        return None
    if img and img[0]:
        data_url = f"data:{img[1]};base64,{base64.b64encode(img[0]).decode()}"
        content = [{"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": data_url}}]
    else:
        content = text
    body = {"model": GROQ_MODEL,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}],
            "temperature": 0, "max_completion_tokens": tokens}
    if "groq" not in THINK_BAD:
        body["reasoning_effort"] = "none"
    r = None
    for _ in range(2):
        try:
            r = S.post("https://api.groq.com/openai/v1/chat/completions",
                       headers={"Authorization": "Bearer " + GROQ_KEY},
                       json=body, timeout=TIMEOUT)
        except Exception as e:
            LAST_ERR["groq"] = "exception: " + str(e)[:150]
            return None
        if r.status_code == 200:
            break
        LAST_ERR["groq"] = f"{r.status_code}: {r.text[:150]}"
        if r.status_code == 400 and "reasoning_effort" in body:
            THINK_BAD.add("groq")
            body.pop("reasoning_effort")
            continue
        return None
    else:
        return None
    try:
        out = r.json()["choices"][0]["message"]["content"]
        out = re.sub(r"<think>.*?</think>", "", out or "", flags=re.S).strip()
        if not out:
            LAST_ERR["groq"] = "empty answer"
            return None
        return out
    except Exception as e:
        LAST_ERR["groq"] = "parse: " + str(e)[:150]
        return None

def gem_call(model, system, text, img, tokens):
    if not GEMINI_KEY:
        LAST_ERR["gemini"] = "no GEMINI_API_KEY set"
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts = [{"text": text}]
    if img and img[0]:
        parts.append({"inline_data": {"mime_type": img[1],
                                      "data": base64.b64encode(img[0]).decode()}})
    gc = {"temperature": 0, "maxOutputTokens": tokens}
    if model not in THINK_BAD:
        gc["thinkingConfig"] = {"thinkingBudget": 0}
    body = {"system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}], "generationConfig": gc}
    r = None
    for _ in range(2):
        try:
            r = S.post(url, headers={"x-goog-api-key": GEMINI_KEY}, json=body, timeout=TIMEOUT)
        except Exception as e:
            LAST_ERR["gemini"] = "exception: " + str(e)[:150]
            return None
        if r.status_code == 200:
            break
        LAST_ERR["gemini"] = f"{model} {r.status_code}: {r.text[:150]}"
        if r.status_code == 400 and "thinkingConfig" in gc:
            THINK_BAD.add(model)
            gc.pop("thinkingConfig")
            continue
        return None
    else:
        return None
    try:
        cand = r.json()["candidates"][0]
        ps = (cand.get("content") or {}).get("parts") or []
        txt = "".join(p.get("text", "") for p in ps if not p.get("thought")).strip()
        if not txt:
            LAST_ERR["gemini"] = f"{model} empty answer"
            return None
        return txt
    except Exception as e:
        LAST_ERR["gemini"] = "parse: " + str(e)[:150]
        return None

def build_items(system, text, img, tokens):
    items = []
    if GROQ_KEY:
        items.append(("groq:" + GROQ_MODEL, lambda: groq_call(system, text, img, tokens)))
    if GEMINI_KEY:
        items.append(("gemini:" + GEMINI_MODEL, lambda: gem_call(GEMINI_MODEL, system, text, img, tokens)))
        if GEMINI_MODEL_2:
            items.append(("gemini:" + GEMINI_MODEL_2,
                          lambda: gem_call(GEMINI_MODEL_2, system, text, img, tokens)))
    return items

def ask(system, text, img=None, tokens=ANSWER_TOKENS):
    return race(build_items(system, text, img, tokens), HEDGE)

def err_for(label):
    return LAST_ERR["groq"] if label.startswith("groq") else LAST_ERR["gemini"]

def ai_test():
    lines = [f"Hedge {HEDGE}s | read tokens {READ_TOKENS} | image width {READ_PX}px"]
    for label, fn in build_items("Reply with the single word OK.", "ping", None, 30):
        t0 = time.time()
        r = fn()
        ms = int((time.time() - t0) * 1000)
        lines.append(f"{label}: OK {ms} ms" if r else f"{label} FAIL: {err_for(label)}")
    return "\n".join(lines)

# ---------------- images ----------------

def pick_size(photo):
    best = None
    for s in getattr(photo, "sizes", None) or []:
        w = getattr(s, "w", None)
        if w and w <= READ_PX and (best is None or w > best.w):
            best = s
    if best is not None and best.w < 500:
        return None
    return best

async def fetch_image(event, small=True):
    try:
        if event.photo:
            size = pick_size(event.photo) if small else None
            if size is not None:
                return await event.download_media(bytes, thumb=size), "image/jpeg", True
            return await event.download_media(bytes), "image/jpeg", False
        d = event.document
        if d and (d.mime_type or "").startswith("image/") and d.size < 15000000:
            return await event.download_media(bytes), d.mime_type, False
    except Exception as e:
        print("image error:", e)
    return None, None, False

def parse_read(raw):
    if not raw:
        return None
    raw = raw.replace("`", "").strip()
    if "NO_QUESTION" in raw.upper():
        return "NONE"
    for line in raw.splitlines():
        m = COMPACT_RE.match(line)
        if m:
            return f"{m.group(1).strip()} {m.group(2).lower()} {m.group(3).lower().replace('_', ' ')}?"
    return raw

# ---------------- Exness API (read-only prices) ----------------

def b64u(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")

_priv = None
def load_priv():
    global _priv
    if _priv:
        return _priv
    s = EXN_PRIV.replace("\\n", "\n")
    if "BEGIN" in s:
        _priv = serialization.load_pem_private_key(s.encode(), password=None)
    else:
        h = "".join(s.split())
        try:
            raw = bytes.fromhex(h)
        except ValueError:
            raw = base64.urlsafe_b64decode(h + "=" * (-len(h) % 4))
        _priv = Ed25519PrivateKey.from_private_bytes(raw[:32])
    return _priv

def exn_get(host, path):
    ts = int(time.time() * 1000)
    payload = {"api_key": EXN_KEY, "idempotency_key": "", "timestamp": ts,
               "sign_version": 1, "method": "GET", "path": path,
               "body_hash": b64u(hashlib.sha256(b"").digest())}
    pb = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"EXN-API-KEY": EXN_KEY, "EXN-IDEMPOTENCY-KEY": "",
               "EXN-TIMESTAMP": str(ts), "EXN-SIGN-VERSION": "1",
               "EXN-DATA": b64u(pb), "EXN-SIGN": b64u(load_priv().sign(pb))}
    return S.get(host.rstrip("/") + path, headers=headers, timeout=15)

def find_host(o):
    if isinstance(o, str):
        if o.startswith("http"):
            return o
        if re.match(r"^[\w.-]+\.exness[\w.-]*\.[a-z]+(:\d+)?$", o):
            return "https://" + o
    elif isinstance(o, dict):
        for v in o.values():
            r = find_host(v)
            if r:
                return r
    elif isinstance(o, list):
        for v in o:
            r = find_host(v)
            if r:
                return r
    return None

_gateway = None
_gateway_at = 0
def get_gateway(force=False):
    global _gateway, _gateway_at
    if not force and _gateway and time.time() - _gateway_at < 3600:
        return _gateway
    try:
        r = exn_get(EXN_HOST, f"/v1/trading/access-point?account_id={EXN_ACC}")
        if r.status_code == 200:
            _gateway = find_host(r.json())
            _gateway_at = time.time()
    except Exception as e:
        print("gateway error:", e)
    return _gateway or EXN_HOST

def names_from(o, out=None):
    out = [] if out is None else out
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, list):
        for v in o:
            names_from(v, out)
    elif isinstance(o, dict):
        for k in ("instrument", "name", "symbol", "instruments", "items", "data"):
            if k in o:
                names_from(o[k], out)
    return out

_instr = None
_instr_at = 0
def get_instruments(force=False):
    global _instr, _instr_at
    if not force and _instr and time.time() - _instr_at < 3600:
        return _instr
    r = exn_get(get_gateway(), f"/v1/configuration/accounts/{EXN_ACC}/instruments")
    if r.status_code != 200:
        raise RuntimeError(f"instruments {r.status_code}: {r.text[:200]}")
    _instr = sorted(set(n for n in names_from(r.json()) if 0 < len(n) < 20))
    _instr_at = time.time()
    return _instr

def get_candles(instrument, d_from, d_to_excl):
    q = urlencode({"instrument": instrument, "timeframe": "D1",
                   "from": d_from + "T00:00:00Z", "to": d_to_excl + "T00:00:00Z",
                   "price_type": "bid"})
    r = exn_get(get_gateway(), f"/v1/market-data/accounts/{EXN_ACC}/candles?{q}")
    if r.status_code != 200:
        raise RuntimeError(f"candles {r.status_code}: {r.text[:200]}")
    return r.json()

def _ts(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return 0.0

def cdate(t):
    v = _ts(t)
    if v > 1e11:
        v /= 1000.0
    return datetime.fromtimestamp(v, timezone.utc).date()

def parse_candles(data):
    arr = None
    if isinstance(data, list):
        arr = data
    elif isinstance(data, dict):
        for k in ("candles", "data", "items", "result"):
            if isinstance(data.get(k), list):
                arr = data[k]
                break
        if arr is None:
            for v in data.values():
                if isinstance(v, list):
                    arr = v
                    break
    out = []
    for c in arr or []:
        if not isinstance(c, dict):
            continue
        src = c
        if "high" not in c and "h" not in c:
            for k in ("bid", "mid", "ask"):
                if isinstance(c.get(k), dict):
                    src = c[k]
                    break
        def g(*ks):
            for k in ks:
                if src.get(k) is not None:
                    return float(src[k])
            return None
        h, l, o, cl = g("high", "h"), g("low", "l"), g("open", "o"), g("close", "c")
        t = c.get("time") or c.get("timestamp") or c.get("t") or ""
        if None not in (h, l, o, cl):
            out.append((t, o, h, l, cl))
    return sorted(out, key=lambda x: _ts(x[0]))

_cc = {}
def cached_candles(inst, d1, end_excl):
    key = (inst, d1, end_excl)
    e = _cc.get(key)
    if e and time.time() - e[0] < CACHE_TTL:
        return e[1]
    c = parse_candles(get_candles(inst, d1, end_excl))
    _cc[key] = (time.time(), c)
    return c

def fmt(x):
    return f"{x:.5f}".rstrip("0").rstrip(".")

def kn(s):
    return s.replace("/", "").replace(" ", "").upper()

VALID_METRICS = {"low", "high", "open", "close", "range", "move"}
METRIC_WORDS = [
    (re.compile(r"\b(low|lowest|bottom)\b", re.I), "low"),
    (re.compile(r"\b(high|highest|top)\b", re.I), "high"),
    (re.compile(r"\b(open|opened|opening)\b", re.I), "open"),
    (re.compile(r"\b(close|closed|closing)\b", re.I), "close"),
    (re.compile(r"\b(range|span)\b", re.I), "range"),
    (re.compile(r"\b(move|moved|movement|change|changed|drop|dropped|pip|pips)\b", re.I), "move"),
]
PIP_SIZES = {"XAUUSD": 0.1, "XAGUSD": 0.001}
ALIASES = {"US TECH 100": "USTEC", "US100": "USTEC", "NAS100": "USTEC", "US TECH": "USTEC",
           "US500": "SPX500", "GOLD": "XAUUSD", "SILVER": "XAGUSD"}
PAIR_RE = re.compile(
    r"\b(US\s*Tech\s*100|US\s*100|USTEC|NAS100|US30|SPX500|GOLD|SILVER|XAUUSD|XAGUSD|"
    r"BTCUSD|ETHUSD|[A-Z]{3,5}USD|[A-Z]{6})\b", re.I)
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

def resolve_name(cand, names):
    c = kn(ALIASES.get(cand.upper(), cand))
    for n in names:
        if kn(n) == c:
            return n
    for n in names:
        if kn(n).startswith(c):
            return n
    return None

def resolve_any(cands, names):
    for c in cands:
        for n in names:
            if kn(n) == kn(c):
                return n
    for c in cands:
        r = resolve_name(c, names)
        if r:
            return r
    return None

def date_range(low, now):
    if "last week" in low or "this week" in low:
        monday = now - timedelta(days=now.weekday())
        if "last week" in low:
            monday -= timedelta(days=7)
        friday = monday + timedelta(days=4)
        d2 = friday if ("last week" in low or now.weekday() >= 5) else now
        return monday, d2
    if "yesterday" in low:
        d = now - timedelta(days=1)
        return d, d
    if "today" in low:
        return now, now
    for i, dn in enumerate(DAYS):
        if dn in low:
            back = (now.weekday() - i) % 7 or 7
            d = now - timedelta(days=back)
            return d, d
    return None

def quick_plan(text, names):
    metric = None
    for rx, name in METRIC_WORDS:
        if rx.search(text):
            metric = name
            break
    if not metric:
        return None
    inst = None
    for m in PAIR_RE.finditer(text.upper()):
        inst = resolve_name(m.group(1), names)
        if inst:
            break
    if not inst:
        return None
    rng = date_range(text.lower(), datetime.now(TZ))
    if not rng:
        return None
    d1, d2 = rng
    pip = PIP_SIZES.get(inst)
    if not pip and inst.endswith("JPY"):
        pip = 0.01
    elif not pip and len(inst) >= 6 and inst[:6].isalpha():
        pip = 0.0001
    return {"price": True, "instrument": inst, "from": d1.strftime("%Y-%m-%d"),
            "to": d2.strftime("%Y-%m-%d"), "metric": metric, "pip_size": pip}

def exness_answer(question):
    if not (EXN_KEY and EXN_PRIV and EXN_ACC):
        return None
    try:
        names = get_instruments()
    except Exception as e:
        print("instruments error:", e)
        names = []
    plan = None
    try:
        plan = quick_plan(question, names)
    except Exception:
        plan = None
    if plan is None and not PLAN_AI:
        return None
    if plan is None:
        now = datetime.now(TZ)
        sysmsg = (PLAN_SYSTEM.replace("{date}", now.strftime("%Y-%m-%d"))
                  .replace("{weekday}", now.strftime("%A"))
                  .replace("{list}", ", ".join(names[:400]) or "unknown"))
        out = ask(sysmsg, question, None, 200)[0]
        m = re.search(r"\{.*\}", out or "", re.S)
        if not m:
            return None
        try:
            plan = json.loads(m.group(0))
        except Exception:
            return None
    if not plan.get("price"):
        return None
    inst = plan.get("instrument")
    if inst not in names or plan.get("metric") not in VALID_METRICS:
        return None
    try:
        d1 = datetime.strptime(plan["from"], "%Y-%m-%d")
        d2 = datetime.strptime(plan["to"], "%Y-%m-%d")
    except (KeyError, ValueError):
        return None
    if d1 > d2 or (d2 - d1).days > 366:
        return None
    end_excl = (d2 + timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        c = cached_candles(inst, d1.strftime("%Y-%m-%d"), end_excl)
    except Exception as e:
        print("candles error:", e)
        return None
    if not c:
        return None
    hi, lo = max(x[2] for x in c), min(x[3] for x in c)
    o, cl = c[0][1], c[-1][4]
    pip = plan.get("pip_size")
    metric = plan["metric"]
    if metric == "low":
        return fmt(lo)
    if metric == "high":
        return fmt(hi)
    if metric == "open":
        return fmt(o)
    if metric == "close":
        return fmt(cl)
    if metric == "range":
        return str(round((hi - lo) / pip)) if pip else fmt(hi - lo)
    diff = abs(o - cl)
    return str(round(diff / pip)) if pip else fmt(diff)

# ---------------- the READY table (weekly highs and lows, refreshed in the background) ----------------

READY = [
    ("BTC", ["BTCUSD", "BTC"], re.compile(r"\b(btc|bitcoin)\b|btc\s*/?\s*usd", re.I)),
    ("ETH", ["ETHUSD", "ETH"], re.compile(r"\b(eth|ethereum)\b|eth\s*/?\s*usd", re.I)),
    ("XAUUSD", ["XAUUSD"], re.compile(r"\b(xau|gold)\b|xau\s*/?\s*usd", re.I)),
    ("XAGUSD", ["XAGUSD"], re.compile(r"\b(xag|silver)\b|xag\s*/?\s*usd", re.I)),
    ("USOIL", ["USOIL"], re.compile(r"\b(usoil|crude|wti|oil)\b", re.I)),
    ("USDJPY", ["USDJPY"], re.compile(r"usd\s*/?\s*jpy|\bjpy\b|\byen\b", re.I)),
    ("EURUSD", ["EURUSD"], re.compile(r"eur\s*/?\s*usd|\beuro\b", re.I)),
    ("USTEC", ["USTEC"], re.compile(r"ustec|us\s*tech|nas(daq)?\s*-?\s*100|\bus\s*100\b|\bndx\b", re.I)),
]
TABLE = {"at": 0, "data": {}, "names": {}}

def agg(rows):
    if not rows:
        return None
    return {"hi": max(r[2] for r in rows), "lo": min(r[3] for r in rows),
            "open": rows[0][1], "close": rows[-1][4]}

def build_table():
    names = get_instruments(time.time() - _instr_at > 1800)
    today = datetime.now(timezone.utc).date()
    monday = today - timedelta(days=today.weekday())
    prev = monday - timedelta(days=7)
    one = timedelta(days=1)
    start = prev.strftime("%Y-%m-%d")
    end = (today + one).strftime("%Y-%m-%d")
    data, rn, bad = {}, {}, []
    for label, cands, _ in READY:
        inst = resolve_any(cands, names)
        if not inst:
            bad.append(label)
            continue
        try:
            rows = parse_candles(get_candles(inst, start, end))
        except Exception as e:
            bad.append(f"{label} ({str(e)[:60]})")
            continue
        by = [(cdate(r[0]), r) for r in rows]
        def pick(a, b):
            return agg([r for d, r in by if a <= d < b])
        data[label] = {"this_week": pick(monday, today + one), "last_week": pick(prev, monday),
                       "today": pick(today, today + one), "yesterday": pick(today - one, today)}
        rn[label] = inst
    TABLE["data"], TABLE["names"], TABLE["at"] = data, rn, time.time()
    return bad

def ready_text(bad):
    lines = [f"READY {datetime.now(TZ).strftime('%a %H:%M:%S')} (Exness bid, daily candles)"]
    for label, _, _ in READY:
        d = TABLE["data"].get(label)
        if not d:
            continue
        w, lw = d["this_week"], d["last_week"]
        s = f"{TABLE['names'][label]}: "
        s += f"this week H {fmt(w['hi'])} L {fmt(w['lo'])}" if w else "this week -"
        if lw:
            s += f" | last week H {fmt(lw['hi'])} L {fmt(lw['lo'])}"
        lines.append(s)
    if bad:
        lines.append("Missing: " + ", ".join(bad))
    return "\n".join(lines)

def table_answer(text):
    if not TABLE["data"] or time.time() - TABLE["at"] > TABLE_MAX_AGE:
        return None
    best = None
    for rx, name in METRIC_WORDS[:4]:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if not best:
        return None
    low = text.lower()
    if "last week" in low:
        period = "last_week"
    elif "this week" in low or "week" in low:
        period = "this_week"
    elif "yesterday" in low:
        period = "yesterday"
    elif "today" in low:
        period = "today"
    else:
        return None
    label = None
    for lb, _, rx in READY:
        if rx.search(text):
            label = lb
            break
    if not label or label not in TABLE["data"]:
        return None
    a = TABLE["data"][label].get(period)
    if not a:
        return None
    key = {"low": "lo", "high": "hi", "open": "open", "close": "close"}[best[1]]
    return fmt(a[key])

def answer_question(text):
    try:
        a = table_answer(text)
        if a:
            return a
    except Exception as e:
        print("table answer error:", e)
    if PRICE_RE.search(text):
        try:
            a = exness_answer(text)
            if a:
                return a
        except Exception as e:
            print("exness error:", e)
    return ask(SYSTEM, text, None, ANSWER_TOKENS)[0]

def exness_test(instr):
    lines = []
    try:
        lines.append("Gateway: " + get_gateway())
        names = get_instruments()
        lines.append(f"Instruments: {len(names)} e.g. {', '.join(names[:8])}")
        d2 = (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
        d1 = (datetime.now(TZ) - timedelta(days=7)).strftime("%Y-%m-%d")
        t0 = time.time()
        data = get_candles(instr, d1, d2)
        ms = int((time.time() - t0) * 1000)
        c = parse_candles(data)
        lines.append(f"{instr} candles parsed: {len(c)} ({ms} ms)")
        for x in c[-5:]:
            lines.append(f"{x[0]} O{fmt(x[1])} H{fmt(x[2])} L{fmt(x[3])} C{fmt(x[4])}")
        if not c:
            lines.append("Raw: " + json.dumps(data)[:500])
    except Exception as e:
        lines.append("Error: " + str(e)[:400])
    return "\n".join(lines)

def warm_loop():
    last_table = 0
    while True:
        try:
            if EXN_KEY and EXN_PRIV and EXN_ACC and time.time() - last_table >= TABLE_EVERY:
                if time.time() - _gateway_at > 1800:
                    get_gateway(True)
                build_table()
                last_table = time.time()
            if GROQ_KEY:
                S.get("https://api.groq.com/openai/v1/models",
                      headers={"Authorization": "Bearer " + GROQ_KEY}, timeout=8)
            if GEMINI_KEY:
                S.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
                      headers={"x-goog-api-key": GEMINI_KEY}, timeout=8)
        except Exception as e:
            print("warm error:", e)
        time.sleep(20)

# ---------------- keep-alive web server (Render needs an open port) ----------------

class Ping(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), Ping).serve_forever(),
    daemon=True).start()

client = TelegramClient(StringSession(SESSION), API_ID, API_HASH,
                        connection_retries=-1, retry_delay=1)

# ---------------- settings (saved in your Saved Messages) ----------------

st = {"routes": [], "groups": [], "mode": "on"}
cfg_msg = None
seen = set()

async def load():
    global cfg_msg
    try:
        async for m in client.iter_messages("me", limit=200):
            if m.raw_text and m.raw_text.startswith("CONFIG:"):
                data = json.loads(m.raw_text[7:])
                st["routes"] = data.get("routes", [])
                st["groups"] = data.get("groups", data.get("comment", []))
                st["mode"] = "off" if data.get("mode") == "off" else "on"
                cfg_msg = m
                return
    except Exception as e:
        print("load error:", e)

async def save():
    global cfg_msg
    txt = "CONFIG:" + json.dumps(st)
    if cfg_msg:
        try:
            await cfg_msg.edit(txt)
            return
        except Exception as e:
            if "not modified" in str(e).lower():
                return
    cfg_msg = await client.send_message("me", txt)

def status_text():
    routes = ("\n".join(f"{i}. {r['watch']} -> {r['target']}"
                        for i, r in enumerate(st["routes"], 1)) if st["routes"] else "none")
    return (f"Routes (watching -> target):\n{routes}\n"
            f"Comment first under: {', '.join(st['groups']) or 'none'}\n"
            f"Mode: {'ON' if st['mode'] != 'off' else 'OFF (paused)'}\n"
            f"Groq: {GROQ_MODEL if GROQ_KEY else 'not set'} | "
            f"Gemini: {GEMINI_MODEL if GEMINI_KEY else 'not set'}")

async def dc_report():
    try:
        near = await client(functions.help.GetNearestDcRequest())
        ts = []
        for _ in range(15):
            t = time.perf_counter()
            await client(functions.help.GetNearestDcRequest())
            ts.append((time.perf_counter() - t) * 1000)
            await asyncio.sleep(0.05)
        ts.sort()
        return (f"Account DC{near.this_dc}, nearest DC{near.nearest_dc} ({near.country}).\n"
                f"Round trip: median {ts[len(ts) // 2]:.0f} ms, slowest {ts[-1]:.0f} ms")
    except Exception as e:
        return f"DC check error: {str(e)[:200]}"

# ---------------- commands (send them in Saved Messages) ----------------

async def do_readtest(event):
    b, mime, small = await fetch_image(event, True)
    if not b:
        await client.send_message("me", "Send an IMAGE with the caption: readtest")
        return
    img = (b, mime)
    items = build_items(READ_SYSTEM, READ_PROMPT, img, READ_TOKENS)
    if not items:
        await client.send_message("me", "No AI is configured.")
        return

    async def one(lb, fn):
        t = time.time()
        try:
            r = await asyncio.to_thread(fn)
        except Exception:
            r = None
        ms = int((time.time() - t) * 1000)
        if r:
            return f"{lb}: {ms} ms\n{r[:200]}\n=> {parse_read(r)}"
        return f"{lb}: FAILED after {ms} ms\n{err_for(lb)}"

    res = await asyncio.gather(*[one(lb, fn) for lb, fn in items])
    head = f"READ TEST (image {len(b) // 1024} KB, {'small copy' if small else 'full size'})\n\n"
    await client.send_message("me", (head + "\n\n".join(res))[:4000])

@client.on(events.NewMessage(chats="me"))
async def commands(event):
    t = (event.raw_text or "").strip()
    if t.lower() in ("readtest", "/readtest"):
        await do_readtest(event)
        return
    if not t.startswith("/"):
        return
    try:
        parts = t.split(None, 1)
        c = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        tokens = arg.replace("->", " ").replace(">", " ").replace(",", " ").split()
        if c == "/add":
            if len(tokens) != 2:
                msg = "Use: /add watching, target\nExample: /add algotradelab, algoswingtrade"
            else:
                w, g = norm(tokens[0]), norm(tokens[1])
                if any(r["watch"] == w and r["target"] == g for r in st["routes"]):
                    msg = "That route already exists.\n\n" + status_text()
                else:
                    st["routes"].append({"watch": w, "target": g})
                    await save()
                    msg = f"Added: {w} -> {g}\n\n" + status_text()
        elif c == "/remove":
            if not tokens:
                msg = "Use: /remove watching [target]"
            else:
                w = norm(tokens[0])
                g = norm(tokens[1]) if len(tokens) > 1 else None
                keep, gone = [], []
                for r in st["routes"]:
                    if (r["watch"] == w or w in r["watch"]) and (g is None or r["target"] == g):
                        gone.append(f"{r['watch']} -> {r['target']}")
                    else:
                        keep.append(r)
                st["routes"] = keep
                await save()
                msg = (f"Removed: {', '.join(gone)}" if gone else "Not found") + "\n\n" + status_text()
        elif c == "/addgroup":
            names = [norm(x) for x in arg.split(",") if x.strip()]
            if not names:
                msg = "Use: /addgroup channelname   (comments first under that channel's posts)"
            else:
                for n in names:
                    if n not in st["groups"]:
                        st["groups"].append(n)
                await save()
                msg = f"Added: {', '.join(names)}\n\n" + status_text()
        elif c == "/removegroup":
            n = norm(arg)
            keep = [g for g in st["groups"] if not (g == n or (n and n in g))]
            removed = len(st["groups"]) - len(keep)
            st["groups"] = keep
            await save()
            msg = ("Removed." if removed else "Not found.") + "\n\n" + status_text()
        elif c == "/clear":
            st["routes"] = []
            await save()
            msg = "Cleared all routes.\n\n" + status_text()
        elif c == "/run":
            st["mode"] = "on"
            await save()
            msg = "Bot is ON.\n\n" + status_text()
        elif c == "/close":
            st["mode"] = "off"
            await save()
            msg = "Bot is OFF (paused).\n\n" + status_text()
        elif c == "/ready":
            bad = await asyncio.to_thread(build_table)
            msg = ready_text(bad)
        elif c == "/dc":
            msg = await dc_report()
        elif c == "/ai":
            msg = await asyncio.to_thread(ai_test)
        elif c == "/exness":
            msg = await asyncio.to_thread(exness_test, (tokens[0] if tokens else "USTEC").upper())
        elif c == "/list":
            msg = status_text()
        else:
            msg = ("Commands: /add watching, target | /remove watching | /addgroup channel | "
                   "/removegroup channel | /clear | /run | /close | /list | /ready | /dc | /ai | "
                   "/exness USTEC | send an image with caption readtest")
    except Exception as e:
        msg = f"Error: {e}"
    await client.send_message("me", msg[:4000])

# ---------------- the answering handler (channel posts only) ----------------

async def resolve_discussion(chat, msg_id):
    try:
        inp = await client.get_input_entity(chat)
        r = await client(functions.messages.GetDiscussionMessageRequest(peer=inp, msg_id=msg_id))
        m = r.messages[0]
        cid = getattr(m.peer_id, "channel_id", None)
        grp = next((c for c in r.chats if c.id == cid), None)
        if grp is None:
            return None
        return utils.get_input_peer(grp), m.id
    except Exception as e:
        print("discussion lookup error:", e)
        return None

@client.on(events.NewMessage(incoming=True))
async def handler(event):
    t0 = time.time()
    if st["mode"] == "off":
        return
    if not (event.is_channel and not event.is_group):
        return
    lag = t0 - event.message.date.timestamp()
    chat = event.chat or await event.get_chat()
    name = ((getattr(chat, "title", "") or "") + " " + (getattr(chat, "username", "") or "")).lower()

    do_comment = bool(st["groups"] and any(g in name for g in st["groups"]))
    targets = []
    for r in st["routes"]:
        if r["watch"] in name and r["target"] not in targets:
            targets.append(r["target"])
    if not do_comment and not targets:
        return

    key = (chat.id, event.id)
    if key in seen:
        return
    if len(seen) > 4000:
        seen.clear()
    seen.add(key)

    disc = asyncio.create_task(resolve_discussion(chat, event.id)) if do_comment else None

    text = event.raw_text or ""
    q = text
    who = "-"
    t1 = time.time()
    has_image = bool(event.photo or (event.document and
                                     (event.document.mime_type or "").startswith("image/")))
    if has_image:
        b, mime, small = await fetch_image(event, True)
        t2 = time.time()
        parsed = None
        if b:
            raw, who = await asyncio.to_thread(ask, READ_SYSTEM, READ_PROMPT, (b, mime), READ_TOKENS)
            parsed = parse_read(raw)
            if parsed is None and small:
                b2, mime2, _ = await fetch_image(event, False)
                if b2:
                    raw, who = await asyncio.to_thread(
                        ask, READ_SYSTEM, READ_PROMPT, (b2, mime2), READ_TOKENS)
                    parsed = parse_read(raw)
        if parsed and parsed != "NONE":
            q = parsed
        elif "?" in text:
            q = text
        else:
            print("image read failed or no question; who:", who, "err:", LAST_ERR)
            seen.discard(key)
            return
    else:
        t2 = time.time()
        if not (ANSWER_ALL or "?" in text or PRICE_RE.search(text)):
            seen.discard(key)
            return
    t3 = time.time()

    answer = await asyncio.to_thread(answer_question, q)
    t4 = time.time()
    if not answer:
        print("no answer; err:", LAST_ERR)
        seen.discard(key)
        return
    answer = answer[:4000]

    d = None
    if disc is not None:
        try:
            d = await disc
        except Exception:
            d = None

    jobs = []
    if do_comment:
        if d:
            jobs.append(client.send_message(d[0], answer, reply_to=d[1]))
        else:
            jobs.append(client.send_message(chat, answer, comment_to=event.id))
    for g in targets:
        jobs.append(client.send_message(g, answer))
    res = await asyncio.gather(*jobs, return_exceptions=True)
    if do_comment and d and isinstance(res[0], Exception):
        print("fast comment failed, retrying normally:", res[0])
        try:
            await client.send_message(chat, answer, comment_to=event.id)
        except Exception as e:
            print("comment error:", e)
    elif do_comment and isinstance(res[0], Exception):
        print("comment error:", res[0])
    for r in res[1 if do_comment else 0:]:
        if isinstance(r, Exception):
            print("send error:", r)
    t5 = time.time()
    ms = int((t5 - t0) * 1000)
    steps = (f"image {int((t2 - t1) * 1000)} | read {int((t3 - t2) * 1000)} ({who}) | "
             f"answer {int((t4 - t3) * 1000)} | send {int((t5 - t4) * 1000)}")
    print(f"answered in {ms} ms [{steps}] post age {lag:.1f}s: {answer[:40]}")
    asyncio.create_task(client.send_message(
        "me", f"⏱ {name.strip()[:30]}: {ms} ms [{steps}] (post was {lag:.1f}s old) -> {answer[:60]}"))

async def main():
    await client.connect()
    if not await client.is_user_authorized():
        while True:
            print("SESSION INVALID or revoked: make a new SESSION_STRING in Colab "
                  "and update it in Render.")
            await asyncio.sleep(600)
    await load()
    if EXN_KEY and EXN_PRIV and EXN_ACC:
        try:
            await asyncio.to_thread(build_table)
        except Exception as e:
            print("first table build failed:", e)
    threading.Thread(target=warm_loop, daemon=True).start()
    try:
        await client.send_message("me", "✅ Bot started.\n" + status_text())
    except Exception as e:
        print("start message error:", e)
    await client.run_until_disconnected()

loop.run_until_complete(main())
