"""Online Malayalam -> English translators, for measuring how far IndicTrans2 is from the commercial services.

    google: Google Cloud Translation v2 (NMT). Key in GOOGLE_TRANSLATE_KEY. First 500k characters a month free.
    azure:  Azure AI Translator v3. Key in AZURE_TRANSLATOR_KEY, region in AZURE_TRANSLATOR_REGION (e.g. centralindia).
            First 2M characters a month free on the F0 tier.

Keys are read from the environment or from secrets.env in the project folder (git-ignored) and never printed or written anywhere. Every translation is cached in
outputs/online_mt/<service>.json, so a sentence is paid for once; the cache also keeps a per-month character count,
and a call that would take a month past the service's free allowance stops before sending anything (raise the limit
with --max-month-chars when you mean to pay).
"""
import json
import os
import time
from datetime import date


from config import OUT_DIR, WORK

FREE_CHARS = {"google": 500_000, "azure": 2_000_000}
KEYS = {"google": ("GOOGLE_TRANSLATE_KEY",), "azure": ("AZURE_TRANSLATOR_KEY", "AZURE_TRANSLATOR_REGION")}
BATCH = {"google": 100, "azure": 100}
MAX_REQUEST_CHARS = {"google": 25_000, "azure": 45_000}
PER_MINUTE = {"azure": 30_000}  # Azure's free tier throttles at about 33,300 characters a minute


def load_secrets(path=None):
    """KEY=VALUE lines from secrets.env in the project folder (git-ignored) fill any key not already set."""
    path = path or WORK / "secrets.env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class BudgetError(RuntimeError):
    pass


class OnlineTranslator:
    def __init__(self, service, max_month_chars=None, source="ml", target="en"):
        if service not in FREE_CHARS:
            raise ValueError(service)
        load_secrets()
        missing = [k for k in KEYS[service] if not os.environ.get(k)]
        if missing:
            raise SystemExit(f"{service}: put {' and '.join(missing)} in secrets.env (see README) or set them in this terminal.")
        self.service, self.source, self.target = service, source, target
        self.limit = max_month_chars or FREE_CHARS[service]
        self.path = OUT_DIR / "online_mt" / f"{service}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"cache": {}, "usage": {}}
        self.http, self.sent = None, []

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.store, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def month(self):
        return date.today().strftime("%Y-%m")

    def used(self):
        return self.store["usage"].get(self.month, 0)

    def cost_of(self, texts):
        todo = {t for t in texts if t.strip() and t not in self.store["cache"]}
        return sum(len(t) for t in todo)

    def translate(self, texts, batch=None):
        todo = list(dict.fromkeys(t for t in texts if t.strip() and t not in self.store["cache"]))
        need = sum(len(t) for t in todo)
        if self.used() + need > self.limit:
            raise BudgetError(f"{self.service}: {need:,} new characters would take {self.month} to "
                              f"{self.used() + need:,}, over the limit {self.limit:,}. Nothing was sent.")
        k = 0
        while k < len(todo):
            chunk, size = [], 0
            while k < len(todo) and len(chunk) < BATCH[self.service] and size + len(todo[k]) <= MAX_REQUEST_CHARS[self.service]:
                chunk.append(todo[k])
                size += len(todo[k])
                k += 1
            if not chunk:  # one sentence longer than a request may hold
                chunk, size, k = [todo[k]], len(todo[k]), k + 1
            out = self._call(chunk)
            self.store["cache"].update(dict(zip(chunk, out)))
            self.store["usage"][self.month] = self.used() + size
            self._save()
        return [self.store["cache"].get(t, "") if t.strip() else "" for t in texts]

    def _pace(self, size):
        """Wait until sending `size` more characters keeps the last minute under the service's rate limit."""
        cap = PER_MINUTE.get(self.service)
        if not cap:
            return
        while True:
            now = time.monotonic()
            self.sent = [(t, n) for t, n in self.sent if now - t < 60]
            if not self.sent or sum(n for _, n in self.sent) + size <= cap:
                break
            time.sleep(max(0.5, 60 - (now - self.sent[0][0])))
        self.sent.append((time.monotonic(), size))

    def _call(self, chunk, tries=12):
        import deps_mt  # noqa: F401  (requests lives in .deps_mt)
        import requests
        self.http = self.http or requests.Session()
        self._pace(sum(len(t) for t in chunk))
        last = "no response"
        for i in range(tries):
            wait = min(60, 2 ** i)
            try:
                if self.service == "google":
                    r = self.http.post("https://translation.googleapis.com/language/translate/v2",
                                       headers={"X-Goog-Api-Key": os.environ["GOOGLE_TRANSLATE_KEY"]},
                                       json={"q": chunk, "source": self.source, "target": self.target,
                                             "format": "text", "model": "nmt"}, timeout=60)
                    if r.ok:
                        return [t["translatedText"] for t in r.json()["data"]["translations"]]
                else:
                    r = self.http.post("https://api.cognitive.microsofttranslator.com/translate",
                                       params={"api-version": "3.0", "from": self.source, "to": self.target},
                                       headers={"Ocp-Apim-Subscription-Key": os.environ["AZURE_TRANSLATOR_KEY"],
                                                "Ocp-Apim-Subscription-Region": os.environ["AZURE_TRANSLATOR_REGION"],
                                                "Content-Type": "application/json"},
                                       json=[{"Text": t} for t in chunk], timeout=60)
                    if r.ok:
                        return [t["translations"][0]["text"] for t in r.json()]
                if r.status_code in (400, 401, 403):  # bad key, API not enabled, or quota: retrying will not help
                    raise SystemExit(f"{self.service}: HTTP {r.status_code}: {r.text[:300]}")
                last = f"HTTP {r.status_code}"
                if r.status_code == 429:  # rate limited: wait as long as the service asks, at least a minute
                    wait = max(60, int(r.headers.get("Retry-After", "0") or 0))
            except requests.RequestException as e:
                last = type(e).__name__
            print(f"[{self.service}] {last}; retrying in {wait} s", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"{self.service}: request kept failing ({last})")
