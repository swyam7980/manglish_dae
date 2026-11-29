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
        self.http = None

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

    def _call(self, chunk, tries=6):
        import deps_mt  # noqa: F401  (requests lives in .deps_mt)
        import requests
        self.http = self.http or requests.Session()
        for i in range(tries):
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
            except requests.RequestException:
                pass
            time.sleep(2 ** i)
        raise RuntimeError(f"{self.service}: request kept failing")
