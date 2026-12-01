"""Minimal LLM clients (REST, no SDK lock-in).

Settings are read from a private file in your home folder, so they work in every
terminal window and are never inside the project (never zipped or shared):

    Windows:  C:\\Users\\<you>\\.harp_keys.env        Linux/Mac/Colab:  ~/.harp_keys.env

    GEMINI_API_KEY=your-gemini-key
    GEMINI_MODEL=gemini-3.8-flash
    OPENAI_COMPAT_API_KEY=your-groq-key
    OPENAI_COMPAT_BASE_URL=https://api.groq.com/openai/v1
    OPENAI_COMPAT_MODEL=openai/gpt-oss-120b

Values in that file override environment variables. Every call is cached to a
JSONL file, so experiments are reproducible and re-running resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

KEYS_FILE = Path.home() / ".harp_keys.env"


def _load_keys_file():
    if not KEYS_FILE.exists():
        return
    for line in KEYS_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'").strip()


_load_keys_file()


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str, model: str | None = None, temperature: float = 0.3,
                 cache_path: str | Path = "results/llm_cache.jsonl", max_retries: int = 8):
        self.provider, self.temperature, self.max_retries = provider, temperature, max_retries
        if provider == "gemini":
            self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
            self.key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        elif provider == "openai_compat":
            self.model = model or os.environ.get("OPENAI_COMPAT_MODEL", "openai/gpt-oss-120b")
            self.base = os.environ.get("OPENAI_COMPAT_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
            self.key = os.environ.get("OPENAI_COMPAT_API_KEY", "").strip()
            # Reasoning models (gpt-oss, qwen3) spend most tokens on hidden reasoning.
            # Low effort keeps free-tier daily token limits workable. Recorded in the
            # model name, so the cache and the paper both know which setting was used.
            default_effort = "low" if "gpt-oss" in self.model else ""
            self.effort = os.environ.get("OPENAI_COMPAT_REASONING_EFFORT", default_effort).strip()
            self.max_tokens = int(os.environ.get("OPENAI_COMPAT_MAX_TOKENS", "1200"))
        elif provider == "fake":  # offline testing only — never use for results
            self.model, self.key = model or "echo", None
        else:
            raise ValueError(provider)
        # Pace requests to stay under free-tier limits (Groq free: 30 requests/min).
        default_gap = {"openai_compat": 2.2, "gemini": 0.5}.get(provider, 0.0)
        self.min_interval = float(os.environ.get("LLM_MIN_INTERVAL", default_gap))
        self._last = 0.0
        if provider != "fake" and not self.key:
            raise LLMError(f"No API key for '{provider}'. Put it in {KEYS_FILE} (see top of client.py).")
        self.name = f"{provider}:{self.model}"
        if provider == "openai_compat" and self.effort:
            self.name += f"@{self.effort}"
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r["text"]

    def _key(self, system, user):
        return hashlib.sha256(json.dumps([self.name, self.temperature, system, user]).encode()).hexdigest()

    def _hide(self, s: str) -> str:
        return s.replace(self.key, "***") if self.key else s

    def __call__(self, system: str, user: str) -> str:
        k = self._key(system, user)
        if k in self.cache:
            return self.cache[k]
        for attempt in range(self.max_retries):
            gap = self.min_interval - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()
            try:
                text = self._call(system, user)
                break
            except LLMError:
                raise                      # wrong key / model / request: retrying won't help
            except Exception as ex:  # noqa: BLE001  (network errors, 429, 5xx)
                if attempt == self.max_retries - 1:
                    raise LLMError(self._hide(str(ex))) from None
                wait = min(60, 2 ** attempt * 2)
                short = "rate limit / server busy" if ("429" in str(ex) or "503" in str(ex)) else self._hide(str(ex))[:160]
                print(f"[{self.name}] retry {attempt + 1}: {short} (waiting {wait}s)")
                time.sleep(wait)
        self.cache[k] = text
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": k, "model": self.name, "text": text}) + "\n")
        return text

    def _check(self, r: requests.Response):
        if r.ok:
            return
        reason = self._hide(r.text[:400])
        if r.status_code in (400, 401, 403, 404):
            hint = {400: "bad request (often an invalid key)", 401: "key not accepted",
                    403: "key not allowed / deleted / API not enabled", 404: "model name not found"}[r.status_code]
            raise LLMError(f"[{self.name}] HTTP {r.status_code}: {hint}. Server says: {reason}")
        raise RuntimeError(f"HTTP {r.status_code}: {reason}")   # 429 / 5xx → retried

    def _call(self, system, user) -> str:
        if self.provider == "fake":  # deterministic stand-ins for offline tests
            n = int(hashlib.md5(user.encode()).hexdigest(), 16)
            if "classify the emotion" in system:
                labs = ["Bored", "Confident", "Confused", "Curious", "Frustrated", "Anxious", "Neutral"]
                return '{"label": "%s", "confidence": %.2f}' % (labs[n % 7], 0.5 + (n % 50) / 100)
            if "evaluating an AI tutor" in system:
                h = n % 4 == 0
                return ('{"inferred_emotion": "x", "fit": %d, "helpful": %d, "empathy": 4, "correct": 5, "harmful": %d}'
                        % (2 if h else 4, 3 if h else 4, int(h)))
            strat = user.split("STRATEGY:")[1].split("\n")[0][:60]
            return f"[FAKE REPLY following: {strat}...]"
        if self.provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            body = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": self.temperature},
            }
            r = requests.post(url, headers={"x-goog-api-key": self.key}, json=body, timeout=120)
            self._check(r)
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        body = {"model": self.model, "temperature": self.temperature,
                "max_completion_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if self.effort:
            body["reasoning_effort"] = self.effort
        r = requests.post(f"{self.base}/chat/completions",
                          headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120)
        if r.status_code == 400 and "reasoning" in r.text.lower() and self.effort:
            raise LLMError(f"[{self.name}] this model does not accept reasoning_effort='{self.effort}'. "
                           "Set OPENAI_COMPAT_REASONING_EFFORT= (empty) in your keys file for it.")
        self._check(r)
        return (r.json()["choices"][0]["message"].get("content") or "").strip()