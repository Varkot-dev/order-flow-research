"""Shared helpers for free-data fetchers. Public data only; generic User-Agent."""
import json, time, urllib.request, urllib.error

UA = "research-data-scout/1.0 (generic academic client)"

def get(url, retries=4, pause=0.5, raw=False, timeout=60):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
            time.sleep(pause)
            return b if raw else json.loads(b)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (404, 403):
                raise
            time.sleep(2 ** i)
        except Exception as e:
            last = e
            time.sleep(2 ** i)
    raise last


class PoliteClient:
    """Rate-limited JSON client. Public endpoints only, no credentials.

    min_interval caps the request rate (0.2 s = 5 req/s max). A 429 or 5xx is
    retried with backoff; Retry-After or x-ratelimit-reset is honoured when the
    server sends it. Every request and every 429 is counted in self.stats so the
    caller can report rate-limit behaviour.
    """

    def __init__(self, min_interval=0.2, max_retries=8, timeout=60, max_interval=2.0):
        self.base_interval = min_interval
        self.min_interval = min_interval
        self.max_interval = max_interval
        self._ok_streak = 0
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0
        self.stats = {"requests": 0, "http_429": 0, "http_5xx": 0, "retries": 0,
                      "backoff_seconds": 0.0, "last_headers": {}}

    def _wait(self, seconds):
        if seconds > 0:
            time.sleep(seconds)

    def get_json(self, url):
        last_exc = None
        for attempt in range(self.max_retries + 1):
            gap = self.min_interval - (time.monotonic() - self._last)
            self._wait(gap)
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            self._last = time.monotonic()
            self.stats["requests"] += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read()
                    self.stats["last_headers"] = {k.lower(): v for k, v in r.headers.items()
                                                  if k.lower().startswith("x-ratelimit") or k.lower() == "retry-after"}
                self._ok_streak += 1
                if self._ok_streak >= 25 and self.min_interval > self.base_interval:
                    self.min_interval = max(self.base_interval, self.min_interval * 0.8)
                    self._ok_streak = 0
                return json.loads(body)
            except urllib.error.HTTPError as e:
                last_exc = e
                if e.code == 429:
                    self.stats["http_429"] += 1
                    self._ok_streak = 0
                    # adaptive: slow the request rate after each 429, recover slowly on success
                    self.min_interval = min(self.max_interval, max(self.min_interval * 1.5, self.base_interval))
                    self.stats["min_interval_now"] = round(self.min_interval, 3)
                    wait = self._retry_after(e)
                elif 500 <= e.code < 600:
                    self.stats["http_5xx"] += 1
                    wait = 2 ** attempt
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_exc = e
                wait = 2 ** attempt
            if attempt == self.max_retries:
                break
            wait = max(wait, 0.5 * 2 ** attempt)
            self.stats["retries"] += 1
            self.stats["backoff_seconds"] += wait
            self._wait(wait)
        raise RuntimeError(f"giving up after {self.max_retries} retries: {url}: {last_exc}")

    @staticmethod
    def _retry_after(e):
        ra = e.headers.get("Retry-After") if e.headers else None
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
        reset = e.headers.get("x-ratelimit-reset") if e.headers else None
        if reset:
            try:
                return float(reset)
            except ValueError:
                pass
        return 1.0
