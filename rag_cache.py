import os
import time
import hashlib
import pickle
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
import atexit


class RAGCache:
    def __init__(
        self,
        cache_dir: str = "./cache",
        ttl_seconds: int = 86400,
        max_entries: int = 1000,
    ):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        self.ttl = ttl_seconds
        self.max_entries = max_entries

        # caches store key -> (value, ts)
        self.embedding_cache: Dict[str, Tuple[Any, float]] = {}
        self.retrieval_cache: Dict[str, Tuple[Any, float]] = {}
        self.response_cache: Dict[str, Tuple[Any, float]] = {}
        self.cross_cache: Dict[str, Tuple[Any, float]] = {}

        # hit/miss counters
        self.stats = {
            "embedding_hits": 0,
            "embedding_misses": 0,
            "retrieval_hits": 0,
            "retrieval_misses": 0,
            "response_hits": 0,
            "response_misses": 0,
            "cross_hits": 0,
            "cross_misses": 0,
        }

        self._lock = Lock()

        # load persisted caches
        self._load_from_disk()
        # ensure caches persist on normal interpreter shutdown
        try:
            atexit.register(self.save_to_disk)
        except Exception:
            pass

    def _key(self, s: str) -> str:
        return hashlib.md5(s.lower().strip().encode()).hexdigest()

    def _prune(self, cache: Dict[str, Tuple[Any, float]]):
        # remove expired entries
        now = time.time()
        keys = list(cache.keys())
        for k in keys:
            _, ts = cache.get(k, (None, 0))
            if now - ts > self.ttl:
                del cache[k]

        # enforce max entries (LRU-ish by timestamp)
        if len(cache) > self.max_entries:
            # sort by ts ascending and remove oldest
            items = sorted(cache.items(), key=lambda kv: kv[1][1])
            for k, _ in items[: len(cache) - self.max_entries]:
                cache.pop(k, None)

    def cache_embedding(self, query: str, embedding: List[float]):
        k = self._key(query)
        with self._lock:
            self.embedding_cache[k] = (embedding, time.time())
            self._prune(self.embedding_cache)

    def get_cached_embedding(self, query: str) -> Optional[List[float]]:
        k = self._key(query)
        entry = self.embedding_cache.get(k)
        if entry:
            value, ts = entry
            if time.time() - ts <= self.ttl:
                self.stats["embedding_hits"] += 1
                return value
            else:
                # expired
                with self._lock:
                    self.embedding_cache.pop(k, None)
        self.stats["embedding_misses"] += 1
        return None

    def cache_retrieval(self, query: str, documents: Any):
        k = self._key(query)
        with self._lock:
            self.retrieval_cache[k] = (documents, time.time())
            self._prune(self.retrieval_cache)

    def get_cached_retrieval(self, query: str) -> Optional[Any]:
        k = self._key(query)
        entry = self.retrieval_cache.get(k)
        if entry:
            value, ts = entry
            if time.time() - ts <= self.ttl:
                self.stats["retrieval_hits"] += 1
                return value
            else:
                with self._lock:
                    self.retrieval_cache.pop(k, None)
        self.stats["retrieval_misses"] += 1
        return None

    def cache_response(self, query: str, context_hash: str, response: str):
        k = self._key(query + "::" + context_hash)
        with self._lock:
            self.response_cache[k] = (response, time.time())
            self._prune(self.response_cache)

    def get_cached_response(self, query: str, context_hash: str) -> Optional[str]:
        k = self._key(query + "::" + context_hash)
        entry = self.response_cache.get(k)
        if entry:
            value, ts = entry
            if time.time() - ts <= self.ttl:
                self.stats["response_hits"] += 1
                return value
            else:
                with self._lock:
                    self.response_cache.pop(k, None)
        self.stats["response_misses"] += 1
        return None

    def cache_cross(self, key: str, value: Any):
        k = self._key(key)
        with self._lock:
            self.cross_cache[k] = (value, time.time())
            self._prune(self.cross_cache)

    def get_cached_cross(self, key: str) -> Optional[Any]:
        k = self._key(key)
        entry = self.cross_cache.get(k)
        if entry:
            value, ts = entry
            if time.time() - ts <= self.ttl:
                self.stats["cross_hits"] += 1
                return value
            else:
                with self._lock:
                    self.cross_cache.pop(k, None)
        self.stats["cross_misses"] += 1
        return None

    def clear_cache(self, cache_type: str = "all"):
        with self._lock:
            if cache_type in ("all", "embedding"):
                self.embedding_cache.clear()
            if cache_type in ("all", "retrieval"):
                self.retrieval_cache.clear()
            if cache_type in ("all", "response"):
                self.response_cache.clear()
            if cache_type in ("all", "cross"):
                self.cross_cache.clear()

    def get_cache_stats(self) -> Dict[str, Any]:
        return {
            "embedding_size": len(self.embedding_cache),
            "retrieval_size": len(self.retrieval_cache),
            "response_size": len(self.response_cache),
            "cross_size": len(self.cross_cache),
            **self.stats,
        }

    def _persist_path(self, name: str) -> str:
        return os.path.join(self.cache_dir, f"{name}.pkl")

    def save_to_disk(self):
        with self._lock:
            try:
                with open(self._persist_path("embedding"), "wb") as f:
                    pickle.dump(self.embedding_cache, f)
                with open(self._persist_path("retrieval"), "wb") as f:
                    pickle.dump(self.retrieval_cache, f)
                with open(self._persist_path("response"), "wb") as f:
                    pickle.dump(self.response_cache, f)
                with open(self._persist_path("cross"), "wb") as f:
                    pickle.dump(self.cross_cache, f)
            except Exception:
                pass

    def _load_from_disk(self):
        with self._lock:
            try:
                p = self._persist_path("embedding")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        self.embedding_cache = pickle.load(f)
            except Exception:
                self.embedding_cache = {}

            try:
                p = self._persist_path("retrieval")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        self.retrieval_cache = pickle.load(f)
            except Exception:
                self.retrieval_cache = {}

            try:
                p = self._persist_path("response")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        self.response_cache = pickle.load(f)
            except Exception:
                self.response_cache = {}

            try:
                p = self._persist_path("cross")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        self.cross_cache = pickle.load(f)
            except Exception:
                self.cross_cache = {}

    def shutdown(self):
        # Persist caches to disk
        try:
            self.save_to_disk()
        except Exception:
            pass
