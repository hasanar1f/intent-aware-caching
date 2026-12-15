from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import numpy as np
from scipy.special import erfc

from iac.data import DEFAULT_SESSION_TIMEOUT_S
from iac.policy import (
    DEFAULT_HORIZON_S,
    DEFAULT_SHRINKAGE,
    DEFAULT_UPDATE_INTERVAL_S,
    DEFAULT_WINDOW,
    MEDIAN_RULE,
    IACPolicy,
)
from iac.stats import OnlineReuseStats, ReuseStats

ROOT = 0
LPC_DECAY_SCALE = 0.01
_EMPTY = np.zeros(0, dtype=np.int32)


@dataclass
class Workload:
    tokens: list[np.ndarray]
    arrival: np.ndarray
    turn: np.ndarray
    conv_id: np.ndarray
    intents: list[str]
    intent: np.ndarray
    lpc: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.tokens)


def make_workload(tokens, arrival, turn, conv_id, labels, lpc=None) -> Workload:
    order = np.argsort(np.asarray(arrival, dtype=np.float64), kind="stable")
    labels = [str(labels[i]) for i in order]
    intents = sorted(set(labels))
    index = {label: i for i, label in enumerate(intents)}
    return Workload(
        tokens=[np.asarray(tokens[i], dtype=np.int32) for i in order],
        arrival=np.asarray(arrival, dtype=np.float64)[order],
        turn=np.asarray(turn, dtype=np.int32)[order],
        conv_id=np.asarray([str(conv_id[i]) for i in order], dtype=object),
        intents=intents,
        intent=np.array([index[label] for label in labels], dtype=np.int32),
        lpc=None if lpc is None else np.asarray(lpc, dtype=np.float64)[order],
    )


def common_prefix_len(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    neq = a[:n] != b[:n]
    i = int(neq.argmax())
    return i if neq[i] else n


class RadixTree:
    FIELDS = {"last_access": np.float64, "intent": np.int32, "turn": np.int32, "lpc": np.float64}

    def __init__(self, capacity_hint: int = 1024):
        n = max(16, capacity_hint)
        self.parent = np.full(n, -1, dtype=np.int64)
        self.lock = np.zeros(n, dtype=np.int32)
        self.size = np.zeros(n, dtype=np.int64)
        self.seq = np.zeros(n, dtype=np.int64)
        self.leaf = np.zeros(n, dtype=bool)
        self.data = {name: np.zeros(n, dtype=dtype) for name, dtype in self.FIELDS.items()}
        self.keys: list[np.ndarray] = [_EMPTY]
        self.children: list[dict[int, int]] = [{}]
        self.n = 1
        self.cached_tokens = 0
        self._clock = 0

    def _grow(self) -> None:
        n = 2 * len(self.parent)
        for name in ("parent", "lock", "size", "seq", "leaf"):
            old = getattr(self, name)
            new = np.full(n, -1, dtype=old.dtype) if name == "parent" else np.zeros(n, dtype=old.dtype)
            new[: len(old)] = old
            setattr(self, name, new)
        for name, old in self.data.items():
            new = np.zeros(n, dtype=old.dtype)
            new[: len(old)] = old
            self.data[name] = new

    def _new_node(self, parent: int, key: np.ndarray) -> int:
        if self.n == len(self.parent):
            self._grow()
        node = self.n
        self.n += 1
        self.keys.append(key)
        self.children.append({})
        self.parent[node] = parent
        self.size[node] = len(key)
        self.children[parent][int(key[0])] = node
        return node

    def touch(self, node: int) -> None:
        self._clock += 1
        self.seq[node] = self._clock

    def _split(self, child: int, at: int) -> int:
        key = self.keys[child]
        node = self._new_node(int(self.parent[child]), key[:at])
        for arr in self.data.values():
            arr[node] = arr[child]
        self.lock[node] = self.lock[child]
        self.keys[child] = key[at:]
        self.size[child] = len(key) - at
        self.parent[child] = node
        self.children[node][int(key[at])] = child
        return node

    def match(self, key: np.ndarray) -> tuple[int, list[int]]:
        node, pos, path = ROOT, 0, []
        while pos < len(key):
            child = self.children[node].get(int(key[pos]))
            if child is None:
                break
            self.touch(child)
            ckey = self.keys[child]
            m = common_prefix_len(ckey, key[pos : pos + len(ckey)])
            if m < len(ckey):
                child = self._split(child, m)
                self.touch(child)
                path.append(child)
                pos += m
                break
            path.append(child)
            pos += m
            node = child
        return pos, path

    def insert_leaf(self, parent: int, key: np.ndarray) -> int:
        node = self._new_node(parent, key)
        self.leaf[parent] = False
        self.leaf[node] = True
        self.cached_tokens += len(key)
        self.touch(node)
        return node

    def _delete_leaf(self, node: int) -> int:
        parent = int(self.parent[node])
        del self.children[parent][int(self.keys[node][0])]
        self.cached_tokens -= int(self.size[node])
        self.leaf[node] = False
        self.keys[node] = _EMPTY
        if parent != ROOT and not self.children[parent]:
            self.leaf[parent] = True
        return parent

    def evict(self, num_tokens: int, priority) -> int:
        n = self.n
        cand = np.flatnonzero(self.leaf[:n] & (self.lock[:n] == 0))
        if num_tokens <= 0 or cand.size == 0:
            return 0
        comps = [np.asarray(c) for c in priority(cand)] + [self.seq[cand]]
        order = np.lexsort(comps[::-1])
        cols = [c[order] for c in comps]
        ranked = cand[order]
        pushed: list[tuple[tuple, int]] = []
        freed, i = 0, 0
        while freed < num_tokens:
            take_ranked = i < len(ranked)
            if pushed and take_ranked:
                take_ranked = tuple(c[i] for c in cols) < pushed[0][0]
            if take_ranked:
                node = int(ranked[i])
                i += 1
            elif pushed:
                node = heapq.heappop(pushed)[1]
            else:
                break
            freed += int(self.size[node])
            parent = self._delete_leaf(node)
            if self.leaf[parent] and self.lock[parent] == 0:
                key = tuple(c[0] for c in priority(np.array([parent]))) + (self.seq[parent],)
                heapq.heappush(pushed, (key, parent))
        return freed


class LRU:
    name = "lru"

    def bind(self, workload: Workload) -> None:
        pass

    def on_arrival(self, req: int, now: float) -> None:
        pass

    def priority(self, tree: RadixTree, ids: np.ndarray, now: float):
        return (tree.data["last_access"][ids],)


class LPC:
    name = "lpc"

    def __init__(self, decay_scale: float = LPC_DECAY_SCALE):
        self.decay_scale = decay_scale

    def bind(self, workload: Workload) -> None:
        if workload.lpc is None:
            raise ValueError("the lpc policy needs per-request lpc scores")

    def on_arrival(self, req: int, now: float) -> None:
        pass

    def priority(self, tree: RadixTree, ids: np.ndarray, now: float):
        s = tree.data["lpc"][ids]
        sd = s * np.exp(-self.decay_scale * np.maximum(0.0, now - tree.data["last_access"][ids]))
        den = sd + 1.0 - s
        return (np.divide(sd, den, out=np.ones_like(sd), where=den > 0.0),)


class _Tag(NamedTuple):
    intent: str
    turn: int
    timestamp: float


def _lognormal_sf(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.log(x) - mu) / (np.where(sigma > 0, sigma, 1.0) * math.sqrt(2.0))
    sf = np.where(sigma > 0, 0.5 * erfc(z), (x < np.exp(mu)).astype(np.float64))
    return np.where(x > 0, sf, 1.0)


class IAC:
    name = "iac"

    def __init__(
        self,
        prior: Optional[ReuseStats] = None,
        horizon: float = MEDIAN_RULE,
        shrinkage: float = DEFAULT_SHRINKAGE,
        window: int = DEFAULT_WINDOW,
        update_interval: float = DEFAULT_UPDATE_INTERVAL_S,
        session_timeout: float = DEFAULT_SESSION_TIMEOUT_S,
    ):
        stats = OnlineReuseStats(window, update_interval, session_timeout, shrinkage, prior)
        self.policy = IACPolicy(stats, horizon=horizon)
        self.stats = stats

    def bind(self, workload: Workload) -> None:
        self._workload = workload
        self._turns = int(workload.turn.max(initial=0)) + 1
        self._table = np.full((3, len(workload.intents) * self._turns), np.nan)
        self._snapshot = self.stats.snapshot

    def on_arrival(self, req: int, now: float) -> None:
        w = self._workload
        conv, turn = w.conv_id[req], int(w.turn[req])
        parent = f"{conv}#{turn - 1}" if turn > 1 else ""
        self.stats.observe(f"{conv}#{turn}", parent, _Tag(w.intents[w.intent[req]], turn, float(w.arrival[req])), now)
        if self.stats.snapshot is not self._snapshot:
            self._snapshot = self.stats.snapshot
            self._table.fill(np.nan)

    def _dist(self, tree: RadixTree, ids: np.ndarray) -> np.ndarray:
        state = tree.data["intent"][ids].astype(np.int64) * self._turns + tree.data["turn"][ids]
        out = np.take(self._table, state, axis=1)
        missing = np.isnan(out[0])
        if missing.any():
            intents = self._workload.intents
            for s in np.unique(state[missing]).tolist():
                self._table[:, s] = self.policy.lookup(intents[s // self._turns], s % self._turns)
            out = np.take(self._table, state, axis=1)
        return out

    def priority(self, tree: RadixTree, ids: np.ndarray, now: float):
        p, mu, sigma = self._dist(tree, ids)
        age = np.maximum(0.0, now - tree.data["last_access"][ids])
        if self.policy.horizon <= 0:
            return ((age < np.exp(mu)).astype(np.float64), p, tree.size[ids])
        s_now = _lognormal_sf(age, mu, sigma)
        s_later = _lognormal_sf(age + self.policy.horizon, mu, sigma)
        den = (1.0 - p) + p * s_now
        reuse = np.divide(p * (s_now - s_later), den, out=np.zeros_like(den), where=den > 0.0)
        return (reuse, tree.size[ids])


def simulate(workload: Workload, policy, capacity: int) -> float:
    longest = max((len(t) for t in workload.tokens), default=0)
    if longest > capacity:
        raise ValueError(f"capacity {capacity} is below the longest request ({longest} tokens)")
    tree = RadixTree(capacity_hint=2 * len(workload) + 2)
    policy.bind(workload)
    d = tree.data
    hits = total = 0
    for i, prompt in enumerate(workload.tokens):
        now = float(workload.arrival[i])
        policy.on_arrival(i, now)
        matched, path = tree.match(prompt)
        hits += max(0, min(matched, len(prompt) - 1))
        total += len(prompt)
        tree.lock[path] += 1
        need = tree.cached_tokens + len(prompt) - matched - capacity
        if need > 0:
            tree.evict(need, lambda ids: policy.priority(tree, ids, now))
        full = (
            path + [tree.insert_leaf(path[-1] if path else ROOT, prompt[matched:])] if matched < len(prompt) else path
        )
        tree.lock[path] -= 1
        if full:
            nodes = np.array(full)
            d["last_access"][nodes] = now
            d["intent"][nodes] = workload.intent[i]
            d["turn"][nodes] = workload.turn[i]
            if workload.lpc is not None and not np.isnan(workload.lpc[i]):
                d["lpc"][nodes] = np.maximum(d["lpc"][nodes], workload.lpc[i])
            for node in full:
                tree.touch(node)
    return hits / total if total else 0.0


def run(
    workload: Workload,
    policy: str,
    capacity: int,
    prior: Optional[ReuseStats] = None,
    horizon: float = DEFAULT_HORIZON_S,
    **iac_args,
) -> float:
    if policy == "lru":
        return simulate(workload, LRU(), capacity)
    if policy == "lpc":
        return simulate(workload, LPC(), capacity)
    if policy == "iac":
        return simulate(workload, IAC(prior, MEDIAN_RULE, **iac_args), capacity)
    if policy == "iac-horizon":
        return simulate(workload, IAC(prior, horizon, **iac_args), capacity)
    raise ValueError(f"unknown policy {policy!r}")


POLICIES: Sequence[str] = ("lru", "lpc", "iac", "iac-horizon")
