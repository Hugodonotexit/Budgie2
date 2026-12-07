"""Serving teachers to the training ranks: one server process per teacher GPU (or llama.cpp process), and in each
training rank a TeacherPool that splits every batch's rows across all the servers it can reach, in proportion to
their measured speed. TCP with the standard library's multiprocessing.connection (pickled messages, HMAC
authentication with a shared key); nothing beyond the standard library, numpy and the teacher's own framework.

Server, on the teacher's machine (the key is read from the environment, never from the command line):

    BUDGIE2_KD_AUTHKEY=... CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \\
        python kd/teacher_server.py serve --model Qwen/Qwen3.5-4B --quantize 8bit --host 0.0.0.0 --port 7341
    python kd/teacher_server.py serve --backend llamacpp --gguf .../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \\
        --n-cpu-moe 24 --host 0.0.0.0 --port 7341

Run as a file, the script loads only kd/, vocab_map.py, configuration_budgie2.py and tokenizer/*.npy from the
repository, so a server machine needs only those files and Python with numpy, torch and transformers
(kd/make_bundle.sh copies them).

Client, in each training rank (same BUDGIE2_KD_AUTHKEY):

    pool = TeacherPool([("second", 7341), ("localhost", 7342), ("third", 7341)])
    for batch, kd in prefetch(pool, batches, fraction=0.5):     # requests batch n + 1 while step n trains
        loss = model(**batch, kd_targets=to_torch(kd, device), kd_alpha=alpha).loss
        kd["teacher"]                                           # [B] which server scored each row (-1: none)

Messages: on connecting, the server sends ("hello", {"name": ...}). The client sends ("batch", request id, int32 ids
[B, T]) and gets ("result", request id, dict of numpy arrays, seconds) or ("error", request id, text, seconds), where
the dict holds ids int32 [B, T, k], logp fp16 [B, T, k], logp_rest fp16 [B, T], target_logp fp32 [B, T], valid bool
[B, T] (kd/teacher.py) and seconds is the teacher's compute time, from which the pool measures each server's tokens/s. A server runs requests
one at a time, in arrival order across all its clients, and skips those whose client has gone.

The throughput budget (teacher tokens/s against the trainer's) and the row fraction are worked out in
docs/distillation.md. `python kd/teacher_server.py bench` measures a teacher where it runs.
"""

if __name__ == "__main__" and not __package__:
    # Run as a file: make the repository root the package `budgie2` WITHOUT running its __init__ (which imports the
    # whole model), then run this module inside it. Its imports reach only configuration_budgie2 and vocab_map, so a
    # teacher machine needs neither the model's kernels nor its dependencies.
    import importlib.util, pathlib, runpy, sys
    _root = pathlib.Path(__file__).resolve().parents[1]
    _spec = importlib.util.spec_from_loader("budgie2", loader=None, is_package=True)
    sys.modules["budgie2"] = importlib.util.module_from_spec(_spec)
    sys.modules["budgie2"].__path__ = [str(_root)]
    runpy.run_module("budgie2.kd.teacher_server", run_name="__main__", alter_sys=True)
    sys.exit(0)

import argparse
import collections
import math
import os
import queue
import socket
import threading
import time
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, Listener, answer_challenge, deliver_challenge, wait

import numpy as np

from ..configuration_budgie2 import DOC_START_ID

AUTHKEY_ENV = "BUDGIE2_KD_AUTHKEY"
DEFAULT_PORT = 7341


def authkey_from_env():
    """The shared key (bytes) from BUDGIE2_KD_AUTHKEY; the server unpickles what clients send, so it must not run
    without one."""
    key = os.environ.get(AUTHKEY_ENV)
    if not key:
        raise RuntimeError(f"set {AUTHKEY_ENV} to the same secret on the teacher servers and every training rank")
    return key.encode()


class TeacherServer:
    """Accepts any number of clients and runs their requests through `teacher` (a callable: int32 ids [B, T] -> dict
    of numpy arrays, e.g. Teacher.numpy) one at a time, oldest first. serve_forever() blocks; close() (from another
    thread) stops it and drops every connection. `name` is sent to each client for its logs."""

    def __init__(self, teacher, address, authkey, name="teacher", max_queue=64):
        self.teacher, self.authkey, self.name = teacher, authkey, name
        self.listener = Listener(address, authkey=authkey)
        self.address = self.listener.address
        self.work = queue.Queue(max_queue)
        self.conns = set()
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.served = 0                      # requests answered, for logging
        self.worker = threading.Thread(target=self._worker, daemon=True, name="teacher-worker")

    def _worker(self):
        while not self.stopping.is_set():
            try:
                conn, send_lock, req, ids = self.work.get(timeout=0.2)
            except queue.Empty:
                continue
            with self.lock:
                gone = conn not in self.conns
            if gone:                          # its client left; it sends the request again when it reconnects
                continue
            t = time.perf_counter()
            try:
                reply = ("result", req, self.teacher(ids))
            except Exception as exc:          # a bad request (or an OOM) fails that request, not the server
                reply = ("error", req, f"{type(exc).__name__}: {exc}")
            reply += (time.perf_counter() - t,)
            try:
                with send_lock:
                    conn.send(reply)
                self.served += 1
            except (OSError, EOFError):
                pass

    def _reader(self, conn):
        send_lock = threading.Lock()
        try:
            with send_lock:
                conn.send(("hello", {"name": self.name}))
            while not self.stopping.is_set():
                msg = conn.recv()
                if msg[0] == "batch":
                    self.work.put((conn, send_lock, msg[1], np.asarray(msg[2])))
                elif msg[0] == "close":
                    break
        except (OSError, EOFError):
            pass
        finally:
            with self.lock:
                self.conns.discard(conn)
            conn.close()

    def serve_forever(self):
        self.worker.start()
        while not self.stopping.is_set():
            try:
                conn = self.listener.accept()
            except (OSError, EOFError, AuthenticationError):   # a failed handshake (wrong key), or the listener closed
                continue
            if self.stopping.is_set():
                conn.close()
                break
            with self.lock:
                self.conns.add(conn)
            threading.Thread(target=self._reader, args=(conn,), daemon=True, name="teacher-reader").start()

    def close(self, timeout=60.0):
        """Stops serving: no new connections, every client dropped, the worker thread joined (up to `timeout` s)."""
        self.stopping.set()
        try:                                  # wake the accept() that serve_forever is blocked in: a bare connection,
            socket.create_connection(self.address, timeout=2.0).close()    # no handshake (that would wait for an accept
        except OSError:                   # loop that may already have seen `stopping` and left)
            pass
        self.listener.close()
        with self.lock:
            for conn in list(self.conns):   # end each reader's recv(); the reader then closes its connection
                _shutdown(conn)
        if self.worker.is_alive():           # let a teacher call in progress finish before the process may exit
            self.worker.join(timeout)


def _shutdown(conn):
    """Shut a connection's socket down from another thread, which makes a recv() blocked on it return."""
    try:
        with socket.socket(fileno=os.dup(conn.fileno())) as sock:
            sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class TeacherError(RuntimeError):
    """The server failed a request (the message says why)."""


def tune_socket(sock, keepalive=(10, 5, 3), user_timeout=60.0):
    """Keepalive probes (idle s, interval s, count) and, where the platform has it, TCP_USER_TIMEOUT on a socket, so that a
    peer that vanished without a FIN or RST breaks the connection in about idle + interval * count seconds instead of
    never (a blocked send or recv then raises OSError)."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    idle, interval, count = keepalive
    for name, value in (("TCP_KEEPIDLE", idle), ("TCP_KEEPINTVL", interval), ("TCP_KEEPCNT", count),
                        ("TCP_USER_TIMEOUT", int(user_timeout * 1000))):
        if hasattr(socket, name):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), int(value))


class TeacherClient:
    """A connection to one teacher server.

    submit(ids) sends a request and returns its ticket at once (it blocks only while `depth` requests are already
    outstanding); result(ticket) waits for the answer; ready(ticket) says whether it is there; cancel(ticket) forgets
    a request. A background thread owns the connection: it connects (retrying every `retry` s), sends, receives, and
    after a dropped connection reconnects and sends every unanswered request again, so a restarted server is picked
    up without the caller noticing more than the delay. result() raises TimeoutError after `timeout` s (None: wait
    forever) and TeacherError if the server failed the request.

    A server that dies without closing its connection (power cut, cable, a frozen machine) is noticed by TCP keepalive
    probes (`keepalive` = idle s, interval s, count: 10, 5, 3 = about 25 s) and TCP_USER_TIMEOUT (`user_timeout`, s: unsent
    data unacknowledged that long drops the connection); a connect to a machine that is off gives up after
    `connect_timeout` s instead of the operating system's two minutes. Then the thread reconnects as for any drop.

    For the pool: `connected`, the server's `name`, `rate`, a running average of its tokens/s from the compute times it
    reports (None until the first answer), and `last_progress`, when it last answered (or became busy, or connected)."""

    def __init__(self, address, authkey=None, depth=2, retry=2.0, timeout=900.0, connect_timeout=5.0, keepalive=(10, 5, 3),
                 user_timeout=60.0):
        self.address, self.authkey = tuple(address), authkey or authkey_from_env()
        self.connect_timeout, self.keepalive, self.user_timeout = connect_timeout, keepalive, user_timeout
        self.depth, self.retry, self.timeout = int(depth), float(retry), timeout
        self.cv = threading.Condition()
        self.pending = collections.OrderedDict()   # ticket -> ids, until answered
        self.outbox = collections.deque()          # tickets to send on the current connection
        self.results = {}
        self.next_ticket = 0
        self.closed = False
        self.failed = None                         # why the client gave up (a rejected key), raised by result()
        self.connected = False
        self.name = None
        self.rate = None                           # tokens/s, exponential moving average
        self.last_progress = time.monotonic()
        self.connects = 0                          # successful connections, for logging (> 1: it reconnected)
        self._drop = False                         # reset() asks the thread to drop the connection
        self.thread = threading.Thread(target=self._run, daemon=True, name="teacher-client")
        self.thread.start()

    def submit(self, ids):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        with self.cv:
            while len(self.pending) >= self.depth and not self.closed:
                self.cv.wait()
            if self.closed:
                raise TeacherError(self.failed or "TeacherClient is closed")
            ticket = self.next_ticket
            self.next_ticket += 1
            if not self.pending:                   # idle until now: the wait for an answer starts here
                self.last_progress = time.monotonic()
            self.pending[ticket] = ids
            self.outbox.append(ticket)
        return ticket

    def ready(self, ticket):
        with self.cv:
            return ticket in self.results

    def result(self, ticket, timeout=False):
        """The answer to `ticket` (timeout: seconds, None = forever, default the client's)."""
        timeout = self.timeout if timeout is False else timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.cv:
            while ticket not in self.results:
                if self.failed:
                    raise TeacherError(self.failed)
                left = None if deadline is None else deadline - time.monotonic()
                if self.closed or (left is not None and left <= 0):
                    raise TimeoutError(f"no teacher result for request {ticket} from {self.address}")
                self.cv.wait(left)
            kind, value = self.results.pop(ticket)
        if kind == "error":
            raise TeacherError(value)
        return value

    def cancel(self, ticket):
        """Forget a request: it is not sent again, and its answer, if it comes, is dropped."""
        with self.cv:
            self.pending.pop(ticket, None)
            self.results.pop(ticket, None)
            self.cv.notify_all()

    def reset(self):
        """Drop the current connection (a server that stopped answering); the thread then reconnects."""
        self._drop = True

    def __call__(self, ids):
        """Teacher outputs for ids [B, T], waiting for them."""
        return self.result(self.submit(ids))

    def _open(self):
        """What Client(address, authkey) does (the same handshake order), with a connect timeout and keepalive on the socket."""
        sock = socket.create_connection(self.address, timeout=self.connect_timeout)
        sock.settimeout(None)
        try:
            tune_socket(sock, self.keepalive, self.user_timeout)
            conn = Connection(sock.detach())
        except BaseException:
            sock.close()
            raise
        try:
            answer_challenge(conn, self.authkey)
            deliver_challenge(conn, self.authkey)
        except BaseException:
            conn.close()
            raise
        return conn

    def _connect(self):
        while not self.closed:
            try:
                conn = self._open()
                if not conn.poll(30):
                    raise EOFError("no hello from the server")
                kind, info = conn.recv()
            except (OSError, EOFError):
                time.sleep(self.retry)
                continue
            except AuthenticationError as exc:     # retrying cannot help
                with self.cv:
                    self.failed, self.closed = f"teacher server {self.address} rejected the key: {exc}", True
                    self.cv.notify_all()
                return None
            with self.cv:                          # a fresh connection: everything unanswered goes again, in order
                self.outbox = collections.deque(self.pending)
                self.connects += 1
                self.name, self.connected, self._drop = info.get("name"), True, False
                self.last_progress = time.monotonic()
            return conn
        return None

    def _received(self, kind, ticket, value, seconds):
        with self.cv:
            ids = self.pending.pop(ticket, None)
            self.last_progress = time.monotonic()
            if ids is not None:
                self.results[ticket] = (kind, value)
                if kind == "result" and seconds > 0:
                    rate = ids.size / seconds
                    self.rate = rate if self.rate is None else 0.7 * self.rate + 0.3 * rate
            self.cv.notify_all()

    def _run(self):
        conn = None
        while not self.closed:
            try:
                if conn is None:
                    conn = self._connect()
                    if conn is None:
                        break
                if self._drop:
                    raise EOFError("reset")
                while True:
                    with self.cv:
                        ticket = self.outbox.popleft() if self.outbox else None
                        ids = self.pending.get(ticket) if ticket is not None else None
                    if ticket is None:
                        break
                    if ids is not None:
                        conn.send(("batch", ticket, ids))
                if wait([conn], timeout=0.005):
                    self._received(*conn.recv())
            except (OSError, EOFError):
                with self.cv:
                    self.connected = False
                    self.cv.notify_all()
                if conn is not None:
                    conn.close()
                conn = None
                time.sleep(self.retry)
        with self.cv:
            self.connected = False
        if conn is not None:
            try:
                conn.send(("close",))
            except (OSError, EOFError):
                pass
            conn.close()

    def close(self):
        """Stops the background thread and closes the connection; unanswered requests are dropped."""
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.thread.join(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Part:
    """Rows [start, stop) of a pool request, sent to member `member` as that member's `ticket` (member None: not
    sent yet, no server was up); `errors`: how many servers have failed these rows so far."""

    def __init__(self, start, stop, member=None, ticket=None, errors=0):
        self.start, self.stop, self.member, self.ticket, self.errors = start, stop, member, ticket, errors
        self.sent = time.monotonic()
        self.value = None


class TeacherPool:
    """The teacher servers one training rank uses, behind the TeacherClient interface (submit / result / depth), so
    prefetch() takes either.

    submit(ids [B, T]) splits the rows into one contiguous block per connected server, sized in proportion to each
    server's measured tokens/s (rows split by largest remainder; a server not yet measured counts as the mean of the
    measured ones), so all blocks take about as long. result() collects the blocks into one teacher result and adds
    "teacher" [B] int16, the index in `members` of the server that scored each row (-1: none).

    A server that drops out (its connection breaks, or it has work and has not answered for stall_limit() seconds: a hung
    process or machine) loses its unanswered blocks to the servers still up; one that comes back, or a new one added
    with add(), gets rows from the next request on. If no server is up for wait_for_teacher seconds, the rows still
    unscored come back with valid False, so the trainer goes on with the next-token loss alone; so do rows that
    max_errors servers in a row failed (the last error is in stats()). Servers may run different teachers (results with
    different k are padded to the largest)."""

    def __init__(self, addresses, authkey=None, depth=2, retry=2.0, wait_for_teacher=60.0, stall_seconds=300.0,
                 max_errors=3, stall_floor=45.0, stall_factor=8.0, stall_unmeasured=120.0):
        self.authkey = authkey or authkey_from_env()
        self.depth, self.retry = int(depth), float(retry)
        self.wait_for_teacher, self.stall_seconds, self.max_errors = wait_for_teacher, stall_seconds, max_errors
        self.stall_floor, self.stall_factor, self.stall_unmeasured = stall_floor, stall_factor, stall_unmeasured
        self.members = []
        self.rows_served = []                      # rows scored by each member, for logging
        self.rows_dropped = 0                      # rows that got no teacher at all
        self.last_live = time.monotonic()          # when a server was last up (or the pool was made): an outage is timed from here
        self.last_error = None
        for a in addresses:
            self.add(a)

    def add(self, address):
        """Start using another server (it may come up later: the client keeps trying). Returns its member index."""
        # A member may hold several blocks of every request in flight (re-split blocks too): no submit may block.
        self.members.append(TeacherClient(address, self.authkey, depth=4 * self.depth + 8, retry=self.retry, timeout=None))
        self.rows_served.append(0)
        return len(self.members) - 1

    def retire(self, member):
        """Stop using member `member` for good (e.g. the student has caught up with that teacher: its held-out CE is
        at or below the teacher's); its rows go to the others from the next request on."""
        self.members[member].close()

    def _live(self, exclude=()):
        live = [i for i, m in enumerate(self.members) if m.connected and not m.closed and i not in exclude]
        if live:
            self.last_live = time.monotonic()
        return live

    def _rates(self, members):
        known = [self.members[i].rate for i in members if self.members[i].rate]
        default = sum(known) / len(known) if known else 1.0
        return [self.members[i].rate or default for i in members]

    def split(self, rows, members):
        """rows split over `members` in proportion to their rates: [(member, count)], counts summing to rows."""
        rates = self._rates(members)
        share = [rows * r / sum(rates) for r in rates]
        counts = [int(s) for s in share]
        for j in sorted(range(len(members)), key=lambda j: counts[j] - share[j])[:rows - sum(counts)]:
            counts[j] += 1
        return [(m, c) for m, c in zip(members, counts) if c]

    def _send(self, ids, start, stop, exclude=(), errors=0):
        """Parts covering rows [start, stop), sent to the live members (one unsent part when none is up)."""
        live = self._live(exclude) or self._live()
        if not live:
            return [_Part(start, stop, errors=errors)]
        parts = []
        for m, count in self.split(stop - start, live):
            ticket = self.members[m].submit(ids[start:start + count])
            parts.append(_Part(start, start + count, m, ticket, errors))
            start += count
        return parts

    def submit(self, ids):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        return {"ids": ids, "parts": self._send(ids, 0, len(ids)), "since": time.monotonic()}

    def _stalled(self, m):
        if not m.connected:
            return True
        if time.monotonic() - m.last_progress > self.stall_limit(m):
            m.reset()                              # it stopped answering: reconnect it from scratch
            return True
        return False

    def stall_limit(self, m):
        """Seconds a member may hold work without answering before it counts as hung: stall_factor times the time its
        outstanding tokens take at its measured rate (at least stall_floor; stall_unmeasured before it has answered
        once), never more than stall_seconds. A dead machine thus costs a minute or so, not the full five."""
        with m.cv:
            tokens = sum(ids.size for ids in m.pending.values())
        wait_s = max(self.stall_floor, self.stall_factor * tokens / m.rate) if m.rate else self.stall_unmeasured
        return min(self.stall_seconds, wait_s)

    def result(self, request):
        ids, parts = request["ids"], request["parts"]
        B, T = ids.shape
        done = []
        while parts:
            still = []
            for part in parts:
                m = self.members[part.member] if part.member is not None else None
                if m is not None and m.ready(part.ticket):
                    try:
                        part.value = m.result(part.ticket)
                        done.append(part)
                        self.rows_served[part.member] += part.stop - part.start
                    except TeacherError as exc:    # that server failed it: try the others, a few times
                        self.last_error = f"{m.name or m.address}: {exc}"
                        if part.errors + 1 >= self.max_errors:
                            done.append(part)
                        else:
                            still += self._send(ids, part.start, part.stop, (part.member,), part.errors + 1)
                elif m is not None and not self._stalled(m):
                    still.append(part)
                elif m is not None:
                    m.cancel(part.ticket)
                    still += self._send(ids, part.start, part.stop, (part.member,), part.errors)
                elif self._live():
                    still += self._send(ids, part.start, part.stop, (), part.errors)
                elif time.monotonic() - self.last_live > self.wait_for_teacher:
                    done.append(part)              # no teacher anywhere for that long: these rows go without (and so do the
                                                   # next requests at once until a server is back: not a wait per request)
                else:
                    still.append(part)
            parts = still
            if parts:
                time.sleep(0.002)
        self.rows_dropped += sum(p.stop - p.start for p in done if p.value is None)
        return self._assemble(done, B, T)

    def _assemble(self, parts, B, T):
        k = max([p.value["ids"].shape[-1] for p in parts if p.value is not None] or [1])
        out = empty_targets(B, T, k)
        for p in parts:
            if p.value is None:
                continue
            kp = p.value["ids"].shape[-1]
            rows = slice(p.start, p.stop)
            out["ids"][rows, :, :kp], out["logp"][rows, :, :kp] = p.value["ids"], p.value["logp"]
            out["logp_rest"][rows], out["valid"][rows] = p.value["logp_rest"], p.value["valid"]
            if "target_logp" in p.value:
                out["target_logp"][rows] = p.value["target_logp"]
            out["teacher"][rows] = p.member
        return out

    def stats(self):
        """{"members": one dict per member (address, name, connected, tokens/s, rows scored), "rows_dropped": rows
        that got no teacher, "last_error"}."""
        members = [{"address": m.address, "name": m.name, "connected": m.connected, "tokens_per_s": m.rate,
                    "rows": n} for m, n in zip(self.members, self.rows_served)]
        return {"members": members, "rows_dropped": self.rows_dropped, "last_error": self.last_error}

    def close(self):
        for m in self.members:
            m.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def empty_targets(B, T, k):
    """A teacher result with no usable position: zero ids, -inf log-probabilities, target_logp NaN, valid False,
    teacher -1."""
    return {"ids": np.zeros((B, T, k), np.int32), "logp": np.full((B, T, k), -np.inf, np.float16),
            "logp_rest": np.zeros((B, T), np.float16), "target_logp": np.full((B, T), np.nan, np.float32),
            "valid": np.zeros((B, T), bool), "teacher": np.full(B, -1, np.int16)}


def kd_rows(batch_size, fraction, step):
    """The rows of step `step`'s batch that get distillation targets when the teachers can only keep up with a
    fraction of them: ceil(fraction * batch_size) consecutive rows, starting where the previous step's stopped
    (so every row position takes its turn). An int64 array; all rows at fraction >= 1."""
    n = min(batch_size, math.ceil(fraction * batch_size)) if fraction > 0 else 0
    return (step * n + np.arange(n)) % batch_size


def kd_row_fraction(teacher_tokens_per_s, train_tokens_per_s):
    """The largest row fraction the teachers sustain: their combined tokens/s over the trainer's (all ranks), at
    most 1."""
    return min(1.0, teacher_tokens_per_s / train_tokens_per_s)


def full_targets(targets, rows, batch_size):
    """A teacher result for the selected rows -> one for the whole batch: the other rows get no usable position
    (empty_targets), so the student trains them with the next-token loss alone."""
    T, k = targets["ids"].shape[1:]
    full = empty_targets(batch_size, T, k)
    if "teacher" not in targets:                   # a single TeacherClient: member 0
        targets = dict(targets, teacher=np.zeros(len(rows), np.int16))
    for name, x in full.items():
        if name in targets:
            x[rows] = targets[name]
    return full


def prefetch(client, batches, fraction=1.0, ids_of=lambda batch: batch["input_ids"]):
    """Yields (batch, teacher targets for the whole batch, or None when no row of it was picked) for each batch of
    the iterable `batches`, keeping client.depth requests in flight: the teachers work on batch n + 1 (and later)
    while the trainer computes step n. `client` is a TeacherPool or a TeacherClient. ids_of(batch) gives the [B, T]
    Budgie ids (numpy or torch); only the rows kd_rows picks are sent."""
    inflight = collections.deque()
    it = iter(batches)
    step = 0

    def send():
        nonlocal step
        batch = next(it, None)
        if batch is None:
            return False
        ids = ids_of(batch)
        ids = ids.cpu().numpy() if hasattr(ids, "cpu") else np.asarray(ids)
        rows = kd_rows(ids.shape[0], fraction, step)
        step += 1
        inflight.append((batch, rows, ids.shape[0], client.submit(ids[rows]) if len(rows) else None))
        return True

    while len(inflight) < client.depth and send():
        pass
    while inflight:
        batch, rows, B, ticket = inflight.popleft()
        result = client.result(ticket) if ticket is not None else None
        send()
        yield batch, (full_targets(result, rows, B) if result is not None else None)


CACHE_ENV = "BUDGIE2_KD_CACHE"                  # an offline cache directory (kd/cache.py) to read targets from
CACHE_FALLBACK_ENV = "BUDGIE2_KD_CACHE_FALLBACK"  # "live" (default): uncached rows go to the teachers; "none"


def make_client(kd_cfg):
    """The trainer's KD client (train/distill.py calls module.make_client(stage.kd)): a TeacherPool over
    kd_cfg.addresses ("host:port" strings), or, when kd_cfg.cache_dir or $BUDGIE2_KD_CACHE names an offline cache,
    a kd.cache.CachedTeacher reading it, with that pool as the fallback for uncached rows unless kd_cfg.cache_fallback
    or $BUDGIE2_KD_CACHE_FALLBACK is "none" (then uncached rows train on the next-token loss alone).
    kd_cfg.live_fraction (default 1): the share of uncached rows sent to the live teachers."""
    addresses = []
    for a in getattr(kd_cfg, "addresses", ()) or ():
        host, _, port = str(a).rpartition(":")
        if not host or not port:
            raise ValueError(f"KD teacher addresses must be host:port, not {a!r}")
        addresses.append((host, int(port)))
    cache_dir = getattr(kd_cfg, "cache_dir", None) or os.environ.get(CACHE_ENV)
    fallback = getattr(kd_cfg, "cache_fallback", None) or os.environ.get(CACHE_FALLBACK_ENV, "live")
    if fallback not in ("live", "none"):
        raise ValueError(f"cache_fallback must be 'live' or 'none', not {fallback!r}")
    if not cache_dir:
        if not addresses:
            raise ValueError("KD is enabled but names neither teacher servers (addresses) nor a cache (cache_dir)")
        return TeacherPool(addresses)
    from .cache import CacheReader, CachedTeacher
    live = TeacherPool(addresses) if addresses and fallback == "live" else None
    return CachedTeacher(CacheReader(cache_dir), live, live_fraction=getattr(kd_cfg, "live_fraction", 1.0))


def bench(teacher, batch, seq, reps, seed=0):
    """Teacher tokens/s on random Budgie ids (content does not change the cost): the whole call (forward, head,
    mapping, top-k, copy to the host). Returns a dict; peak_gib is the torch GPU peak where that applies."""
    import torch

    g = np.random.default_rng(seed)
    ids = g.integers(0, DOC_START_ID, size=(batch, seq), dtype=np.int64)    # ordinary (kept Qwen) tokens
    ids[:, 0] = DOC_START_ID                                                 # a document start, as in training
    teacher.numpy(ids[:1, :min(seq, 256)])            # warm-up (kernel compilation, allocator)
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        teacher.numpy(ids)
    seconds = time.perf_counter() - t
    return {"tokens_per_s": batch * seq * reps / seconds, "seconds_per_call": seconds / reps,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if gpu else 0.0}


def teacher_ce(teacher, ids, batch=4):
    """The teacher's mean next-token loss (nats) over Budgie's vocabulary on student ids [N, T], over the positions
    it may be used at (valid): what the stop rule compares the student's held-out CE with (kd/schedule.py). Returns
    (CE, positions)."""
    total, count = 0.0, 0
    for r in range(0, len(ids), batch):
        out = teacher.numpy(ids[r:r + batch])
        t = out["target_logp"][out["valid"]].astype(np.float64)
        total, count = total - t.sum(), count + t.size
    return total / max(count, 1), count


def load_teacher(a):
    """The teacher the command line asks for (an object with .numpy(ids) and .name)."""
    import torch

    if a.backend == "llamacpp":
        from .teacher_llamacpp import LlamaCppTeacher
        cpu_moe = -1 if a.cpu_moe else a.n_cpu_moe
        return LlamaCppTeacher(a.gguf, k=a.k, lib=a.lib, n_ctx=a.n_ctx, n_batch=a.n_batch, cpu_moe=cpu_moe,
                               cpu_tensors=tuple(a.cpu_tensors.split(",")) if a.cpu_tensors else (),
                               n_threads=a.threads, map_device=a.map_device)
    from .teacher import Teacher
    return Teacher(a.model, a.device, getattr(torch, a.dtype), a.k, a.tokens_per_forward, a.head_chunk,
                   quantize=a.quantize)


def main(argv=None):
    from .teacher import DEFAULT_TEACHER
    from .teacher_llamacpp import DEFAULT_GGUF, DEFAULT_LIB

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("serve", "bench", "ce", "ppl"),
                   help="ce: the teacher's CE on --ids (for the stop rule); ppl: llama-perplexity's number (llamacpp)")
    p.add_argument("--backend", default="hf", choices=("hf", "llamacpp"))
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve other machines")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--name", default=None, help="what clients log for this server (default: model and host)")
    p.add_argument("--event-file", default=None, help="serve: append a line here when the server starts listening")
    p.add_argument("--batch", type=int, default=4, help="bench: rows per call")
    p.add_argument("--seq", type=int, default=4096, help="bench: tokens per row")
    p.add_argument("--reps", type=int, default=3, help="bench: timed calls")
    p.add_argument("--ids", default=None, help="ce: a .npy of Budgie ids [N, T] (the student's held-out rows)")
    hf = p.add_argument_group("hf backend (transformers)")
    hf.add_argument("--model", default=DEFAULT_TEACHER)
    hf.add_argument("--device", default="cuda:0", help="within CUDA_VISIBLE_DEVICES (set CUDA_DEVICE_ORDER=PCI_BUS_ID)")
    hf.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    hf.add_argument("--quantize", default=None, choices=("8bit",), help="bitsandbytes LLM.int8 weights")
    hf.add_argument("--tokens-per-forward", type=int, default=16384)
    hf.add_argument("--head-chunk", type=int, default=1024)
    ll = p.add_argument_group("llamacpp backend")
    ll.add_argument("--gguf", default=DEFAULT_GGUF, help="first shard of a split model")
    ll.add_argument("--lib", default=None, help=f"libllama.so (default ${'BUDGIE2_LLAMA_LIB'} or {DEFAULT_LIB})")
    ll.add_argument("--n-cpu-moe", type=int, default=0, help="experts of the first N layers in CPU RAM")
    ll.add_argument("--cpu-moe", action="store_true", help="every layer's experts in CPU RAM")
    ll.add_argument("--cpu-tensors", default="per_layer_token_embd", help="comma-separated regexes kept in CPU RAM")
    ll.add_argument("--n-ctx", type=int, default=4096, help="longest row")
    ll.add_argument("--n-batch", type=int, default=1024, help="positions per llama.cpp call (logits [n, vocab] fp32)")
    ll.add_argument("--threads", type=int, default=None)
    ll.add_argument("--map-device", default=None, help="torch device of the vocabulary mapping (default cuda:0 or cpu)")
    ll.add_argument("--text", default=None, help="ppl: the text file")
    a = p.parse_args(argv)
    authkey = authkey_from_env() if a.command == "serve" else None
    t = time.time()
    teacher = load_teacher(a)
    print(f"loaded {teacher.name} in {time.time() - t:.0f} s", flush=True)
    if a.command == "ppl":
        from .teacher_llamacpp import perplexity
        with open(a.text, encoding="utf-8") as f:
            ppl, n, seconds = perplexity(teacher.llama, f.read(), a.n_ctx)
        print(f"PPL {ppl:.4f} over {n} scored tokens ({a.n_ctx}-token chunks, second halves), "
              f"{seconds:.2f} s per chunk", flush=True)
        return
    if a.command == "ce":
        ids = np.load(a.ids)
        t = time.perf_counter()
        ce, n = teacher_ce(teacher, ids, a.batch)
        print(f"{teacher.name}: CE {ce:.4f} nats over {n:,} positions of {a.ids} ({time.perf_counter() - t:.0f} s)",
              flush=True)
        return
    if a.command == "bench":
        r = bench(teacher, a.batch, a.seq, a.reps)
        print(f"{teacher.name}: batch {a.batch} x {a.seq}: {r['tokens_per_s']:,.0f} tokens/s "
              f"({r['seconds_per_call']:.2f} s per call), torch GPU peak {r['peak_gib']:.2f} GiB", flush=True)
        return
    name = a.name or f"{teacher.name}@{socket.gethostname()}"
    server = TeacherServer(teacher.numpy, (a.host, a.port), authkey, name=name)
    print(f"serving {name} on {server.address}", flush=True)
    append_event(a.event_file, f"ready: serving {name} on port {server.address[1]}")
    run_until_interrupted(server)


def append_event(path, text):
    """One timestamped line appended to `path` (None: nothing), e.g. a file on another machine's share; a path that cannot be
    written is reported and ignored (serving goes on)."""
    if path:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        except OSError as exc:
            print(f"cannot write {path}: {exc}", flush=True)


def run_until_interrupted(server):
    """serve_forever() until Ctrl-C. It runs on a thread of its own: on Windows a blocking accept() is not interrupted by
    Ctrl-C, a main thread that sleeps in short joins is."""
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="teacher-accept")
    thread.start()
    try:
        while thread.is_alive():
            thread.join(0.5)
    except KeyboardInterrupt:
        server.close()


if __name__ == "__main__":
    main()
