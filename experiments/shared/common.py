import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(8*1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(p):
    return Path(p).read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


def atomic(p, write):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".partial")
    write(tmp)
    os.replace(tmp, p)


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save(p, data):
    atomic(p, lambda t: t.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                indent=2, sort_keys=True)+"\n", encoding="utf-8"))


def lines(p, records):
    def writer(t):
        with t.open("w", encoding="utf-8",newline="\n") as f:
            for x in records:
                f.write(encode(x)+"\n")
    atomic(p, writer)


def records(p):
    with Path(p).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def lock(path, data):
    if path.exists():
        require(load(path) == data, f"Protocol changed: {path}. Use another --work directory.")
    else:
        save(path, data)


def log(*args):
    print(*args,flush=True)
