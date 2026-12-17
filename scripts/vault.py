#!/usr/bin/env python3
"""Keep this dashboard's data encrypted in its public repo.

    python3 scripts/vault.py open          # *.enc.json -> plain files (git-ignored) to read or edit
    python3 scripts/vault.py seal          # plain files -> *.enc.json, only where the content changed
    python3 scripts/vault.py run -- CMD    # run CMD but keep its normal output out of public CI logs

The key comes from $DASH_KEY (a repo secret on GitHub) or ~/.hubdash/dash_key on the Mac. It is
PBKDF2 of the hub password (see /gate.js in hlash99.github.io), so the password unlocks the page.
AES-256-CBC with HMAC-SHA256 over iv + ciphertext; the JSON is deflated first. Needs only openssl.
"""
import base64
import hashlib
import hmac
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("VAULT_ROOT") or Path(__file__).resolve().parent.parent)
FILES = ["data.json", "config.json"]


def keys():
    k = os.environ.get("DASH_KEY", "").strip()
    local = Path.home() / ".hubdash" / "dash_key"
    if not k and local.exists():
        k = local.read_text().strip()
    if not k:
        sys.exit("vault: no key ($DASH_KEY or ~/.hubdash/dash_key)")
    raw = base64.urlsafe_b64decode(k + "=" * (-len(k) % 4))
    if len(raw) != 32:
        sys.exit("vault: the key must be 32 bytes")
    return hashlib.sha256(raw + b"enc").digest(), hashlib.sha256(raw + b"mac").digest()


def aes(flag, enc, iv, data):
    return subprocess.run(["openssl", "enc", flag, "-aes-256-cbc", "-K", enc.hex(), "-iv", iv.hex()],
                          input=data, capture_output=True, check=True).stdout


def sealed(name):
    return ROOT / (name[:-len(".json")] + ".enc.json")


def decrypt(path, enc, mac):
    box = json.loads(path.read_text())
    iv, ct, tag = (base64.b64decode(box[k]) for k in ("iv", "ct", "mac"))
    if not hmac.compare_digest(hmac.new(mac, iv + ct, hashlib.sha256).digest(), tag):
        sys.exit(f"vault: {path.name} does not match this key")
    return zlib.decompress(aes("-d", enc, iv, ct), -15)


def write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def open_all():
    enc, mac = keys()
    for name in FILES:
        if sealed(name).exists():
            write(ROOT / name, decrypt(sealed(name), enc, mac))


def seal_all():
    enc, mac = keys()
    for name in FILES:
        src, dst = ROOT / name, sealed(name)
        if not src.exists():
            continue
        plain = src.read_bytes()
        json.loads(plain)                       # never publish a broken file
        if dst.exists() and decrypt(dst, enc, mac) == plain:
            continue
        z = zlib.compressobj(9, zlib.DEFLATED, -15)
        iv = os.urandom(16)
        ct = aes("-e", enc, iv, z.compress(plain) + z.flush())
        tag = hmac.new(mac, iv + ct, hashlib.sha256).digest()
        b64 = lambda b: base64.b64encode(b).decode()
        write(dst, (json.dumps({"v": 2, "iv": b64(iv), "mac": b64(tag), "ct": b64(ct)}) + "\n").encode())
        print(f"vault: sealed {dst.name}")


def run(cmd):
    """Output is public on GitHub: show only ::warning:: style lines (errors go to stderr as usual)."""
    r = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("::"):
            print(line)
    print(f"vault: {' '.join(cmd)} exited {r.returncode}")
    return r.returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["open"]:
        open_all()
    elif a[:1] == ["seal"]:
        seal_all()
    elif a[:2] == ["run", "--"] and a[2:]:
        sys.exit(run(a[2:]))
    else:
        sys.exit(__doc__)
