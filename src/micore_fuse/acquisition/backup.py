"""Verify private archives in place without extracting, deserialising or uploading."""
import collections
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

def hash_stream(f):
    h=hashlib.sha256()
    while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def verify_archive(path, expected):
    path=Path(path)
    with path.open("rb") as f:actual=hash_stream(f)
    if actual!=expected:raise ValueError("outer SHA-256 mismatch")
    hashes={};manifest=None;prefix=None;extensions=collections.Counter()
    with tarfile.open(path,mode="r|gz") as t:
        for member in t:
            n=PurePosixPath(member.name)
            if n.is_absolute() or ".." in n.parts or not n.parts:raise ValueError("unsafe member")
            if member.isdir():continue
            if not member.isfile() or str(n) in hashes:raise ValueError("nonregular/duplicate member")
            f=t.extractfile(member)
            if n.name=="SHA256SUMS":
                if manifest is not None or member.size>5_000_000:raise ValueError("ambiguous manifest")
                manifest=f.read().decode("utf-8");prefix=n.parent
                continue
            hashes[str(n)]=hash_stream(f);extensions[n.suffix]+=1
    if manifest is None:raise ValueError("missing inner manifest")
    expected_members={}
    for line in manifest.splitlines():
        digest,name=line.split(maxsplit=1)
        rel=PurePosixPath(name.strip().lstrip("*"))
        if rel.is_absolute() or ".." in rel.parts or len(digest)!=64:raise ValueError("invalid inner manifest")
        key=str(prefix/rel)
        if key in expected_members:raise ValueError("duplicate inner manifest entry")
        expected_members[key]=digest
    if hashes!=expected_members:raise ValueError("inner manifest mismatch: missing, extra or altered member")
    return {"archive":path.name,"bytes":path.stat().st_size,"sha256":actual,
            "verified_members":len(hashes),"member_extensions":dict(extensions)}
