import hashlib, io, tarfile
import pytest
from micore_fuse.acquisition.backup import verify_archive

def archive(path, payload, digest=None):
    with tarfile.open(path,"w:gz") as t:
        for name,data in [("results/trace.npz",payload),("results/SHA256SUMS",
            ((digest or hashlib.sha256(payload).hexdigest())+"  ./trace.npz\n").encode())]:
            m=tarfile.TarInfo(name);m.size=len(data);t.addfile(m,io.BytesIO(data))

def test_verifies_all_members(tmp_path):
    p=tmp_path/"a.tar.gz";archive(p,b"raw")
    r=verify_archive(p,hashlib.sha256(p.read_bytes()).hexdigest())
    assert r["verified_members"]==1 and r["member_extensions"][".npz"]==1

def test_rejects_inner_and_outer_hash_mismatch(tmp_path):
    p=tmp_path/"a.tar.gz";archive(p,b"raw","0"*64)
    with pytest.raises(ValueError,match="inner"):
        verify_archive(p,hashlib.sha256(p.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match="outer"):
        verify_archive(p,"0"*64)
