# Private AMD recovery audit — 20 December 2026

Recovered the original user-uploaded FAST and Dense V2 archives and their
original checksum sidecars from private saved files. They already constitute
off-instance private preservation for those exact archive bytes. No archive,
weights, raw prediction traces, credentials or local storage identifiers are
published here. The read-only verification tool compared outer hashes and all
regular archive members against embedded SHA256SUMS, without deserialising
checkpoints or extracting files.

| Archive | Bytes | Verified inner members | NPZ | PT | Joblib |
|---|---:|---:|---:|---:|---:|
| micore_fast_results.tar.gz | 53,022,718 | 323 | 134 | 13 | 0 |
| micore_dense_v2_results.tar.gz | 476,901,355 | 337 | 151 | 10 | 30 |

Both outer checksums match supplied sidecars:
- FAST: `f69cf200c3a532387b4a2f2612cfcf54f258c1649c44f04e6fe5a1fcc602950c`
- Dense V2: `9e6f37ceb6eb61c99e69a065c4c86d16f992918c460205d3ecd0e8f46c15c851`

Dense V2's recovered archive traverses completely and its embedded checksum
manifest matches all 337 listed members, resolving the prior truncated-copy
concern for this exact saved archive. Verification does not show that every
campaign job ran successfully or that all intended artifacts existed when
the archive was created.

The full V3/V3.1/V4/V5/V6 checkpoint/trace archives were not located in the
saved files search; the uploaded compact metric archives and public Git
archives remain preserved. The complete all-version raw backup gate stays
open. Do not claim checkpoint-level reproduction of protected V6.
Use `python tools/verify_private_amd_backup.py <private-archive> ...` on
additional archive/checksum pairs without moving private contents into Git.
