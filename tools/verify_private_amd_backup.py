"""Verify supplied private archive/checksum pair(s); output only counts and hashes."""
import argparse,json
from pathlib import Path
from micore_fuse.acquisition.backup import verify_archive

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",nargs="+",type=Path)
    args=p.parse_args()
    print(json.dumps([verify_archive(f,Path(str(f)+".sha256").read_text().split()[0])
                      for f in args.archives],indent=2))
if __name__=="__main__":main()
