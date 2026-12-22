"""Download freMTPL2 from the CASdatasets repository and verify its checksum."""
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "a609b07b3a72acde087e2aba54544f5ad30fbb79"
BASE = f"https://raw.githubusercontent.com/dutangc/CASdatasets/{COMMIT}/data/"
FILES = {
    "freMTPL2freq.rda": "82c8598513d9fa78226b6c7d271a9940eca4b8083e9e32320a75d377bdfe15a3",
    "freMTPL2sev.rda": "78e6e5016ae046603b37e88ff8ad8ca327f5d59f827c1f75d140388de09b14b3",
}
DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        content = urllib.request.urlopen(BASE + name).read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise SystemExit(f"{name}: checksum does not match")
        (DATA / name).write_bytes(content)
        print(f"saved {name} ({len(content):,} bytes)")
