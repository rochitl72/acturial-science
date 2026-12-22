"""Download the CAS Schedule P data (accident years 1998-2007) and verify its checksum."""
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "c704c6124864adc33e43e24906c5cefded638add"
URL = (f"https://raw.githubusercontent.com/casact/chainladder-python/{COMMIT}"
       "/chainladder/utils/data/clrd2025.csv")
SHA256 = "9fa35b8c3dc3b767f736368a6eb6303118de615747b16b89d8ee4495e9afad1e"
DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    content = urllib.request.urlopen(URL).read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("clrd2025.csv: checksum does not match")
    (DATA / "clrd2025.csv").write_bytes(content)
    print(f"saved clrd2025.csv ({len(content):,} bytes)")
