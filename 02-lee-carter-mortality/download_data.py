"""Download England and Wales male deaths and exposures and save them as a CSV file.

The figures come from the Human Mortality Database (HMD), as packaged in the R library
StMoMo. HMD asks users not to pass on copies, so the data is fetched and not stored here.
"""
import hashlib
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

COMMIT = "84805fb8bb8a2838cc794e15ad7de0f7df7fcbf4"
URL = f"https://raw.githubusercontent.com/amvillegas/StMoMo/{COMMIT}/data/EWMaleData.rda"
SHA256 = "c2395c580175d740022669f1f3fc380db9da05f412aa441aefbf913c2a7e62f2"
DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    content = urllib.request.urlopen(URL).read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("EWMaleData.rda: checksum does not match")
    (DATA / "EWMaleData.rda").write_bytes(content)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the R class has no Python equivalent
        raw = rdata.read_rda(DATA / "EWMaleData.rda")["EWMaleData"]
    age, year = np.meshgrid(raw["ages"].astype(int), raw["years"].astype(int), indexing="ij")
    table = pd.DataFrame({"year": year.ravel(), "age": age.ravel(),
                          "deaths": np.asarray(raw["Dxt"]).ravel(), "exposure": np.asarray(raw["Ext"]).ravel()})
    table.to_csv(DATA / "england_wales_males_1961_2011.csv", index=False)
    print(f"saved {len(table):,} rows")
