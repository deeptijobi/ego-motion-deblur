"""
Download the TartanAir V1 zips we use (Hard, left camera, image + depth) from the AirLab
server (anonymous) and unzip into <root>/data.

  python aicr/download_tartanair.py <project_root> [--envs a b c]

Each zip is one stream since the server returns 412 for ranged requests. Already finished
zips are skipped. Extracted files get the current mtime, which is what we want on scratch.
"""
import argparse
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore import UNSIGNED
from botocore.client import Config

ENDPOINT = ("https://airlab-cloud.andrew.cmu.edu:8080/swift/v1/"
            "AUTH_ac8533a83cff4d48bc8c608ad222d330")
ENVS = ["japanesealley", "carwelding", "office", "hospital", "abandonedfactory"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--envs", nargs="+", default=ENVS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    zips = os.path.join(args.root, "data_zips")
    data = os.path.join(args.root, "data")
    os.makedirs(zips, exist_ok=True)
    os.makedirs(data, exist_ok=True)
    client = boto3.client("s3", endpoint_url=ENDPOINT,
                          config=Config(signature_version=UNSIGNED))
    keys = [f"{e}/Hard/{t}_left.zip" for e in args.envs for t in ("depth", "image")]

    def fetch(key):
        dst = os.path.join(zips, key.replace("/", "_"))
        size = client.head_object(Bucket="tartanair", Key=key)["ContentLength"]
        if not (os.path.exists(dst) and os.path.getsize(dst) == size):
            body = client.get_object(Bucket="tartanair", Key=key)["Body"]
            with open(dst + ".part", "wb") as f:
                for chunk in body.iter_chunks(chunk_size=8 << 20):
                    f.write(chunk)
            if os.path.getsize(dst + ".part") != size:
                raise RuntimeError(f"{key}: incomplete download")
            os.replace(dst + ".part", dst)
        print(f"downloaded {key} ({size / 1e9:.2f} GB)", flush=True)
        return dst

    with ThreadPoolExecutor(args.workers) as ex:
        paths = list(ex.map(fetch, keys))

    for p in paths:
        with zipfile.ZipFile(p) as z:
            z.extractall(data)
        print(f"unzipped {os.path.basename(p)}", flush=True)
    print("DOWNLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
