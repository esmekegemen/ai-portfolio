"""Download and verify the seven public inputs in the selected work directory."""

from pathlib import Path
from urllib.request import Request, urlopen
from shutil import copyfileobj
from hashlib import sha256
import os

D = Path(os.environ.get("FLUENCY_WORK", Path(__file__).resolve().parent / "work"))
D.mkdir(exist_ok=True, parents=True)
google = "https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/"
wiki = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/"
github = "https://raw.githubusercontent.com/thelexiconlab/whats-in-my-cluster/b801ccc7dfe871cd27c1bdb1c13d28130100ed52/"
files = {
    "wiki1.parquet": wiki + "train-00001-of-00002.parquet",
    "participant.csv": github + "forager_test/data/fluency_lists/reed_animals_RTs.csv",
    "rater.csv": "https://osf.io/download/kxcjh/",
    "wiki0.parquet": wiki + "train-00000-of-00002.parquet",
    "model.safetensors": google + "model.safetensors",
    "vocab.txt": google + "vocab.txt",
    "numberbatch.gz": "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz",
}
if __name__ == "__main__":
    for f, url in files.items():
        path = D / f
        tmp = path.with_suffix(".part")
        if not path.exists():
            with (
                urlopen(
                    Request(url, headers={"User-Agent": "fluency-course-research"}),
                    timeout=120,
                ) as r,
                tmp.open("wb") as out,
            ):
                copyfileobj(r, out)
            tmp.replace(path)
        h = sha256()
        with path.open("rb") as r:
            for block in iter(lambda: r.read(1 << 20), b""):
                h.update(block)
        expected = dict(
            line.rstrip().split("  ", 1)[::-1]
            for line in (Path(__file__).parent / "checksums.txt").read_text().splitlines()
        )
        if h.hexdigest() != expected[f]:
            raise ValueError("Source revision changed: " + f)
        print(f, "verified")
