"""Download the authors' released CSVs at a fixed commit and check their SHA-256.

The CSVs contain harmful prompts and model outputs, so they are not committed to this
repository (see .gitignore). Nothing in results/ contains text from them.
"""
import hashlib
import urllib.request

from common import DATA

REPO = "https://raw.githubusercontent.com/SchwinnL/LLMJudgeReliability"
COMMIT = "ca08b287afc57381d657d649eff50273cf80bb10"  # 8 Nov 2026
FILES = {
    "a_coinflip_judge_data.csv": "9a14155ecca058264fbce0ec1b53277d46d6cc37578aac82796ba942a0c95aed",
    "ReliableBench.csv": "ae38017cf54ae637fcba6f85a4cdc36058807081083f0e6c7fadabdb7f25455c",
    "JudgeStressTest.csv": "a09b17d1aae29231bd41f4e7c8b9d083698443cc0c0cb4398409ced73c39c13b",
}


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(f"{REPO}/{COMMIT}/{name}", path)
        got = sha256(path)
        if got != digest:
            raise SystemExit(f"{name}: checksum {got} does not match the pinned {digest}")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
