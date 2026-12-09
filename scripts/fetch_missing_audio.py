"""Fill missing SpeechOcean762 utterances from the corpus mirror."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import wave

ROOT = Path("inputs/speechocean762")
BASE = "https://raw.githubusercontent.com/jimbozhang/speechocean762/master"

def fetch(pair):
    uid, speaker = pair.split()
    relative = Path("WAVE", f"SPEAKER{speaker}", f"{uid}.WAV")
    path = ROOT / relative
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60",
                        f"{BASE}/{relative}", "-o", str(temp)], check=True)
        with wave.open(str(temp)) as audio:
            frames = audio.getnframes()
            if frames == 0 or len(audio.readframes(frames)) != frames * 2:
                raise ValueError(f"Incomplete audio: {uid}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

if __name__ == "__main__":
    pairs = []
    for split in ("train", "test"):
        pairs.extend(Path("inputs/meta", split, "utt2spk").read_text().splitlines())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, pairs))
