import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
# the repository that contains this folder (YCODE_KAGGLE_RUN/..), unless YCODE_REPO points elsewhere
repo = os.environ.get("YCODE_REPO") or str(HERE.parent.parent)
if (Path(repo) / "ycode" / "lm" / "train.py").is_file():
    sys.path.insert(0, repo)
    os.environ["YCODE_REPO"] = repo


def _extract_tokenizer() -> None:
    """The production tokenizer (8192 tokens) is stored inside the shipped v4 checkpoint's index; extract it once."""
    target = Path(tempfile.gettempdir()) / "ycode_test_tokenizer.json"
    os.environ.setdefault("YCODE_TEST_TOKENIZER", str(target))
    if target.is_file():
        return
    index = Path(repo) / "models" / "ycode-lm-v4" / "model.pt"
    if not index.is_file():
        return
    try:
        import torch

        from ycode.lm.tokenizer import BPETokenizer

        payload = torch.load(index, map_location="cpu", weights_only=True)
        BPETokenizer.from_dict(payload["tokenizer"]).save(target)
    except Exception:  # noqa: BLE001 - tests that need it are skipped instead
        pass


_extract_tokenizer()
