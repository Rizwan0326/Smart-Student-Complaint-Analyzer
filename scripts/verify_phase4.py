"""Run Phase 4 evaluation and project tests locally without contacting model hubs.

From the project root, run python -m scripts.verify_phase4.
The candidate report stays in .pytest_cache until it has been reviewed.
"""

import json
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def deny_network(event, args):
    if event in {
        "socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
        "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
    }:
        raise PermissionError("Network access is disabled in offline verification.")


def main():
    sys.addaudithook(deny_network)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.update(
        DATABASE_URL="sqlite:///:memory:",
        FLASK_ENV="testing",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TRANSFORMERS_OFFLINE="1",
        NLTK_DOWNLOAD="0",
        EMOTION_ALLOW_DOWNLOAD="0",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    cache = ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="phase4-", dir=cache))
    print("Verification directory", work, flush=True)
    # Resolve the local Sentence-BERT snapshot even when the Hub is offline.
    repo = ROOT / "models/hf_cache/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    ref = repo / "refs/main"
    if ref.is_file():
        snapshot = repo / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if (snapshot / "modules.json").is_file():
            os.environ["SENTENCE_MODEL"] = str(snapshot)

    import pytest
    from ml.evaluate_emotions import evaluate

    print("Evaluating cached DistilBERT weights with PyTorch", flush=True)
    report = evaluate(save=False)
    report["evaluation_backend"] = "Local PyTorch"
    if not report["available"] or len(report["labels"]) != 28:
        raise RuntimeError("Expected the complete local 28-label model.")
    if report["roman_urdu_test"]["prediction_coverage"] or report["mixed_test"]["prediction_coverage"]:
        raise RuntimeError("Unsupported language examples received emotion labels.")
    (work / "emotion_evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for key in ("test", "english_test", "roman_urdu_test", "mixed_test"):
        print(key, {k: v for k, v in report[key].items() if not isinstance(v, dict)}, flush=True)
    print("Running all tests against isolated fixtures", flush=True)
    return pytest.main([
        "-p", "no:cacheprovider", "--basetemp", str(work / "fixtures"),
        "--junitxml", str(work / "results.xml"), "--tb=short", "-v", "-rs", "tests",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
