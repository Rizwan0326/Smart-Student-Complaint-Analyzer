"""One-time duplicate suggestions for complaints already in the database."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app
from app.ai_records import record_duplicate_suggestions
from app.models import Complaint, ComplaintDuplicate

from ml.similarity import pairwise_score

print(
    pairwise_score(
        "University library Wi-Fi is not working.",
        "There is no internet connection in the library.",
    )
)
