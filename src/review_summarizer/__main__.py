"""Enable `python -m review_summarizer` invocation."""
from __future__ import annotations

import sys

from review_summarizer.cli import main

if __name__ == "__main__":
    sys.exit(main())
