"""Keep pytest off the network and off a real API key."""

import os

os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
os.environ["EMBED_CACHE_DIR"] = "/tmp/faq-rag-pytest-cache"
os.environ["MIN_SCORE"] = "0.29"
os.environ["SCORE_GAP"] = "0.20"
