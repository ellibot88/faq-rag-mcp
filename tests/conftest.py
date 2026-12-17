"""Keep pytest off the network and off a real API key."""

import os

# Ignore the developer's .env, here and in the subprocess the startup test
# runs, so a real key there cannot satisfy the missing-key check.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
os.environ["EMBED_CACHE_DIR"] = "/tmp/faq-rag-pytest-cache"
os.environ["MIN_SCORE"] = "0.29"
