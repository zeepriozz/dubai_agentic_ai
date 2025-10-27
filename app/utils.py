import os

# Base directory: one level above the current "app" folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Configurable model names and paths
HF_LLM_MODEL = os.getenv('HF_LLM_MODEL', 'google/flan-t5-base')
USE_TF_HUB_URL = os.getenv('USE_TF_HUB_URL', 'https://tfhub.dev/google/universal-sentence-encoder/4')
EMBEDDING_DIM = 512

# Resolve absolute FAISS and data paths
FAISS_INDEX_PATH = os.getenv('FAISS_INDEX_PATH', os.path.join(BASE_DIR, 'faiss.index'))
DATA_CSV = os.getenv('DATA_CSV', os.path.join(BASE_DIR, 'data', 'dubai_listings_sample.csv'))

PORT = int(os.getenv('PORT', 8000))

# Debug check
if not os.path.exists(DATA_CSV):
    print(f"⚠️ CSV not found at: {DATA_CSV}")
else:
    print(f"✅ Found dataset at: {DATA_CSV}")
