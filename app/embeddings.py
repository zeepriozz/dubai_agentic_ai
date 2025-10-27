import tensorflow_hub as hub
import numpy as np
from .utils import USE_TF_HUB_URL

print('Loading TensorFlow Hub model for embeddings (this may take a moment)...')
_embed = hub.load(USE_TF_HUB_URL)

def embed_texts(texts):
    """
    Return a numpy array of embeddings for a list of texts.
    """
    # Handle single string input
    if isinstance(texts, str):
        texts = [texts]
    emb = _embed(texts)
    return np.array(emb)
