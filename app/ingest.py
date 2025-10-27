import pandas as pd
from .embeddings import embed_texts
from .utils import DATA_CSV
from tqdm import tqdm
import os, pickle

def load_listings(csv_path=DATA_CSV):
    df = pd.read_csv(csv_path)
    df.fillna('', inplace=True)
    return df

def build_faiss_index(df, embeddings_col='combined_text', save_path='./faiss.index'):
    try:
        import faiss
    except Exception as e:
        raise RuntimeError('faiss is required for vector index. Install faiss-cpu.') from e
    texts = df[embeddings_col].tolist()
    embs = embed_texts(texts).astype('float32')
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)
    faiss.write_index(index, save_path)
    # save metadata
    with open(save_path + '.meta.pkl', 'wb') as f:
        pickle.dump(df.to_dict(orient='records'), f)
    return index

def prepare_dataset_for_index(csv_path=DATA_CSV):
    df = load_listings(csv_path)
    # Make a combined human-friendly text for embedding & retrieval
    df['combined_text'] = df.apply(lambda r: f"{r['title']} — {r['location']} — {r['bedrooms']}BR — AED {r['price_ae']} — {r['description']}", axis=1)
    return df