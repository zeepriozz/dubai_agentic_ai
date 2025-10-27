from langchain.chains.base import Chain
from langchain.llms.base import LLM
from langchain.schema import LLMResult
from .llm_model import generate
from typing import Any, Mapping, List, Optional
from langgraph.graph import StateGraph   # ✅ correct import for v0.0.25
from .ingest import prepare_dataset_for_index, build_faiss_index, load_listings
from .embeddings import embed_texts
import numpy as np
import faiss, pickle, os

# 🔹 Simple LangChain-compatible LLM wrapper
class TFHuggingFaceLLM(LLM):
    model_name: str = 'tf-hf-flan-t5'

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        return generate(prompt)

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {'model_name': self.model_name}

    @property
    def _llm_type(self) -> str:
        return 'tf-hf'


# 🔹 Retrieval function using FAISS
def retrieve_similar_listings(query, top_k=3):
    if not os.path.exists('./faiss.index') or not os.path.exists('./faiss.index.meta.pkl'):
        df = prepare_dataset_for_index()
        build_faiss_index(df, save_path='./faiss.index')

    index = faiss.read_index('./faiss.index')
    with open('./faiss.index.meta.pkl', 'rb') as f:
        meta = pickle.load(f)

    q_emb = embed_texts(query).astype('float32')
    D, I = index.search(q_emb, top_k)
    results = [meta[i] for i in I[0]]
    return results


# 🔹 Core agentic function (retrieval + reasoning)
def run_agent_query(prompt):
    # Step 1: Retrieve similar listings
    recs = retrieve_similar_listings(prompt, top_k=3)

    context_text = '\n'.join([
        f"- {r['title']} in {r['location']} (AED {r['price_ae']}) — {r['description']}"
        for r in recs
    ])

    composed_prompt = (
        f"You are a Dubai real estate assistant. A user asks: {prompt}\n"
        f"Here are top relevant listings:\n{context_text}\n\n"
        f"Provide a concise recommendation and next steps (visit, contact, or price negotiation tips)."
    )

    # Step 2: Generate an answer via the TensorFlow Hugging Face model
    answer = generate(composed_prompt)
    return {'answer': answer, 'retrieved': recs}


# 🔹 Optional example graph (for future extension)
def example_graph_run(prompt):
    graph = StateGraph(dict)  # ✅ correct class name for this version
    # No nodes added yet, just a placeholder to show structure
    return run_agent_query(prompt)
