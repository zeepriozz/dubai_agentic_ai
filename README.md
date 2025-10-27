# Dubai Real Estate Agent (Agentic AI)

A complete example Agentic AI project built with **LangGraph + LangChain**, using **Hugging Face** models (TensorFlow/TF-backed) and **TensorFlow Hub** for embeddings (no PyTorch, no OpenAI). The project is prepared to run in **PyCharm** and can be uploaded to GitHub.

**Key features**
- Stateful Agent orchestration with LangGraph.
- Hugging Face Transformers (TensorFlow) for LLM capabilities (e.g., `google/flan-t5-base` TF-compatible).
- TensorFlow Hub Universal Sentence Encoder for embeddings (no PyTorch).
- Vector store using FAISS or Chroma (optional).
- Simple FastAPI app exposing a query endpoint for the agent.
- Sample CSV dataset of Dubai property listings for local testing.

**What I included**
- `app/` : core Python modules (agent, ingestion, embeddings, utils)
- `data/` : example dataset `dubai_listings_sample.csv`
- `requirements.txt` : Python dependencies
- `README.md` : this file with usage instructions

**Run (basic)**

1. Create a virtual environment in PyCharm (use Python 3.10+).  
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
python app/main.py
```

The first run will download the TF models from Hugging Face and TF Hub; subsequent runs will be faster.

**Notes & constraints**
- This project deliberately uses TensorFlow-based models to avoid PyTorch.
- Model selection is configurable in `app/utils.py`.
- For production, replace the small models with larger TF-compatible models and consider GPU setup and persistence for FAISS/Chroma indexes.

---