from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .agent import run_agent_query, prepare_dataset_for_index
import uvicorn

app = FastAPI(title='Dubai Real Estate Agent (Agentic AI)')

# ✅ Enable CORS for browser access (frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict later to ["http://127.0.0.1:5500"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str

@app.on_event('startup')
def startup_tasks():
    try:
        prepare_dataset_for_index()
    except Exception as e:
        print('Warning preparing dataset:', e)

@app.post('/query')
def query_agent(req: QueryRequest):
    res = run_agent_query(req.query)
    return res

@app.get('/')
def root():
    return {"message": "🏙️ Dubai Agentic AI backend is running! Use POST /query to ask questions."}

if __name__ == '__main__':
    uvicorn.run("dubai_agentic_ai.app.main:app", host="0.0.0.0", port=8000, reload=False)
