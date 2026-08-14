from fastapi import FastAPI
from pydantic import BaseModel
from search import search


app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
def run_query(request: QueryRequest):
    results = search(request.query)
    return results