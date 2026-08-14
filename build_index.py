import json
from sentence_transformers import SentenceTransformer
import faiss

with open("events.json", "r") as f:
    events = json.load(f)
    

def describe_event(event):
    return (
        f"A {event['vehicle_class']} crossed the measurement line "
        f"at {event['end_time']:.1f} seconds, "
        f"traveling {event['speed_mph']:.1f} mph."
    )

descriptions = [describe_event(event) for event in events]


model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(descriptions)


dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)


faiss.write_index(index, "events.index")