import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from query_parser import parse_query
import os
from groq import Groq


with open("events.json", "r") as f:
    events = json.load(f)


faiss_index = faiss.read_index("events.index")


searchModel = SentenceTransformer("all-MiniLM-L6-v2")


def apply_filters(filters):
    results = events

    if filters.get("vehicle_class") and filters.get("vehicle_class") != "any":
        results = [event for event in results if event["vehicle_class"] == filters["vehicle_class"]]

    if filters.get("start_time") is not None:
        results = [event for event in results if event["end_time"] >= filters["start_time"]]

    if filters.get("end_time") is not None:
        results = [event for event in results if event["end_time"] <= filters["end_time"]]

    if filters.get("min_speed") is not None:
        results = [event for event in results if event["speed_mph"] >= filters["min_speed"]]
    
    if filters.get("max_speed") is not None:
        results = [event for event in results if event["speed_mph"] <= filters["max_speed"]]
    return results


# takes in the candidate list which is the results from above, 
# the query which is what to search for,
# and max nearest neighbors to return
def semantic_rank(candidates, semantic_query, top_k = 10):
    candidate_descriptions = []

    # guard clause
    if not semantic_query or not candidates:
        return candidates
    

    # .encode() changes list into vector embeddings
    query_embeddings = searchModel.encode([semantic_query])

    for candidate in candidates:
        candidate_descriptions.append(
            f"A {candidate['vehicle_class']} crossed the measurement line at {candidate['end_time']:.1f} seconds, traveling {candidate['speed_mph']:.1f} mph."
            )
    
    # convert descriptions list into embeddings
    candidate_embeddings = searchModel.encode(candidate_descriptions)

    # decide shape (384), create the index using the dimension with L2 euclidean distance to find closeness,
    # add vector embeddings so theyre ready to be searched
    dimension = candidate_embeddings.shape[1]
    temp_index = faiss.IndexFlatL2(dimension)
    temp_index.add(candidate_embeddings)

    # if there arent 10 candidates, take len of candidates instead to return
    k = min(top_k, len(candidates))

    # FAISS search method which returns 2D arrays of the distances from query (smaller = more similar),
    # and positions of the matches from what you added with the .add() call, for each query (1 here so 1 row)
    dist, idx = temp_index.search(query_embeddings, k)

    # build results list
    ranked_results = [candidates[i] for i in idx[0]]

    return ranked_results


def generate_summary(results):
    if not results:
        return "No matching events found"

    descriptions = [
        f"A {result['vehicle_class']} crossed the measurement line at {result['end_time']:.1f} seconds, traveling {result['speed_mph']:.1f} mph."
        for result in results
    ]

    joined_descriptions = "\n".join(descriptions)

    prompt = f"""Here are traffic events matching a user's search: {joined_descriptions}.
Write a brief, plain-language summary of what was found, mentioning the count and a general sense of the data
(e.g. vehicle types, speed range, etc.)."""
    
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Warning: summary generation failed: {e}")
        return "Summary unavailable."


def search(user_query, summarize = True):
    filters = parse_query(user_query)
    print(filters)
    filtered = apply_filters(filters)
    ranked = semantic_rank(filtered, filters.get("semantic_query"))
    if summarize:
        summary = generate_summary(ranked)
    else:
        summary = "No summary generated"
    answer = {"summary": summary, "results": ranked}
    return answer








