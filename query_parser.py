import os
import json
from groq import Groq


client = Groq(api_key=os.environ["GROQ_API_KEY"])

# scheme I used for gemini before i got rate limited :(
query_schema = {
    "type": "object",
    "properties": {
        "vehicle_class": {"type": "string", "enum": ["car", "truck", "bus", "motorcycle", "any"]},
        "min_speed": {"type": "number"},
        "max_speed": {"type": "number"},
        "start_time": {"type": "number"},
        "end_time": {"type": "number"},
        "semantic_query": {"type": "string"},
    },
}


def parse_query(user_query):
    prompt = f"""Convert this traffic query into a structured JSON filter using only these flat keys: vehicle_class, min_speed, max_speed, start_time, end_time, semantic_query.

    Rules:
- Only include keys that are explicitly mentioned in the query. Never fill in 0 or null for unmentioned fields.
- If the query says "vehicles" without specifying a type (car, truck, bus, motorcycle), do not include vehicle_class at all.
- "over X mph" or "faster than X mph" means min_speed only. Never set max_speed for "over" queries.
- "under X mph" or "slower than X mph" means max_speed only. Never set min_speed for "under" queries.
- "in the first X seconds" means start_time: 0, end_time: X.
- "after X seconds" means start_time: X only.

Examples:
Query: "trucks going over 45 mph"
Filter: {{"vehicle_class": "truck", "min_speed": 45}}

Query: "vehicles going under 70 mph"
Filter: {{"max_speed": 70}}

Query: "vehicles going over 100 mph"
Filter: {{"min_speed": 100}}

Query: "vehicles in the first 20 seconds"
Filter: {{"start_time": 0, "end_time": 20}}

Query: "vehicles after 75 seconds"
Filter: {{"start_time": 75}}

Query: "vehicles between 30 and 60 seconds"
Filter: {{"start_time": 30, "end_time": 60}}

Query: "cars going over 90 mph after 60 seconds"
Filter: {{"vehicle_class": "car", "min_speed": 90, "start_time": 60}}

Query: "show me all cars"
Filter: {{"vehicle_class": "car"}}

Query: "any erratic driving from buses"
Filter: {{"vehicle_class": "bus", "semantic_query": "erratic driving"}}

Now convert this query:
Query: "{user_query}"
Filter (respond in JSON):"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)