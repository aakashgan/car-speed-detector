from search import search
import time


test_cases = [
    # Category A - vehicle class only
    {"query": "show me all trucks", "expected": [40]},
    {"query": "show me all buses", "expected": [71, 145, 182, 214, 251]},
    {"query": "show me all motorcycles", "expected": [233]},
    {"query": "show me all cars", "expected": [2, 9, 30, 45, 56, 64, 68, 78, 85, 88, 92, 98, 103, 109, 115, 143, 150, 188, 194, 237, 243]},

    # Category B - speed only
    {"query": "vehicles going over 90 mph", "expected": [45, 56, 64, 71, 115, 145, 150, 188, 194, 214]},
    {"query": "vehicles going over 100 mph", "expected": [194, 214]},
    {"query": "vehicles going under 70 mph", "expected": [78, 85, 88, 237, 243]},
    {"query": "vehicles going at least 95 mph", "expected": [56, 71, 145, 188, 194, 214]},
    {"query": "vehicles slower than 60 mph", "expected": [88]},
    {"query": "vehicles between 80 and 90 mph", "expected": [40, 68, 98, 103, 143, 251]},

    # Category C - time only
    {"query": "vehicles in the first 20 seconds", "expected": [2, 9, 30, 40, 45]},
    {"query": "vehicles between 40 and 60 seconds", "expected": [92, 98, 103, 109, 115, 143, 145]},
    {"query": "vehicles between 60 and 80 seconds", "expected": [150, 182, 188, 194, 214, 233]},
    {"query": "vehicles after 75 seconds", "expected": [233, 237, 243, 251]},

    # Category D - class + speed
    {"query": "cars going over 90 mph", "expected": [45, 56, 64, 115, 150, 188, 194]},
    {"query": "buses going over 90 mph", "expected": [71, 145, 214]},
    {"query": "cars going under 70 mph", "expected": [78, 85, 88, 237, 243]},
    {"query": "buses going under 90 mph", "expected": [182, 251]},
    {"query": "trucks going over 45 mph", "expected": [40]},
    {"query": "cars going over 95 mph", "expected": [56, 188, 194]},

    # Category E - class + time
    {"query": "cars in the first 30 seconds", "expected": [2, 9, 30, 45]},
    {"query": "buses after 60 seconds", "expected": [182, 214, 251]},
    {"query": "cars between 40 and 60 seconds", "expected": [92, 98, 103, 109, 115, 143]},
    {"query": "motorcycles after 50 seconds", "expected": [233]},

    # Category F - speed + time
    {"query": "vehicles over 90 mph in the first 30 seconds", "expected": [45, 56, 64, 71]},
    {"query": "vehicles over 90 mph after 60 seconds", "expected": [150, 188, 194, 214]},
    {"query": "vehicles under 70 mph between 30 and 50 seconds", "expected": [78, 85, 88]},
    {"query": "vehicles over 80 mph between 70 and 80 seconds", "expected": [188, 194, 214]},

    # Category G - class + speed + time
    {"query": "cars over 90 mph after 60 seconds", "expected": [150, 188, 194]},
    {"query": "buses over 90 mph in the first 80 seconds", "expected": [71, 145, 214]},
    {"query": "cars under 90 mph between 0 and 50 seconds", "expected": [2, 9, 30, 68, 78, 85, 88, 92, 98, 103, 109]},

    # Category H - edge cases
    {"query": "trucks going over 100 mph", "expected": []},
    {"query": "motorcycles over 90 mph", "expected": []},
    {"query": "vehicles going over 200 mph", "expected": []},
    {"query": "vehicles between 0 and 200 seconds", "expected": [2, 9, 30, 40, 45, 56, 64, 68, 71, 78, 85, 88, 92, 98, 103, 109, 115, 143, 145, 150, 182, 188, 194, 214, 233, 237, 243, 251]},
]

def score(actual, expected):
    actual_set = set(actual)
    expected_set = set(expected)

    correct = actual_set & expected_set

    if not expected_set and not actual_set:
        return 1.0, 1.0
    elif not actual_set and expected_set:
        return 0.0, 0.0
    elif not expected_set and actual_set:
        return 0.0, None
    
    precision = len(correct) / len(actual_set)
    recall = len(correct) / len(expected_set)
    return precision, recall

all_precisions = []
all_recalls = []

for case in test_cases:
    searched = search(case["query"], summarize=True)
    actual = [event["track_id"] for event in searched["results"]]
    precision, recall = score(actual, case["expected"])
    print(f"{case['query']}:\nPrecision: {precision}\nRecall: {recall}\n")
    all_precisions.append(precision)
    if recall is not None:
        all_recalls.append(recall)
    time.sleep(3)


avg_precision = sum(all_precisions) / len(all_precisions)
avg_recall = sum(all_recalls) / len(all_recalls)
print(f"Average Precision: {avg_precision:.4f}")
print(f"Average Recall: {avg_recall:.4f}")







    

