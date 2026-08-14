from locust import HttpUser, task, between

class QueryUser(HttpUser):
    wait_time = between(8, 12)
    
    @task
    def query_class_only(self):
        self.client.post("/query", json={"query": "show me all cars"})

    @task
    def query_speed_only(self):
        self.client.post("/query", json={"query": "vehicles going over 90 mph"})

    @task
    def query_combined(self):
        self.client.post("/query", json={"query": "cars going over 90 mph after 60 seconds"})

    @task
    def query_edge_case(self):
        self.client.post("/query", json={"query": "trucks going over 100 mph"})