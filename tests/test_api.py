import unittest

from fastapi.testclient import TestClient
from src.api.main import app


class TestQueryNestAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

    def test_root_endpoint(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["message"],
            "Welcome to QueryNest AI",
        )

    def test_health_endpoint(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["status"],
            "healthy",
        )

    def test_invalid_endpoint(self):
        response = self.client.get("/invalid")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
