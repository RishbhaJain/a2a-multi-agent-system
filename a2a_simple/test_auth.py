import unittest

from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from auth import BearerAuthMiddleware, load_api_key


TEST_API_KEY = "test-api-key-with-at-least-32-characters"


def build_test_app() -> Starlette:
    async def endpoint(request):
        return JSONResponse({"path": request.url.path})

    app = Starlette(
        routes=[
            Route("/.well-known/agent-card.json", endpoint),
            Route("/tasks", endpoint, methods=["GET", "OPTIONS"]),
            Route("/metrics", endpoint),
        ]
    )
    app.add_middleware(BearerAuthMiddleware, api_key=TEST_API_KEY)
    return app


class BearerAuthMiddlewareTests(unittest.TestCase):
    def test_agent_card_remains_public_for_a2a_discovery(self) -> None:
        with TestClient(build_test_app()) as client:
            response = client.get("/.well-known/agent-card.json")

        self.assertEqual(response.status_code, 200)

    def test_task_and_metrics_endpoints_reject_missing_or_invalid_tokens(self) -> None:
        invalid_headers = (
            {},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Bearer wrong-key"},
            {"Authorization": "Bearer"},
        )
        with TestClient(build_test_app()) as client:
            for path in ("/tasks", "/metrics"):
                for headers in invalid_headers:
                    with self.subTest(path=path, headers=headers):
                        response = client.get(path, headers=headers)
                        self.assertEqual(response.status_code, 401)
                        self.assertEqual(response.json(), {"detail": "Unauthorized"})
                        self.assertEqual(
                            response.headers["www-authenticate"],
                            "Bearer",
                        )

    def test_valid_bearer_token_allows_protected_request(self) -> None:
        with TestClient(build_test_app()) as client:
            response = client.get(
                "/tasks",
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"path": "/tasks"})

    def test_preflight_requests_reach_cors_layer_without_credentials(self) -> None:
        with TestClient(build_test_app()) as client:
            response = client.options("/tasks")

        self.assertEqual(response.status_code, 200)

    def test_service_fails_closed_on_missing_or_weak_configuration(self) -> None:
        for environ in ({}, {"A2A_API_KEY": "short"}, {"A2A_API_KEY": "x" * 31}):
            with self.subTest(environ=environ):
                with self.assertRaisesRegex(RuntimeError, "at least 32"):
                    load_api_key(environ)

        self.assertEqual(load_api_key({"A2A_API_KEY": TEST_API_KEY}), TEST_API_KEY)


if __name__ == "__main__":
    unittest.main()
