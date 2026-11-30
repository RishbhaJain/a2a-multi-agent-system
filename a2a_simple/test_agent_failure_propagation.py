import io
import logging
import unittest
from unittest.mock import patch

from agent_executor import MathAgent
from agent_resilience import (
    AgentBulkhead,
    AgentOperationError,
    CircuitBreaker,
)
from code_execution_agent import CodeExecutionAgent
from hash_agent import HashAgent
from image_agent import ImageRecognitionAgent
from memory_agent import MemoryPersistenceError
from router_agent import AgentInvocationFailed, RouterAgent
from telemetry import AgentTelemetry
from web_agent import WebBrowsingAgent


class FailingSyncModel:
    def generate_content(self, *_args, **_kwargs):
        raise RuntimeError("secret provider detail")


class FailingAsyncModel:
    async def generate_content_async(self, *_args, **_kwargs):
        raise RuntimeError("secret provider detail")


class FailingAgent:
    async def invoke(self, *_args, **_kwargs):
        raise AgentOperationError("secret provider detail")


class FailingMemoryAgent:
    def store(self, *_args, **_kwargs):
        raise MemoryPersistenceError("secret memory path")


class AgentFailurePropagationTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_backed_agents_raise_sanitized_typed_failures(self) -> None:
        math = MathAgent.model_construct(model=FailingSyncModel())
        image = ImageRecognitionAgent.__new__(ImageRecognitionAgent)
        image.model = FailingSyncModel()
        code = CodeExecutionAgent.__new__(CodeExecutionAgent)
        code.model = FailingAsyncModel()

        for operation in (
            math.invoke("calculate 2 + 2"),
            image.invoke(b"image bytes"),
            code.invoke("write a program"),
        ):
            with self.assertRaises(AgentOperationError) as raised:
                await operation
            self.assertNotIn("secret provider detail", str(raised.exception))

    async def test_local_and_browser_failures_use_same_typed_boundary(self) -> None:
        hash_agent = HashAgent()
        with patch.object(
            hash_agent,
            "_execute_hash_sequence",
            side_effect=RuntimeError("secret local detail"),
        ):
            with self.assertRaises(AgentOperationError):
                await hash_agent.invoke('hash "hello" with md5')

        web = WebBrowsingAgent()
        with patch(
            "web_agent.ChromeDriverManager.install",
            side_effect=RuntimeError("secret driver detail"),
        ):
            with self.assertRaises(AgentOperationError) as raised:
                await web.invoke("visit https://example.com")
        self.assertNotIn("secret driver detail", str(raised.exception))

    async def test_router_counts_agent_failure_and_raises_public_error(self) -> None:
        stream = io.StringIO()
        logger = logging.Logger("test.agent.failure")
        logger.addHandler(logging.StreamHandler(stream))
        telemetry = AgentTelemetry(logger=logger)
        breaker = CircuitBreaker(failure_threshold=1)

        router = RouterAgent.__new__(RouterAgent)
        router.math_agent = FailingAgent()
        router.telemetry = telemetry
        router.agent_timeout_seconds = 1
        router.circuit_breaker = breaker
        router.bulkhead = AgentBulkhead(max_in_flight_per_route=1)

        with self.assertRaises(AgentInvocationFailed) as raised:
            await router.invoke("Calculate 2 + 2", request_id="req-failure")

        self.assertEqual(
            str(raised.exception),
            "The selected agent is temporarily unavailable. "
            "Please try the request again.",
        )
        self.assertNotIn("secret provider detail", str(raised.exception))
        self.assertTrue(breaker.snapshot()["math"]["open"])
        self.assertEqual(telemetry.snapshot()["errors_total"], 1)
        self.assertIn('"error_type":"AgentOperationError"', stream.getvalue())
        self.assertNotIn("secret provider detail", stream.getvalue())

    async def test_memory_failure_uses_same_sanitized_router_boundary(self) -> None:
        stream = io.StringIO()
        logger = logging.Logger("test.memory.failure")
        logger.addHandler(logging.StreamHandler(stream))
        telemetry = AgentTelemetry(logger=logger)

        router = RouterAgent.__new__(RouterAgent)
        router.memory_agent = FailingMemoryAgent()
        router.telemetry = telemetry

        with self.assertRaises(AgentInvocationFailed) as raised:
            await router.invoke("Remember 123 and 456", request_id="req-memory")

        self.assertEqual(
            str(raised.exception),
            "The selected agent is temporarily unavailable. "
            "Please try the request again.",
        )
        self.assertNotIn("secret memory path", str(raised.exception))
        self.assertEqual(telemetry.snapshot()["errors_total"], 1)
        self.assertIn('"error_type":"AgentOperationError"', stream.getvalue())
        self.assertNotIn("secret memory path", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
