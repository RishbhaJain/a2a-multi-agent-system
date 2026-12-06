import asyncio
import base64
import unittest

from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    FilePart,
    FileWithBytes,
    Message,
    MessageSendParams,
    Part,
    Role,
    Task,
    TaskIdParams,
    TaskState,
    TaskStatusUpdateEvent,
    TextPart,
)

from a2a_simple.__main__ import RouterAgentExecutor
from a2a_simple.__main__ import PUBLIC_INTERNAL_FAILURE_MESSAGE
from a2a_simple.__main__ import PUBLIC_REQUEST_REJECTION_MESSAGE
from router_agent import AgentInvocationFailed


class ImmediateAgent:
    async def invoke(self, *_args, **_kwargs) -> str:
        return "completed result"


class BlockingAgent:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def invoke(self, *_args, **_kwargs) -> str:
        self.entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class FailingAgent:
    async def invoke(self, *_args, **_kwargs) -> str:
        raise AgentInvocationFailed(
            "The selected agent is temporarily unavailable. "
            "Please try the request again."
        )


class UnexpectedFailingAgent:
    async def invoke(self, *_args, **_kwargs) -> str:
        raise RuntimeError("provider response included secret-token-value")


class RecordingAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bytes | None, str | None]] = []

    async def invoke(
        self,
        question: str,
        image_data: bytes | None = None,
        request_id: str | None = None,
    ) -> str:
        self.calls.append((question, image_data, request_id))
        return "accepted"


def request(
    task_id: str,
    context_id: str,
    *,
    parts: list[Part] | None = None,
) -> MessageSendParams:
    return MessageSendParams(
        message=Message(
            role=Role.user,
            parts=(
                parts
                if parts is not None
                else [Part(root=TextPart(text="Calculate 2 + 2"))]
            ),
            messageId="message-1",
            taskId=task_id,
            contextId=context_id,
        )
    )


class A2ATaskLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_png_is_decoded_and_text_parts_are_preserved(self) -> None:
        agent = RecordingAgent()
        handler = DefaultRequestHandler(
            agent_executor=RouterAgentExecutor(agent=agent, max_image_bytes=8),
            task_store=InMemoryTaskStore(),
        )
        png_bytes = b"\x89PNG\r\n\x1a\n"
        payload = request(
            "task-image",
            "context-image",
            parts=[
                Part(root=TextPart(text="Identify")),
                Part(root=TextPart(text="this image")),
                Part(
                    root=FilePart(
                        file=FileWithBytes(
                            bytes=base64.b64encode(png_bytes).decode("ascii"),
                            mimeType="image/png",
                        )
                    )
                ),
            ],
        )

        result = await handler.on_message_send(payload)

        self.assertIsInstance(result, Task)
        self.assertEqual(result.status.state, TaskState.completed)
        self.assertEqual(
            agent.calls,
            [("Identify\nthis image", png_bytes, "context-image")],
        )

    async def test_oversized_text_fails_without_invoking_agent(self) -> None:
        agent = RecordingAgent()
        store = InMemoryTaskStore()
        handler = DefaultRequestHandler(
            agent_executor=RouterAgentExecutor(agent=agent, max_text_chars=4),
            task_store=store,
        )

        result = await handler.on_message_send(
            request(
                "task-large-text",
                "context-large-text",
                parts=[Part(root=TextPart(text="12345"))],
            )
        )

        self.assertIsInstance(result, Task)
        self.assertEqual(result.status.state, TaskState.failed)
        self.assertEqual(
            result.status.message.parts[0].root.text,
            PUBLIC_REQUEST_REJECTION_MESSAGE,
        )
        self.assertEqual(agent.calls, [])
        persisted = await store.get("task-large-text")
        self.assertEqual(persisted.status.state, TaskState.failed)

    async def test_invalid_or_oversized_images_fail_closed(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n"
        cases = (
            ("invalid-base64", "!!!!", "image/png", 8),
            (
                "oversized",
                base64.b64encode(png_bytes + b"x").decode("ascii"),
                "image/png",
                8,
            ),
            (
                "wrong-type",
                base64.b64encode(png_bytes).decode("ascii"),
                "image/jpeg",
                8,
            ),
            (
                "spoofed-png",
                base64.b64encode(b"not-a-png").decode("ascii"),
                "image/png",
                16,
            ),
        )
        for name, encoded, mime_type, max_image_bytes in cases:
            with self.subTest(name=name):
                agent = RecordingAgent()
                handler = DefaultRequestHandler(
                    agent_executor=RouterAgentExecutor(
                        agent=agent,
                        max_image_bytes=max_image_bytes,
                    ),
                    task_store=InMemoryTaskStore(),
                )
                result = await handler.on_message_send(
                    request(
                        f"task-{name}",
                        f"context-{name}",
                        parts=[
                            Part(
                                root=FilePart(
                                    file=FileWithBytes(
                                        bytes=encoded,
                                        mimeType=mime_type,
                                    )
                                )
                            )
                        ],
                    )
                )

                self.assertIsInstance(result, Task)
                self.assertEqual(result.status.state, TaskState.failed)
                self.assertEqual(
                    result.status.message.parts[0].root.text,
                    PUBLIC_REQUEST_REJECTION_MESSAGE,
                )
                self.assertEqual(agent.calls, [])

    async def test_executor_emits_working_and_completed_task_states(self) -> None:
        executor = RouterAgentExecutor(agent=ImmediateAgent())
        queue = EventQueue()

        await executor.execute(
            RequestContext(task_id="task-1", context_id="context-1"),
            queue,
        )

        working = await queue.dequeue_event(no_wait=True)
        completed = await queue.dequeue_event(no_wait=True)
        self.assertIsInstance(working, TaskStatusUpdateEvent)
        self.assertEqual(working.status.state, TaskState.working)
        self.assertFalse(working.final)
        self.assertIsInstance(completed, TaskStatusUpdateEvent)
        self.assertEqual(completed.status.state, TaskState.completed)
        self.assertTrue(completed.final)
        self.assertEqual(completed.status.message.taskId, "task-1")
        self.assertEqual(completed.status.message.contextId, "context-1")
        self.assertEqual(
            completed.status.message.parts[0].root.text,
            "completed result",
        )

    async def test_a2a_cancel_stops_running_agent_and_persists_state(self) -> None:
        agent = BlockingAgent()
        store = InMemoryTaskStore()
        handler = DefaultRequestHandler(
            agent_executor=RouterAgentExecutor(agent=agent),
            task_store=store,
        )
        send_task = asyncio.create_task(
            handler.on_message_send(request("task-2", "context-2"))
        )
        await asyncio.wait_for(agent.entered.wait(), timeout=1)

        for _ in range(20):
            active = await store.get("task-2")
            if active is not None and active.status.state == TaskState.working:
                break
            await asyncio.sleep(0)
        else:
            self.fail("working task was not persisted before cancellation")

        canceled = await asyncio.wait_for(
            handler.on_cancel_task(TaskIdParams(id="task-2")),
            timeout=1,
        )
        original_result = await asyncio.wait_for(send_task, timeout=1)

        self.assertIsInstance(canceled, Task)
        self.assertEqual(canceled.status.state, TaskState.canceled)
        self.assertIsInstance(original_result, Task)
        self.assertEqual(original_result.status.state, TaskState.canceled)
        self.assertTrue(agent.cancelled.is_set())
        persisted = await store.get("task-2")
        self.assertEqual(persisted.status.state, TaskState.canceled)

    async def test_a2a_agent_failure_is_terminal_and_persisted(self) -> None:
        store = InMemoryTaskStore()
        handler = DefaultRequestHandler(
            agent_executor=RouterAgentExecutor(agent=FailingAgent()),
            task_store=store,
        )

        result = await handler.on_message_send(request("task-3", "context-3"))

        self.assertIsInstance(result, Task)
        self.assertEqual(result.status.state, TaskState.failed)
        self.assertEqual(
            result.status.message.parts[0].root.text,
            "The selected agent is temporarily unavailable. "
            "Please try the request again.",
        )
        persisted = await store.get("task-3")
        self.assertEqual(persisted.status.state, TaskState.failed)

    async def test_unexpected_failure_is_sanitized_terminal_and_persisted(
        self,
    ) -> None:
        store = InMemoryTaskStore()
        handler = DefaultRequestHandler(
            agent_executor=RouterAgentExecutor(agent=UnexpectedFailingAgent()),
            task_store=store,
        )

        result = await handler.on_message_send(request("task-4", "context-4"))

        self.assertIsInstance(result, Task)
        self.assertEqual(result.status.state, TaskState.failed)
        self.assertEqual(
            result.status.message.parts[0].root.text,
            PUBLIC_INTERNAL_FAILURE_MESSAGE,
        )
        self.assertNotIn(
            "secret-token-value",
            result.status.message.parts[0].root.text,
        )
        persisted = await store.get("task-4")
        self.assertEqual(persisted.status.state, TaskState.failed)


if __name__ == "__main__":
    unittest.main()
