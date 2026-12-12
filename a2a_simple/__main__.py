import asyncio
import base64
import binascii

import uvicorn
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    FilePart,
    FileWithBytes,
    TextPart,
)
from router_agent import AgentInvocationFailed, RouterAgent
from starlette.middleware.cors import CORSMiddleware
from a2a.server.agent_execution import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.utils import new_agent_text_message, new_agent_parts_message
from a2a.types import DataPart, TaskNotCancelableError, TaskState
from a2a.utils.errors import ServerError
from starlette.responses import JSONResponse, PlainTextResponse

from auth import BearerAuthMiddleware, load_api_key
from task_store import load_task_store


MAX_TEXT_CHARS = 16_384
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_MESSAGE_PARTS = 16
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PUBLIC_REQUEST_REJECTION_MESSAGE = (
    "Request payload is invalid or exceeds the service limits."
)
PUBLIC_INTERNAL_FAILURE_MESSAGE = (
    "The request could not be completed. Please try again."
)


class RequestPayloadRejected(ValueError):
    """Raised when an A2A request violates the public payload contract."""


class RouterAgentExecutor(AgentExecutor):
    """Agent executor that uses the Router Agent to handle requests"""

    def __init__(
        self,
        agent: RouterAgent | None = None,
        *,
        max_text_chars: int = MAX_TEXT_CHARS,
        max_image_bytes: int = MAX_IMAGE_BYTES,
        max_message_parts: int = MAX_MESSAGE_PARTS,
    ):
        if max_text_chars <= 0:
            raise ValueError("max_text_chars must be positive")
        if max_image_bytes <= 0:
            raise ValueError("max_image_bytes must be positive")
        if max_message_parts <= 0:
            raise ValueError("max_message_parts must be positive")
        self.agent = agent or RouterAgent()
        self.max_text_chars = max_text_chars
        self.max_image_bytes = max_image_bytes
        self.max_message_parts = max_message_parts
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._active_tasks_lock = asyncio.Lock()

    async def execute(self, context: RequestContext, event_queue: EventQueue):
        if context.task_id is None or context.context_id is None:
            raise ValueError("A2A execution requires task and context identifiers")

        current_task = asyncio.current_task()
        if current_task is None:
            raise RuntimeError("A2A execution requires an active asyncio task")

        async with self._active_tasks_lock:
            if context.task_id in self._active_tasks:
                raise RuntimeError(f"task {context.task_id!r} is already running")
            self._active_tasks[context.task_id] = current_task

        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        updater.start_work()

        request_id = next(
            (
                str(value)
                for value in (
                    getattr(context, "context_id", None),
                    getattr(context, "task_id", None),
                )
                if value
            ),
            None,
        )
        try:
            question, image_data = self._extract_payload(context)
            result = await self.agent.invoke(
                question,
                image_data,
                request_id=request_id,
            )

            # Check if this is an image classification response
            if image_data and self._is_classification_result(result):
                classification_data = {
                    "kind": "classification",
                    "label": result.strip(),
                }
                data_part = DataPart(data=classification_data)
                message = new_agent_parts_message(
                    [data_part],
                    context_id=context.context_id,
                    task_id=context.task_id,
                )
            else:
                message = new_agent_text_message(
                    result,
                    context_id=context.context_id,
                    task_id=context.task_id,
                )
            updater.complete(message)
        except AgentInvocationFailed as exc:
            message = new_agent_text_message(
                str(exc),
                context_id=context.context_id,
                task_id=context.task_id,
            )
            updater.failed(message)
        except RequestPayloadRejected:
            message = new_agent_text_message(
                PUBLIC_REQUEST_REJECTION_MESSAGE,
                context_id=context.context_id,
                task_id=context.task_id,
            )
            updater.failed(message)
        except asyncio.CancelledError:
            updater.update_status(TaskState.canceled, final=True)
        except Exception:
            message = new_agent_text_message(
                PUBLIC_INTERNAL_FAILURE_MESSAGE,
                context_id=context.context_id,
                task_id=context.task_id,
            )
            updater.failed(message)
        finally:
            async with self._active_tasks_lock:
                if self._active_tasks.get(context.task_id) is current_task:
                    self._active_tasks.pop(context.task_id)

    def _extract_payload(self, context: RequestContext) -> tuple[str, bytes | None]:
        """Validate and decode the supported A2A text and PNG input contract."""
        message = context.message
        parts = message.parts if message is not None else []
        if len(parts) > self.max_message_parts:
            raise RequestPayloadRejected("too many message parts")

        text_parts: list[str] = []
        text_chars = 0
        image_data: bytes | None = None
        for part in parts:
            root = part.root
            if isinstance(root, TextPart):
                separator_chars = 1 if text_parts else 0
                text_chars += len(root.text) + separator_chars
                if text_chars > self.max_text_chars:
                    raise RequestPayloadRejected("text payload exceeds limit")
                text_parts.append(root.text)
                continue

            if isinstance(root, FilePart):
                if image_data is not None:
                    raise RequestPayloadRejected("multiple images are not supported")
                if not isinstance(root.file, FileWithBytes):
                    raise RequestPayloadRejected("remote image URIs are not supported")
                if root.file.mimeType not in (None, "image/png"):
                    raise RequestPayloadRejected("only PNG images are supported")
                encoded = root.file.bytes
                max_encoded_chars = 4 * ((self.max_image_bytes + 2) // 3)
                if len(encoded) > max_encoded_chars:
                    raise RequestPayloadRejected("image payload exceeds limit")
                try:
                    image_data = base64.b64decode(encoded, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise RequestPayloadRejected("image payload is not valid base64") from exc
                if len(image_data) > self.max_image_bytes:
                    raise RequestPayloadRejected("image payload exceeds limit")
                if not image_data.startswith(PNG_SIGNATURE):
                    raise RequestPayloadRejected("image payload is not a PNG")
                continue

            raise RequestPayloadRejected("unsupported message part")

        question = "\n".join(text_parts)
        if not question and image_data is None:
            question = (
                "Hello! I can help with math problems, hash operations, "
                "or image recognition."
            )
        return question, image_data

    def _is_classification_result(self, result: str) -> bool:
        """Check if the result is a simple classification label"""
        # Simple classification results are typically single words or short phrases
        # without punctuation or complex formatting
        result = result.strip()
        
        # Check if it's a simple word/phrase (no periods, no complex formatting)
        if len(result.split()) <= 3 and not result.endswith('.') and not result.startswith('I'):
            return True
        
        # Check for common classification patterns
        classification_patterns = [
            'dog', 'cat', 'car', 'person', 'tree', 'house', 'bird', 'fish',
            'book', 'phone', 'computer', 'chair', 'table', 'flower', 'food'
        ]
        
        return result.lower() in classification_patterns
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        del event_queue
        if context.task_id is None:
            raise ServerError(error=TaskNotCancelableError())

        async with self._active_tasks_lock:
            active_task = self._active_tasks.get(context.task_id)
            if active_task is None or active_task.done():
                raise ServerError(error=TaskNotCancelableError())
            active_task.cancel()


def main():
    api_key = load_api_key()
    task_store = load_task_store()
    skill = AgentSkill(
        id="multi_agent_router",
        name="Multi-Agent Router",
        description="Intelligently routes requests to specialized agents for math problems, hash operations, image recognition, and web browsing",
        tags=["math", "hash", "routing", "md5", "sha512", "calculation", "cryptography", "image", "web", "browsing", "games"],
        examples=[
            "What is 15 * 8?", 
            "Solve: 3x + 5 = 17", 
            "Calculate the area of a circle with radius 5",
            'Execute a sequence of hash operations on "hello": md5, sha512, md5',
            "Hash the word 'test' using MD5 and then SHA512",
            "Go to https://ttt.puppy9.com/ and play Tic-Tac-Toe until you win",
            "Upload an image to identify what's in it"
        ],
    )

    agent_card = AgentCard(
        name="Multi-Agent Router",
        description="An intelligent agent that routes requests to specialized sub-agents for math problems, cryptographic hash operations, image recognition, and web browsing",
        url="http://localhost:9999/",
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        skills=[skill],
        version="1.0.0",
        capabilities=AgentCapabilities(),
    )

    executor = RouterAgentExecutor()
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=task_store,
    )

    server = A2AStarletteApplication(
        http_handler=request_handler,
        agent_card=agent_card,
    )

    # Build the Starlette app
    app = server.build(agent_card_url="/.well-known/agent-card.json")

    async def metrics(_request):
        snapshot = executor.agent.operational_snapshot()
        snapshot["task_store"] = await task_store.snapshot()
        return JSONResponse(snapshot)

    async def prometheus_metrics(_request):
        return PlainTextResponse(
            executor.agent.prometheus_snapshot()
            + await task_store.prometheus_snapshot(),
            media_type="text/plain; version=0.0.4",
        )

    app.add_route("/metrics", metrics, methods=["GET"])
    app.add_route("/metrics/prometheus", prometheus_metrics, methods=["GET"])
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://ape.llm.phd", "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(BearerAuthMiddleware, api_key=api_key)

    uvicorn.run(app, host="0.0.0.0", port=9999)


if __name__ == "__main__":
    main()
