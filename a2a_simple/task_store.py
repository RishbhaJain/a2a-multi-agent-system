"""Bounded retention for persisted A2A task state."""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Callable, Mapping

from a2a.server.tasks import TaskStore
from a2a.types import Task, TaskState

TERMINAL_STATES = frozenset(
    {
        TaskState.completed,
        TaskState.canceled,
        TaskState.failed,
        TaskState.rejected,
    }
)


class BoundedTaskStore(TaskStore):
    """Retain active tasks and a bounded, expiring window of terminal tasks."""

    def __init__(
        self,
        *,
        max_completed_tasks: int = 1_024,
        completed_ttl_seconds: float = 3_600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_completed_tasks < 1:
            raise ValueError("max_completed_tasks must be positive")
        if not math.isfinite(completed_ttl_seconds) or completed_ttl_seconds <= 0:
            raise ValueError("completed_ttl_seconds must be positive")
        self.max_completed_tasks = max_completed_tasks
        self.completed_ttl_seconds = completed_ttl_seconds
        self.clock = clock
        self._tasks: dict[str, Task] = {}
        self._updated_at: dict[str, float] = {}
        self._capacity_evictions_total = 0
        self._expirations_total = 0
        self._lock = asyncio.Lock()

    async def save(self, task: Task) -> None:
        async with self._lock:
            now = self.clock()
            self._purge_expired_locked(now)
            self._tasks[task.id] = task
            self._updated_at[task.id] = now
            self._enforce_capacity_locked()

    async def get(self, task_id: str) -> Task | None:
        async with self._lock:
            self._purge_expired_locked(self.clock())
            return self._tasks.get(task_id)

    async def delete(self, task_id: str) -> None:
        async with self._lock:
            self._tasks.pop(task_id, None)
            self._updated_at.pop(task_id, None)

    async def snapshot(self) -> dict[str, int | float]:
        """Return content-free retention state for operational diagnostics."""
        async with self._lock:
            self._purge_expired_locked(self.clock())
            terminal_tasks = sum(
                task.status.state in TERMINAL_STATES for task in self._tasks.values()
            )
            return {
                "tasks": len(self._tasks),
                "active_tasks": len(self._tasks) - terminal_tasks,
                "terminal_tasks": terminal_tasks,
                "max_completed_tasks": self.max_completed_tasks,
                "completed_ttl_seconds": self.completed_ttl_seconds,
                "capacity_evictions_total": self._capacity_evictions_total,
                "expirations_total": self._expirations_total,
            }

    async def prometheus_snapshot(self) -> str:
        snapshot = await self.snapshot()
        return (
            "\n".join(
                [
                    "# HELP a2a_task_store_tasks Retained A2A tasks by lifecycle class.",
                    "# TYPE a2a_task_store_tasks gauge",
                    f'a2a_task_store_tasks{{state="active"}} {snapshot["active_tasks"]}',
                    f'a2a_task_store_tasks{{state="terminal"}} {snapshot["terminal_tasks"]}',
                    "# HELP a2a_task_store_completed_capacity Maximum retained terminal tasks.",
                    "# TYPE a2a_task_store_completed_capacity gauge",
                    (
                        "a2a_task_store_completed_capacity "
                        f"{snapshot['max_completed_tasks']}"
                    ),
                    "# HELP a2a_task_store_capacity_evictions_total Terminal tasks evicted at capacity.",
                    "# TYPE a2a_task_store_capacity_evictions_total counter",
                    (
                        "a2a_task_store_capacity_evictions_total "
                        f"{snapshot['capacity_evictions_total']}"
                    ),
                    "# HELP a2a_task_store_expirations_total Terminal tasks removed after TTL expiry.",
                    "# TYPE a2a_task_store_expirations_total counter",
                    f"a2a_task_store_expirations_total {snapshot['expirations_total']}",
                ]
            )
            + "\n"
        )

    def _purge_expired_locked(self, now: float) -> None:
        expired = [
            task_id
            for task_id, task in self._tasks.items()
            if task.status.state in TERMINAL_STATES
            and now - self._updated_at[task_id] >= self.completed_ttl_seconds
        ]
        for task_id in expired:
            self._tasks.pop(task_id)
            self._updated_at.pop(task_id)
            self._expirations_total += 1

    def _enforce_capacity_locked(self) -> None:
        terminal_ids = sorted(
            (
                task_id
                for task_id, task in self._tasks.items()
                if task.status.state in TERMINAL_STATES
            ),
            key=self._updated_at.__getitem__,
        )
        excess = len(terminal_ids) - self.max_completed_tasks
        for task_id in terminal_ids[: max(0, excess)]:
            self._tasks.pop(task_id)
            self._updated_at.pop(task_id)
            self._capacity_evictions_total += 1


def load_task_store(environ: Mapping[str, str] = os.environ) -> BoundedTaskStore:
    """Build the task store from validated deployment configuration."""
    try:
        max_completed_tasks = int(environ.get("A2A_TASK_MAX_COMPLETED", "1024"))
        completed_ttl_seconds = float(environ.get("A2A_TASK_TTL_SECONDS", "3600"))
        return BoundedTaskStore(
            max_completed_tasks=max_completed_tasks,
            completed_ttl_seconds=completed_ttl_seconds,
        )
    except ValueError as exc:
        raise RuntimeError("invalid A2A task retention configuration") from exc
