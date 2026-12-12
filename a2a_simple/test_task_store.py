import unittest

from a2a.types import Task, TaskState, TaskStatus
from task_store import BoundedTaskStore, load_task_store


def task(task_id: str, state: TaskState) -> Task:
    return Task(
        id=task_id,
        contextId=f"context-{task_id}",
        status=TaskStatus(state=state),
    )


class BoundedTaskStoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_capacity_evicts_oldest_terminal_task_but_keeps_active_work(
        self,
    ) -> None:
        now = [0.0]
        store = BoundedTaskStore(
            max_completed_tasks=2,
            completed_ttl_seconds=60,
            clock=lambda: now[0],
        )
        await store.save(task("active", TaskState.working))
        await store.save(task("completed-1", TaskState.completed))
        now[0] = 1.0
        await store.save(task("completed-2", TaskState.failed))
        now[0] = 2.0
        await store.save(task("completed-3", TaskState.canceled))

        self.assertIsNotNone(await store.get("active"))
        self.assertIsNone(await store.get("completed-1"))
        self.assertIsNotNone(await store.get("completed-2"))
        self.assertIsNotNone(await store.get("completed-3"))
        self.assertEqual(
            await store.snapshot(),
            {
                "tasks": 3,
                "active_tasks": 1,
                "terminal_tasks": 2,
                "max_completed_tasks": 2,
                "completed_ttl_seconds": 60,
                "capacity_evictions_total": 1,
                "expirations_total": 0,
            },
        )

    async def test_terminal_ttl_starts_when_active_task_reaches_final_state(
        self,
    ) -> None:
        now = [0.0]
        store = BoundedTaskStore(
            max_completed_tasks=2,
            completed_ttl_seconds=10,
            clock=lambda: now[0],
        )
        await store.save(task("task-1", TaskState.working))
        now[0] = 100.0
        self.assertIsNotNone(await store.get("task-1"))

        await store.save(task("task-1", TaskState.completed))
        now[0] = 109.9
        self.assertIsNotNone(await store.get("task-1"))
        now[0] = 110.0
        self.assertIsNone(await store.get("task-1"))
        self.assertEqual((await store.snapshot())["expirations_total"], 1)

    async def test_prometheus_snapshot_exposes_only_bounded_store_state(self) -> None:
        store = BoundedTaskStore(max_completed_tasks=1, completed_ttl_seconds=30)
        await store.save(task("task-1", TaskState.completed))

        metrics = await store.prometheus_snapshot()

        self.assertIn('a2a_task_store_tasks{state="active"} 0', metrics)
        self.assertIn('a2a_task_store_tasks{state="terminal"} 1', metrics)
        self.assertIn("a2a_task_store_completed_capacity 1", metrics)
        self.assertNotIn("task-1", metrics)

    async def test_delete_is_idempotent(self) -> None:
        store = BoundedTaskStore()
        await store.save(task("task-1", TaskState.completed))

        await store.delete("task-1")
        await store.delete("task-1")

        self.assertIsNone(await store.get("task-1"))

    def test_environment_configuration_is_validated(self) -> None:
        configured = load_task_store(
            {
                "A2A_TASK_MAX_COMPLETED": "25",
                "A2A_TASK_TTL_SECONDS": "90.5",
            }
        )
        self.assertEqual(configured.max_completed_tasks, 25)
        self.assertEqual(configured.completed_ttl_seconds, 90.5)

        invalid = (
            {"A2A_TASK_MAX_COMPLETED": "0"},
            {"A2A_TASK_MAX_COMPLETED": "not-an-integer"},
            {"A2A_TASK_TTL_SECONDS": "0"},
            {"A2A_TASK_TTL_SECONDS": "nan"},
        )
        for environ in invalid:
            with (
                self.subTest(environ=environ),
                self.assertRaisesRegex(RuntimeError, "invalid A2A task"),
            ):
                load_task_store(environ)


if __name__ == "__main__":
    unittest.main()
