"""
Serial generation queue — ensures only one TTS inference runs at a time
to avoid GPU contention.
"""

import asyncio
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Coroutine, Literal

# Keep references to fire-and-forget background tasks to prevent GC
_background_tasks: set = set()
_lifecycle_background_tasks: set[asyncio.Task] = set()


@dataclass
class GenerationJob:
    """Queued generation work plus the generation ID it belongs to."""

    generation_id: str
    coro: Coroutine


# Generation queue — serializes TTS inference to avoid GPU contention
_generation_queue: asyncio.Queue = None  # type: ignore  # initialized at startup
_generation_worker_task: asyncio.Task | None = None
_generation_operation_lock: asyncio.Lock | None = None
_generation_accepting = False
_queued_generation_ids: set[str] = set()
_running_generation_tasks: dict[str, asyncio.Task] = {}
_cancelled_generation_ids: set[str] = set()


@asynccontextmanager
async def generation_operation_gate(allow_shutdown: bool = False):
    """Serialize all model loading, inference, and unloading operations."""
    if _generation_operation_lock is None:
        raise RuntimeError("Generation operation gate has not been initialized")
    if not _generation_accepting and not allow_shutdown:
        raise RuntimeError("Generation operation gate is shutting down")
    async with _generation_operation_lock:
        if not _generation_accepting and not allow_shutdown:
            raise RuntimeError("Generation operation gate is shutting down")
        yield


def _close_queued_jobs(
    queue: asyncio.Queue | None = None,
    queued_generation_ids: set[str] | None = None,
) -> None:
    """Close coroutine objects that will not be run during queue shutdown."""
    queue = queue if queue is not None else _generation_queue
    queued_generation_ids = (
        queued_generation_ids if queued_generation_ids is not None else _queued_generation_ids
    )
    if queue is None:
        return
    while not queue.empty():
        job = queue.get_nowait()
        job.coro.close()
        queue.task_done()
        queued_generation_ids.discard(job.generation_id)


async def shutdown_queue() -> None:
    """Cancel the worker and active generation tasks before model teardown."""
    global _generation_worker_task, _generation_queue, _generation_accepting

    _generation_accepting = False
    _close_queued_jobs()
    lifecycle_tasks = list(_lifecycle_background_tasks)
    for task in lifecycle_tasks:
        task.cancel()
    if lifecycle_tasks:
        await asyncio.gather(*lifecycle_tasks, return_exceptions=True)
    running_tasks = list(_running_generation_tasks.values())
    for task in running_tasks:
        task.cancel()
    if running_tasks:
        await asyncio.gather(*running_tasks, return_exceptions=True)
    if _generation_worker_task is not None:
        _generation_worker_task.cancel()
        await asyncio.gather(_generation_worker_task, return_exceptions=True)
    _generation_worker_task = None
    _running_generation_tasks.clear()
    _queued_generation_ids.clear()
    _cancelled_generation_ids.clear()
    _generation_queue = None


def create_background_task(coro) -> asyncio.Task:
    """Create a background task and prevent it from being garbage collected."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def create_lifecycle_background_task(coro) -> asyncio.Task:
    """Create background work that must finish before model teardown."""
    task = create_background_task(coro)
    _lifecycle_background_tasks.add(task)
    task.add_done_callback(_lifecycle_background_tasks.discard)
    return task


async def _generation_worker(
    queue: asyncio.Queue,
    operation_lock: asyncio.Lock,
):
    while True:
        job = await queue.get()
        task = None
        try:
            if job.generation_id in _cancelled_generation_ids:
                _cancelled_generation_ids.discard(job.generation_id)
                continue

            async with operation_lock:
                if job.generation_id in _cancelled_generation_ids:
                    _cancelled_generation_ids.discard(job.generation_id)
                    continue

                task = asyncio.create_task(job.coro)
                _running_generation_tasks[job.generation_id] = task
                _queued_generation_ids.discard(job.generation_id)
                try:
                    await task
                    if asyncio.current_task().cancelling():
                        raise asyncio.CancelledError
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling() or not task.cancelled():
                        raise
        except Exception:
            traceback.print_exc()
            await _force_fail_if_active(
                job.generation_id,
                "Worker exited without writing terminal status",
            )
        finally:
            if task is None:
                job.coro.close()
            if _generation_worker_task is asyncio.current_task():
                _running_generation_tasks.pop(job.generation_id, None)
                _queued_generation_ids.discard(job.generation_id)
            queue.task_done()


async def _force_fail_if_active(generation_id: str, error: str) -> None:
    """Best-effort recovery — flip an active row to failed if the worker
    bailed before writing a terminal status. Catches the case where the gen
    coroutine's own status-write raised (e.g. SQLite lock contention)."""
    try:
        from ..database import Generation as DBGeneration, get_db
        from . import history

        db = next(get_db())
        try:
            gen = db.query(DBGeneration).filter_by(id=generation_id).first()
            if gen is None:
                return
            if (gen.status or "completed") not in ("loading_model", "generating"):
                return
            await history.update_generation_status(
                generation_id=generation_id,
                status="failed",
                db=db,
                error=error,
            )
        finally:
            db.close()
    except Exception:
        traceback.print_exc()


def enqueue_generation(generation_id: str, coro):
    """Add a generation coroutine to the serial queue."""
    if _generation_queue is None:
        coro.close()
        raise RuntimeError("Generation queue has not been initialized")
    if not _generation_accepting:
        coro.close()
        raise RuntimeError("Generation queue is shutting down")

    _queued_generation_ids.add(generation_id)
    _generation_queue.put_nowait(GenerationJob(generation_id=generation_id, coro=coro))


def cancel_generation(generation_id: str) -> Literal["queued", "running"] | None:
    """Cancel a queued or running generation if it is still active."""
    running_task = _running_generation_tasks.get(generation_id)
    if running_task is not None:
        running_task.cancel()
        return "running"

    if generation_id in _queued_generation_ids:
        _queued_generation_ids.discard(generation_id)
        _cancelled_generation_ids.add(generation_id)
        return "queued"

    return None


def init_queue(force: bool = False):
    """Initialize the generation queue and start the worker.

    Must be called once during application startup (inside a running event loop).
    """
    global _generation_queue, _generation_worker_task, _generation_operation_lock
    global _generation_accepting
    global _queued_generation_ids, _running_generation_tasks, _cancelled_generation_ids

    operation_lock = None
    if _generation_worker_task is not None and not _generation_worker_task.done():
        if not force:
            return
        operation_lock = _generation_operation_lock
        old_queue = _generation_queue
        old_queued_generation_ids = _queued_generation_ids
        _generation_worker_task.cancel()
        for task in list(_running_generation_tasks.values()):
            task.cancel()
        _close_queued_jobs(old_queue, old_queued_generation_ids)

    _generation_queue = asyncio.Queue()
    _generation_operation_lock = operation_lock or asyncio.Lock()
    _generation_accepting = True
    _queued_generation_ids = set()
    _running_generation_tasks = {}
    _cancelled_generation_ids = set()
    _generation_worker_task = create_background_task(
        _generation_worker(_generation_queue, _generation_operation_lock)
    )
