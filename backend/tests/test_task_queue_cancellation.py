import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.routes import models as model_routes
from backend.services import task_queue


@pytest.mark.asyncio
async def test_queued_generation_does_not_start_before_operation_gate():
    task_queue.init_queue(force=True)
    holder_started = asyncio.Event()
    release_holder = asyncio.Event()
    generation_started = asyncio.Event()

    async def holder():
        async with task_queue.generation_operation_gate():
            holder_started.set()
            await release_holder.wait()

    async def generation():
        generation_started.set()

    holder_task = asyncio.create_task(holder())
    await asyncio.wait_for(holder_started.wait(), timeout=1)
    task_queue.enqueue_generation("gen-waiting", generation())
    while not task_queue._generation_queue.empty():
        await asyncio.sleep(0)
    await asyncio.sleep(0)

    started_before_release = generation_started.is_set()

    release_holder.set()
    await holder_task
    await asyncio.wait_for(generation_started.wait(), timeout=1)
    await task_queue.shutdown_queue()

    assert not started_before_release


@pytest.mark.asyncio
async def test_cancel_queued_generation_skips_execution():
    task_queue.init_queue(force=True)

    running_started = asyncio.Event()
    release_running = asyncio.Event()
    queued_ran = asyncio.Event()

    async def running_job():
        running_started.set()
        await release_running.wait()

    async def queued_job():
        queued_ran.set()

    task_queue.enqueue_generation("gen-running", running_job())
    await asyncio.wait_for(running_started.wait(), timeout=1)

    task_queue.enqueue_generation("gen-queued", queued_job())
    assert task_queue.cancel_generation("gen-queued") == "queued"

    release_running.set()
    await asyncio.sleep(0.1)

    assert not queued_ran.is_set()


@pytest.mark.asyncio
async def test_cancel_running_generation_cancels_task():
    task_queue.init_queue(force=True)

    running_started = asyncio.Event()
    running_cancelled = asyncio.Event()

    async def running_job():
        running_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            running_cancelled.set()
            raise

    task_queue.enqueue_generation("gen-running", running_job())
    await asyncio.wait_for(running_started.wait(), timeout=1)

    assert task_queue.cancel_generation("gen-running") == "running"
    await asyncio.wait_for(running_cancelled.wait(), timeout=1)


@pytest.mark.asyncio
async def test_shutdown_queue_rejects_new_generations_while_draining():
    task_queue.init_queue(force=True)
    running_started = asyncio.Event()
    cancellation_received = asyncio.Event()
    allow_running_exit = asyncio.Event()

    async def running_job():
        running_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_received.set()
            await allow_running_exit.wait()
            raise

    task_queue.enqueue_generation("gen-running", running_job())
    await asyncio.wait_for(running_started.wait(), timeout=1)

    shutdown = asyncio.create_task(task_queue.shutdown_queue())
    await asyncio.wait_for(cancellation_received.wait(), timeout=1)

    async def new_job():
        raise AssertionError("new generation must not execute during shutdown")

    with pytest.raises(RuntimeError, match="shutting down"):
        task_queue.enqueue_generation("gen-new", new_job())

    allow_running_exit.set()
    await asyncio.wait_for(shutdown, timeout=1)


@pytest.mark.asyncio
async def test_generation_operation_gate_serializes_direct_operations():
    task_queue.init_queue(force=True)
    active = 0
    max_active = 0
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def operation(wait_for_release: bool):
        nonlocal active, max_active
        async with task_queue.generation_operation_gate():
            active += 1
            max_active = max(max_active, active)
            if wait_for_release:
                first_started.set()
                await release_first.wait()
            active -= 1

    first = asyncio.create_task(operation(True))
    await asyncio.wait_for(first_started.wait(), timeout=1)
    second = asyncio.create_task(operation(False))
    await asyncio.sleep(0)
    assert max_active == 1
    assert not second.done()

    release_first.set()
    await asyncio.gather(first, second)
    assert max_active == 1


@pytest.mark.asyncio
async def test_generation_operation_gate_rejects_operations_after_shutdown():
    task_queue.init_queue(force=True)
    await task_queue.shutdown_queue()

    with pytest.raises(RuntimeError, match="shutting down"):
        async with task_queue.generation_operation_gate():
            pass


@pytest.mark.asyncio
async def test_waiting_operation_is_rejected_after_shutdown_starts():
    task_queue.init_queue(force=True)
    holder_started = asyncio.Event()
    release_holder = asyncio.Event()

    async def holder():
        async with task_queue.generation_operation_gate():
            holder_started.set()
            await release_holder.wait()

    async def waiting_operation():
        async with task_queue.generation_operation_gate():
            raise AssertionError("operation entered after shutdown")

    holder_task = asyncio.create_task(holder())
    await asyncio.wait_for(holder_started.wait(), timeout=1)
    waiting_task = asyncio.create_task(waiting_operation())
    await asyncio.sleep(0)

    shutdown_task = asyncio.create_task(task_queue.shutdown_queue())
    await asyncio.wait_for(shutdown_task, timeout=1)
    release_holder.set()

    with pytest.raises(RuntimeError, match="shutting down"):
        await asyncio.wait_for(waiting_task, timeout=1)
    await holder_task


@pytest.mark.asyncio
async def test_force_reinitialization_keeps_old_work_on_shared_gate():
    task_queue.init_queue(force=True)
    previous_worker = task_queue._generation_worker_task
    job_started = asyncio.Event()
    cancellation_received = asyncio.Event()
    release_job = asyncio.Event()
    new_operation_started = asyncio.Event()

    async def old_job():
        job_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_received.set()
            await release_job.wait()
            raise

    async def new_operation():
        async with task_queue.generation_operation_gate():
            new_operation_started.set()

    task_queue.enqueue_generation("gen-old", old_job())
    await asyncio.wait_for(job_started.wait(), timeout=1)

    task_queue.init_queue(force=True)
    await asyncio.wait_for(cancellation_received.wait(), timeout=1)
    new_task = asyncio.create_task(new_operation())
    await asyncio.sleep(0)
    entered_before_release = new_operation_started.is_set()

    release_job.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(previous_worker, timeout=1)
    await asyncio.wait_for(new_task, timeout=1)
    await task_queue.shutdown_queue()

    assert not entered_before_release


@pytest.mark.asyncio
async def test_force_reinitialization_stops_previous_worker():
    task_queue.init_queue(force=True)
    previous_worker = task_queue._generation_worker_task
    job_started = asyncio.Event()
    release_job = asyncio.Event()

    async def job():
        job_started.set()
        await release_job.wait()

    task_queue.enqueue_generation("gen-old", job())
    await asyncio.wait_for(job_started.wait(), timeout=1)

    task_queue.init_queue(force=True)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(previous_worker, timeout=1)

    assert previous_worker.done()
    await task_queue.shutdown_queue()


@pytest.mark.asyncio
async def test_force_reinitialization_stops_worker_when_job_suppresses_cancellation():
    task_queue.init_queue(force=True)
    previous_worker = task_queue._generation_worker_task
    job_started = asyncio.Event()

    async def job():
        job_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return

    task_queue.enqueue_generation("gen-old", job())
    await asyncio.wait_for(job_started.wait(), timeout=1)

    task_queue.init_queue(force=True)
    worker_exited = False
    try:
        await asyncio.wait_for(asyncio.shield(previous_worker), timeout=0.1)
    except asyncio.CancelledError:
        worker_exited = True
    except TimeoutError:
        previous_worker.cancel()
        await asyncio.gather(previous_worker, return_exceptions=True)

    await task_queue.shutdown_queue()
    assert worker_exited


@pytest.mark.asyncio
async def test_model_download_waits_for_operation_gate():
    task_queue.init_queue(force=True)
    holder_started = asyncio.Event()
    release_holder = asyncio.Event()
    load_started = asyncio.Event()
    load_finished = asyncio.Event()

    async def holder():
        async with task_queue.generation_operation_gate():
            holder_started.set()
            await release_holder.wait()

    async def load_model():
        load_started.set()
        load_finished.set()

    class TaskManager:
        def start_download(self, model_name):
            pass

        def complete_download(self, model_name):
            pass

        def error_download(self, model_name, error):
            raise AssertionError(error)

    class ProgressManager:
        def update_progress(self, **kwargs):
            pass

    holder_task = asyncio.create_task(holder())
    await asyncio.wait_for(holder_started.wait(), timeout=1)

    with (
        patch("backend.backends.get_model_config", return_value=object()),
        patch("backend.backends.get_model_load_func", return_value=load_model),
        patch.object(model_routes, "get_task_manager", return_value=TaskManager()),
        patch.object(model_routes, "get_progress_manager", return_value=ProgressManager()),
    ):
        await model_routes.trigger_model_download(SimpleNamespace(model_name="test-model"))

    await asyncio.sleep(0)
    started_before_release = load_started.is_set()
    release_holder.set()
    await holder_task
    await asyncio.wait_for(load_finished.wait(), timeout=1)
    await task_queue.shutdown_queue()

    assert not started_before_release


@pytest.mark.asyncio
async def test_shutdown_waits_for_lifecycle_background_task():
    task_queue.init_queue(force=True)
    task_started = asyncio.Event()
    cancellation_received = asyncio.Event()
    release_task = asyncio.Event()

    async def lifecycle_work():
        task_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_received.set()
            await release_task.wait()
            raise

    lifecycle_task = task_queue.create_lifecycle_background_task(lifecycle_work())
    await asyncio.wait_for(task_started.wait(), timeout=1)

    shutdown_task = asyncio.create_task(task_queue.shutdown_queue())
    await asyncio.wait_for(cancellation_received.wait(), timeout=1)
    assert not shutdown_task.done()

    release_task.set()
    await asyncio.wait_for(shutdown_task, timeout=1)
    assert lifecycle_task.done()
