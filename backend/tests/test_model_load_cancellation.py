import asyncio
import threading

import unittest

from backend.backends.base import run_model_load_in_thread
from backend.backends.mlx_backend import _run_on_mlx_thread
from backend.backends.pytorch_backend import PyTorchTTSBackend
from backend.services import task_queue


def test_cancelled_mlx_work_waits_for_executor_thread():
    work_started = threading.Event()
    release_work = threading.Event()

    def blocked_work():
        work_started.set()
        release_work.wait()

    async def run_scenario():
        async def run_work():
            await _run_on_mlx_thread(blocked_work)

        work_task = asyncio.create_task(run_work())
        assert await asyncio.to_thread(work_started.wait, 1)

        work_task.cancel()
        await asyncio.sleep(0)
        try:
            assert not work_task.done()
        finally:
            release_work.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError):
            await work_task

    asyncio.run(run_scenario())


def test_cancelled_model_load_waits_for_loader_thread():
    backend = object.__new__(PyTorchTTSBackend)
    backend.model = None
    backend.model_size = "1.7B"
    backend._current_model_size = None

    loader_started = threading.Event()
    release_loader = threading.Event()
    loaded_model = object()

    def load_model_sync(model_size):
        loader_started.set()
        release_loader.wait()
        backend.model = loaded_model
        backend._current_model_size = model_size

    backend._load_model_sync = load_model_sync

    async def run_scenario():
        task_queue.init_queue(force=True)

        async def load_under_gate():
            async with task_queue.generation_operation_gate():
                await backend.load_model_async("0.6B")

        load_task = asyncio.create_task(load_under_gate())
        assert await asyncio.to_thread(loader_started.wait, 1)

        load_task.cancel()
        await asyncio.sleep(0)
        assert not load_task.done(), "cancellation released the gate while its loader thread was still running"

        async def shutdown_and_unload():
            await task_queue.shutdown_queue()
            async with task_queue.generation_operation_gate(allow_shutdown=True):
                backend.model = None

        shutdown_task = asyncio.create_task(shutdown_and_unload())
        await asyncio.sleep(0)
        assert not shutdown_task.done()

        release_loader.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError):
            await load_task
        await shutdown_task
        await asyncio.sleep(0)
        assert backend.model is None

    asyncio.run(run_scenario())


def test_repeated_cancellation_still_waits_for_loader_thread():
    loader_started = threading.Event()
    release_loader = threading.Event()

    def load_model_sync():
        loader_started.set()
        release_loader.wait()

    async def run_scenario():
        load_task = asyncio.create_task(run_model_load_in_thread(load_model_sync))
        assert await asyncio.to_thread(loader_started.wait, 1)

        load_task.cancel()
        await asyncio.sleep(0)
        load_task.cancel()
        await asyncio.sleep(0)
        assert not load_task.done()

        release_loader.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError):
            await load_task

    asyncio.run(run_scenario())


def test_loader_failure_after_cancellation_preserves_cancellation():
    loader_started = threading.Event()
    release_loader = threading.Event()

    def load_model_sync():
        loader_started.set()
        release_loader.wait()
        raise ValueError("loader failed")

    async def run_scenario():
        load_task = asyncio.create_task(run_model_load_in_thread(load_model_sync))
        assert await asyncio.to_thread(loader_started.wait, 1)

        load_task.cancel()
        await asyncio.sleep(0)
        assert not load_task.done()

        release_loader.set()
        with unittest.TestCase().assertRaises(asyncio.CancelledError):
            await load_task

    asyncio.run(run_scenario())
