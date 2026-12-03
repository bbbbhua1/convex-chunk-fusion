"""Batched websocket policy server for pi0.5-LIBERO (original code; protocol-compatible with openpi).

The stock openpi server runs one forward pass per request. When many simulation workers share a
GPU, requests are serialised and the GPU is mostly idle per call. This server collects requests
that arrive within a short window, pads them to a fixed bucket size (to avoid re-compilation),
runs a single batched flow-matching sample, and returns each client its own chunk. Every sample
uses its own noise, exactly as in sequential calls.

Run with the openpi environment:
  python tools/batched_server.py --port 8300 --max_batch 16
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
import websockets.asyncio.server as _server
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi_client import msgpack_numpy

BUCKETS = (1, 2, 4, 8, 16, 24, 32)


class BatchedPolicy:
    def __init__(self, policy, max_batch: int, wait_ms: float):
        self.p = policy
        self.max_batch = max_batch
        self.wait = wait_ms / 1000.0
        self.queue: asyncio.Queue = asyncio.Queue()
        self.n_batches = 0
        self.n_requests = 0

    def _bucket(self, b):
        for s in BUCKETS:
            if s >= b:
                return s
        return b

    def infer_batch(self, obs_list):
        inputs = [self.p._input_transform(jax.tree.map(lambda x: x, o)) for o in obs_list]
        B = len(inputs)
        Bp = self._bucket(B)
        padded = inputs + [inputs[0]] * (Bp - B)
        batched = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *padded)
        self.p._rng, rng = jax.random.split(self.p._rng)
        observation = _model.Observation.from_dict(batched)
        t0 = time.monotonic()
        actions = np.asarray(self.p._sample_actions(rng, observation, **self.p._sample_kwargs))
        dt = time.monotonic() - t0
        state = np.asarray(batched["state"])
        outs = []
        for i in range(B):
            out = self.p._output_transform({"state": state[i], "actions": actions[i]})
            out["policy_timing"] = {"infer_ms": dt * 1000, "batch": B, "bucket": Bp}
            outs.append(out)
        return outs

    def warmup(self, example):
        for b in BUCKETS:
            if b > self._bucket(self.max_batch):
                break
            t0 = time.time()
            self.infer_batch([example] * b)
            logging.info("warm-up bucket %d: %.1f s", b, time.time() - t0)

    async def submit(self, obs):
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((obs, fut))
        return await fut

    async def run(self):
        loop = asyncio.get_running_loop()
        while True:
            items = [await self.queue.get()]
            deadline = time.monotonic() + self.wait
            while len(items) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), remaining))
                except asyncio.TimeoutError:
                    break
            try:
                outs = await loop.run_in_executor(None, self.infer_batch, [o for o, _ in items])
                for (_, fut), out in zip(items, outs):
                    fut.set_result(out)
            except Exception as e:  # propagate to every waiting client
                for _, fut in items:
                    if not fut.done():
                        fut.set_exception(e)
            self.n_batches += 1
            self.n_requests += len(items)
            if self.n_batches % 500 == 0:
                logging.info("batches %d, mean batch %.2f", self.n_batches, self.n_requests / self.n_batches)


def example_obs():
    return {
        "observation/image": np.zeros((224, 224, 3), np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), np.uint8),
        "observation/state": np.zeros(8, np.float32),
        "prompt": "pick up the black bowl",
    }


async def main_async(args):
    cfg = _config.get_config("pi05_libero")
    policy = _policy_config.create_trained_policy(cfg, "gs://openpi-assets/checkpoints/pi05_libero")
    batched = BatchedPolicy(policy, args.max_batch, args.wait_ms)
    batched.warmup(example_obs())
    metadata = policy.metadata
    asyncio.create_task(batched.run())

    async def handler(ws):
        packer = msgpack_numpy.Packer()
        await ws.send(packer.pack(metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await ws.recv())
                out = await batched.submit(obs)
                await ws.send(packer.pack(out))
            except Exception as e:  # noqa: BLE001
                import websockets
                if isinstance(e, websockets.ConnectionClosed):
                    break
                await ws.send(traceback.format_exc())
                await ws.close()
                break

    async with _server.serve(handler, "0.0.0.0", args.port, compression=None, max_size=None) as server:
        logging.info("batched server listening on %d", args.port)
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--max_batch", type=int, default=16)
    ap.add_argument("--wait_ms", type=float, default=8.0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    asyncio.run(main_async(ap.parse_args()))
