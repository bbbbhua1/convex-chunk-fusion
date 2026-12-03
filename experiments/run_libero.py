"""Closed-loop LIBERO evaluation of pi0.5 with action-chunk post-processing methods.

One worker process evaluates a list of (suite, task, episode) jobs against one policy server.
Observation preprocessing is identical to openpi/examples/libero/main.py. Inference delay is
emulated by the "naive asynchronous" protocol: the chunk queried at step t (from the observation
at step t) only becomes executable at step t + d; meanwhile the previous plan keeps running and
the first d actions of the new chunk are discarded as stale.

Example:
  python -m experiments.run_libero --port 8200 --method ccf --delay 2 --jobs jobs.txt --out OUT
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pathlib
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ccf.methods import make_method  # noqa: E402
from ccf.metrics import summarize_episode  # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
ENV_RES = 256
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def quat2axisangle(quat):
    quat = quat.copy()
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def make_env(task, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=ENV_RES, camera_widths=ENV_RES)
    env.seed(seed)
    return env, task.language


def make_element(obs, prompt, resize):
    from openpi_client import image_tools
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize, resize))
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                             obs["robot0_gripper_qpos"])),
        "prompt": str(prompt),
    }, img


def run_episode(env, init_state, prompt, client, method, args, rng, max_steps):
    env.reset()
    method.reset()
    obs = env.set_init_state(init_state)
    for _ in range(args.num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    C, d = args.replan_steps, args.delay
    plan, plan_t0 = None, 0
    prev_R, prev_tq = None, 0
    pending = None
    executed, eef_pos, eef_quat, switch_steps = [], [obs["robot0_eef_pos"].copy()], [obs["robot0_eef_quat"].copy()], []
    chunks, infos, infer_times, frames = [], [], [], []
    done = False

    def activate(R, tq, tnow):
        nonlocal plan, plan_t0, prev_R, prev_tq
        chunk = R[tnow - tq:]
        if plan is not None:
            prev_plan = plan[tnow - plan_t0:]
            prev_raw = prev_R[tnow - prev_tq:]
            m = min(len(prev_plan), len(prev_raw), len(chunk))
            prev_plan, prev_raw = prev_plan[:m], prev_raw[:m]
        else:
            prev_plan = prev_raw = np.zeros((0, R.shape[1]))
        ex = np.asarray(executed) if executed else np.zeros((0, R.shape[1]))
        new_plan, info = method.process(chunk, prev_plan, prev_raw, ex)
        info = dict(info)
        info.update({"t": tnow, "tq": tq, "overlap": len(prev_plan)})
        infos.append(info)
        plan, plan_t0, prev_R, prev_tq = new_plan, tnow, R, tq
        switch_steps.append(tnow)

    for t in range(max_steps):
        if t % C == 0:
            element, img = make_element(obs, prompt, args.resize_size)
            t0 = time.perf_counter()
            R = np.asarray(client.infer(element)["actions"], dtype=np.float64)
            infer_times.append(time.perf_counter() - t0)
            assert len(R) >= C + d, (len(R), C, d)
            if args.noise > 0:
                R = R.copy()
                R[:, :6] += rng.normal(0.0, args.noise, size=R[:, :6].shape)
            chunks.append(R)
            if plan is None or d == 0:
                activate(R, t, t)
            else:
                pending = (R, t)
            if args.save_video:
                frames.append(img)
        if pending is not None and t == pending[1] + d:
            activate(pending[0], pending[1], t)
            pending = None
        action = plan[t - plan_t0]
        obs, reward, done, info = env.step(action.tolist())
        executed.append(np.asarray(action, dtype=np.float64))
        eef_pos.append(obs["robot0_eef_pos"].copy())
        eef_quat.append(obs["robot0_eef_quat"].copy())
        if done:
            break
    return {
        "success": bool(done), "steps": len(executed), "executed": np.asarray(executed),
        "eef_pos": np.asarray(eef_pos), "eef_quat": np.asarray(eef_quat), "chunks": chunks,
        "switch_steps": switch_steps, "infos": infos, "infer_times": infer_times, "frames": frames,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--jobs", required=True, help="file with lines 'suite task_id episode_idx'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="raw")
    ap.add_argument("--method_kwargs", default="{}")
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--replan_steps", type=int, default=5)
    ap.add_argument("--resize_size", type=int, default=224)
    ap.add_argument("--num_steps_wait", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save_video", action="store_true")
    ap.add_argument("--save_traj", action="store_true", help="store full per-episode trajectories (pickle)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    out = pathlib.Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    jobs = [ln.split() for ln in open(args.jobs) if ln.strip()]
    method = make_method(args.method, **json.loads(args.method_kwargs))
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    bdict = benchmark.get_benchmark_dict()
    env_key, env, prompt, suites = None, None, None, {}
    summary_path = out / f"summary_{os.getpid()}.jsonl"
    for suite, tid, eid in jobs:
        tid, eid = int(tid), int(eid)
        tag = f"{suite}_t{tid:02d}_e{eid:02d}"
        if (out / "episodes" / f"{tag}.done").exists():
            continue
        if suite not in suites:
            suites[suite] = bdict[suite]()
        ts = suites[suite]
        if env_key != (suite, tid):
            if env is not None:
                env.close()
            env, prompt = make_env(ts.get_task(tid), args.seed)
            env_key = (suite, tid)
        init_states = ts.get_task_init_states(tid)
        rng = np.random.default_rng(1000 * tid + eid)
        t0 = time.time()
        try:
            ep = run_episode(env, init_states[eid], prompt, client, method, args, rng, MAX_STEPS[suite])
        except Exception as e:  # keep the worker alive; record the failure
            logging.exception("episode %s crashed: %s", tag, e)
            continue
        stats = summarize_episode(ep["eef_pos"], ep["eef_quat"], ep["executed"], ep["switch_steps"])
        st = [i.get("solve_time", 0.0) for i in ep["infos"]]
        it = [i.get("iters", 0) for i in ep["infos"]]
        row = {"suite": suite, "task": tid, "episode": eid, "success": ep["success"], "steps": ep["steps"],
               "method": method.name, "delay": args.delay, "noise": args.noise, "wall": time.time() - t0,
               "solve_time_mean": float(np.mean(st)) if st else 0.0, "solve_time_max": float(np.max(st)) if st else 0.0,
               "iters_mean": float(np.mean(it)) if it else 0.0, "infer_time_mean": float(np.mean(ep["infer_times"])),
               **stats}
        with open(summary_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if args.save_traj:
            keep = {k: v for k, v in ep.items() if k != "frames"}
            with open(out / "episodes" / f"{tag}.pkl", "wb") as f:
                pickle.dump(keep, f)
        if args.save_video and ep["frames"]:
            import imageio
            imageio.mimwrite(out / "episodes" / f"{tag}.mp4", ep["frames"], fps=4)
        (out / "episodes" / f"{tag}.done").touch()
        logging.info("%s %s success=%s steps=%d jerk_tr=%.1f", method.name, tag, ep["success"], ep["steps"],
                     stats["jerk_tr_mean"])
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
