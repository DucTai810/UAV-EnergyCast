"""EXP59 CPU benchmark: stage-separated throughput for six pipelines x 1/5/10/20 agents, then
separate 5, 15 and 30 min paced 1 Hz runs of the complete V5 mission pipeline (20 agents).
Usage: exp59_benchmark.py throughput | paced <minutes> | summarise
Writes results/EXP59_cpu_application/.
"""
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import _v5path  # noqa: F401
import numpy as np
import pandas as pd
import psutil
import torch

from energycast.mission_intelligence import default_stations, rank_candidates, reassign, station_recommendation
from energycast_v5.baselines import moving_average
from energycast_v5.common import PROJECT, RESULTS, RunLog, sha256, utc_now, write_json
from energycast_v5.experiment_data import frames_for
from energycast_v5.inference import V5ModelBank, prefix_spent_wh, window_at
from energycast_v5.models import parameter_count
from energycast_v5.motion_data import splits
from energycast_v5.range_tasks import crossing_within, extrapolated_range
from energycast_v5.uncertainty import paired_scenario_bounds

CFG_PATH = PROJECT / "configs/v5/EXP59_cpu_benchmark.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
OUT = RESULTS / "EXP59_cpu_application"
DIRECTION = "AMOVFLY_to_M100D"          # AMOVFLY agents with the AMOVFLY-trained (within-domain) models
BUDGET_WH, RESERVE = 10.0, 0.1
STATIONS = default_stations()
MISSION = dict(id="BENCH-TRAFFIC", kind="traffic", waypoints_xy_m=[[850, 800]], service_s=15, hover_s=5)
STAGE_KEYS = ("inference_ms", "integration_range_ms", "uncertainty_ms", "mission_ms", "serialisation_ms")    # keys of Pipeline.run's result


class Fleet:
    def __init__(self, n=20):
        tab = splits()
        self.flights = sorted(tab[(tab.dataset == "AMOVFLY") & (tab.split == "test")].flight_id)[:n]
        self.frames = frames_for(self.flights)
        rng = np.random.default_rng(59)
        self.xy = {f: [float(rng.uniform(600, 1100)), float(rng.uniform(600, 1000))] for f in self.flights}

    def windows(self, tick, n):
        x5, x3, spent, ids = [], [], [], []
        origin = 29 + tick % 300
        for f in self.flights[:n]:
            w = window_at(self.frames[f], origin)
            s = prefix_spent_wh(self.frames[f], origin) if w is not None else None
            if w is None or s is None:
                continue
            x5.append(w[0]); x3.append(w[1]); spent.append(s); ids.append(f)
        return (np.stack(x5) if x5 else None), (np.stack(x3) if x3 else None), np.asarray(spent), ids


class Pipeline:
    def __init__(self, name):
        self.name = name
        ge = json.loads((RESULTS / "EXP55_trajectory_range/gate_E.json").read_text(encoding="utf-8"))["directions"][DIRECTION]["arms"]["GE_v5"]
        self.v5p, self.v5s = ge["power"], ge["speed"]
        inc = {"V4_frozen": ("EXP19_frozen",), "Statistical": ("SelectedMA_power",), "Independent_neural": ("D_power_only", "E_speed_only"),
               "Joint_CEM_Net": ("J",), "Joint_uncertainty": ("J",)}.get(name)
        if name == "Complete_V5_mission":
            inc = (("J",) if self.v5p == "J_power" else ("D_power_only",)) + (("Downstream",) if self.v5s == "Downstream" else ())
        self.bank = V5ModelBank(DIRECTION, include=inc)
        if name == "Joint_uncertainty":
            cal = json.loads((RESULTS / "EXP56_joint_uncertainty/calibrators.json").read_text(encoding="utf-8"))
            self.pairs = cal[DIRECTION]["paired_pairs"]
            from energycast_v5.experiment_data import direction_data
            # ratios recomputed exactly as EXP56 does (calibration split, V5 arm), kept in memory
            from energycast_v5.range_tasks import trajectories
            w = direction_data(DIRECTION)["calibration"]
            power, speed, _ = trajectories(DIRECTION, "calibration", w)
            pw, sp = power["J_power"], speed["J_speed"]
            self.r_e = (w.power.sum(1) / 3600) / np.maximum(pw.sum(1) / 3600, 60 / 3600)
            self.r_d = w.speed.sum(1) / np.maximum(sp.sum(1), 10.0)
        self.models = {k: v for k, v in self.bank.neural.items()}

    def parameters(self):
        return int(sum(parameter_count(m) for ms in self.models.values() for m in ms))

    def run(self, x5, x3, spent, ids, fleet):
        t = {}
        a = time.perf_counter()
        pr = self.bank.predict(x5, x3)
        b = time.perf_counter()
        t["inference_ms"] = 1000 * (b - a)
        if self.name == "V4_frozen":
            p, s = pr["power"]["EXP19_frozen"], pr["speed"]["Observed"]
        elif self.name == "Statistical":
            p, s = pr["power"]["SelectedMA_power"], moving_average(x5[:, :, 1], self.bank.stat["selected_ma_window_s"])
        elif self.name == "Independent_neural":
            p, s = pr["power"]["D_power_only"], pr["speed"]["E_speed_only"]
        elif self.name in ("Joint_CEM_Net", "Joint_uncertainty"):
            p, s = pr["power"]["J_power"], pr["speed"]["J_speed"]
        else:
            p = pr["power"]["J_power" if self.v5p == "J_power" else "D_power_only"]
            s = pr["speed"]["J_speed" if self.v5s == "J_speed" else "Downstream"]
        avail = BUDGET_WH * (1 - RESERVE) - spent
        c = time.perf_counter()
        ok = avail > 0
        e60, d60 = p.sum(1) / 3600, s.sum(1)
        if ok.any():
            crossing_within(p[ok], s[ok], avail[ok])
        speed = x5[:, -1, 1] if self.name == "V4_frozen" else d60 / 60
        extrapolated_range(e60, speed, np.maximum(avail, 0))
        d = time.perf_counter()
        t["integration_range_ms"] = 1000 * (d - c)
        if self.name == "Joint_uncertainty" and ok.any():
            paired_scenario_bounds(e60[ok], d60[ok], avail[ok], self.r_e, self.r_d, (0.9,))
        e = time.perf_counter()
        t["uncertainty_ms"] = 1000 * (e - d)
        out = dict(power_avg_w=(p.mean(1)).round(3).tolist(), speed_avg_mps=(s.mean(1)).round(3).tolist(), ids=ids)
        if self.name == "Complete_V5_mission":
            agents = [dict(id=f"V-{i + 1:02}", flight_id=f, xy_m=fleet.xy[f], remaining_wh=BUDGET_WH - spent[i], reserve_wh=BUDGET_WH * RESERVE,
                           speed_mps=float(s[i].mean()), power_w=float(p[i].mean()), available=True, busy_until_s=0, uav_type="virtual") for i, f in enumerate(ids)]
            alloc = rank_candidates(agents, dict(MISSION, arrival_s=0, deadline_s=300), STATIONS, "V5_method")
            charging = [station_recommendation(ag, STATIONS) for ag in agents]
            rth = [min(STATIONS, key=lambda st: float(np.linalg.norm(np.asarray(st["xy_m"]) - ag["xy_m"])))["id"] for ag in agents]
            switch = reassign("V-01", alloc, "ENERGY_MARGIN", 0, current_margin_wh=-1)
            out.update(allocation=alloc, charging=charging, rth=rth, reassignment=switch)
        f = time.perf_counter()
        t["mission_ms"] = 1000 * (f - e)
        json.dumps(out, default=float)
        t["serialisation_ms"] = 1000 * (time.perf_counter() - f)
        return t


def hardware():
    power = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
    return dict(platform=platform.platform(), processor=platform.processor(), physical_cores=psutil.cpu_count(logical=False),
                logical_cores=psutil.cpu_count(), RAM_bytes=psutil.virtual_memory().total, power_plan=power.stdout.strip(),
                software={x: importlib.metadata.version(x) for x in ("torch", "numpy", "pandas", "psutil", "xgboost", "scikit-learn")},
                concurrent_python=[dict(pid=p.pid, cmd=" ".join(p.info["cmdline"] or [])[-120:]) for p in psutil.process_iter(["name", "cmdline"])
                                   if p.info["name"] == "python.exe" and p.pid != os.getpid()])


def throughput():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol_throughput.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH), hardware=hardware(),
                                                     torch_threads=torch.get_num_threads(), script_sha256=sha256(Path(__file__))))
    fleet = Fleet()
    rows, models = [], []
    for name in CFG["pipelines"]:
        pipe = Pipeline(name)
        recs = [r for rs in pipe.bank.records.values() for r in rs]
        models.append(dict(pipeline=name, parameters=pipe.parameters(), neural_members=len(recs),
                           checkpoint_bytes=int(sum((PROJECT / r["checkpoint"]).stat().st_size for r in recs)),
                           frozen_v4_components="EXP19 point+quantile heads" if name == "V4_frozen" else ""))
        for n in CFG["fleet_sizes"]:
            for k in range(CFG["throughput"]["warmup_calls"] + CFG["throughput"]["calls_per_configuration"]):
                a = time.perf_counter()
                x5, x3, spent, ids = fleet.windows(k, n)
                w = time.perf_counter()
                if x5 is None:
                    continue
                st = pipe.run(x5, x3, spent, ids, fleet)
                total = 1000 * (time.perf_counter() - a)
                if k >= CFG["throughput"]["warmup_calls"]:
                    rows.append(dict(pipeline=name, agents=n, call=k, available_agents=len(ids), window_ms=1000 * (w - a), total_ms=total, **st))
            print(name, n, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "throughput_calls.csv", index=False)
    pd.DataFrame(models).to_csv(OUT / "pipeline_models.csv", index=False)


def paced(minutes):
    OUT.mkdir(parents=True, exist_ok=True)
    ticks = int(minutes * 60)
    raw = OUT / f"paced_{minutes}min_ticks.csv"
    if raw.exists():
        raise FileExistsError(f"preserve {raw}")
    write_json(OUT / f"protocol_paced_{minutes}min.json", dict(created_utc=utc_now(), config=CFG, config_sha256=sha256(CFG_PATH), hardware=hardware(),
                                                               torch_threads=torch.get_num_threads(), script_sha256=sha256(Path(__file__))))
    fleet = Fleet()
    pipe = Pipeline("Complete_V5_mission")
    proc = psutil.Process()
    warm, k = 0, 0
    while warm < 5:        # warm-up on ticks with a complete window: the first origins have none (attempt 1 failed here)
        x5, x3, spent, ids = fleet.windows(k, 20)
        if x5 is not None:
            pipe.run(x5, x3, spent, ids, fleet)
            warm += 1
        k += 1
        if k > 300:
            raise RuntimeError("no complete window for warm-up")
    psutil.cpu_percent()
    base = time.perf_counter()
    with raw.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for tick in range(ticks):
            scheduled = base + tick * CFG["paced_streaming"]["tick_s"]
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            begin = time.perf_counter()
            x5, x3, spent, ids = fleet.windows(tick, 20)
            st = pipe.run(x5, x3, spent, ids, fleet) if x5 is not None else dict.fromkeys(STAGE_KEYS, float("nan"))   # same columns every tick
            end = time.perf_counter()
            cpu = proc.cpu_times()
            row = dict(tick=tick, origin_s=29 + tick % 300, available_agents=len(ids), processing_ms=1000 * (end - begin),
                       queue_delay_ms=max(0.0, 1000 * (begin - scheduled)), completion_from_schedule_ms=1000 * (end - scheduled),
                       deadline_miss=end > scheduled + CFG["update_deadline_s"], RSS_bytes=proc.memory_info().rss, cpu_total_s=cpu.user + cpu.system,
                       system_cpu_percent=psutil.cpu_percent(), **st)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if tick % 60 == 59:
                stream.flush()
                print(minutes, "min run tick", tick + 1, round(row["processing_ms"], 1), "ms", flush=True)


def summarise():
    t = pd.read_csv(OUT / "throughput_calls.csv")
    stages = ["window_ms", "inference_ms", "integration_range_ms", "uncertainty_ms", "mission_ms", "serialisation_ms", "total_ms"]
    rows = []
    for (p, n), g in t.groupby(["pipeline", "agents"]):
        r = dict(pipeline=p, agents=n, calls=len(g), mean_available_agents=g.available_agents.mean(),
                 throughput_agent_forecasts_per_s=float(g.available_agents.sum() / (g.total_ms.sum() / 1000)))
        for s in stages:
            r.update({f"{s}_p50": g[s].quantile(.5), f"{s}_p95": g[s].quantile(.95), f"{s}_p99": g[s].quantile(.99), f"{s}_max": g[s].max()})
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "throughput_summary.csv", index=False)
    paced_rows, gate_runs = [], []
    for m in CFG["paced_streaming"]["durations_min"]:
        path = OUT / f"paced_{m}min_ticks.csv"
        if not path.exists():
            continue
        g = pd.read_csv(path)
        r = dict(duration_min=m, ticks=len(g), p50_ms=g.processing_ms.quantile(.5), p95_ms=g.processing_ms.quantile(.95),
                 p99_ms=g.processing_ms.quantile(.99), max_ms=g.processing_ms.max(), deadline_misses=int(g.deadline_miss.sum()),
                 max_queue_delay_ms=g.queue_delay_ms.max(), availability=float(g.available_agents.sum() / (20 * len(g))),
                 peak_RSS_bytes=int(g.RSS_bytes.max()), RSS_growth_bytes=int(g.RSS_bytes.iloc[-1] - g.RSS_bytes.iloc[0]),
                 mean_process_cpu_percent_one_core=float((g.cpu_total_s.iloc[-1] - g.cpu_total_s.iloc[0]) / len(g) * 100),
                 mean_system_cpu_percent=float(g.system_cpu_percent.mean()))
        paced_rows.append(r)
        gate_runs.append(r)
    pd.DataFrame(paced_rows).to_csv(OUT / "paced_summary.csv", index=False)
    if gate_runs:
        ok = all(r["deadline_misses"] == 0 and r["p99_ms"] < 1000 for r in gate_runs) and \
            all(r["RSS_growth_bytes"] < 100e6 for r in gate_runs if r["duration_min"] == 30)
        part = all(r["deadline_misses"] <= .01 * r["ticks"] and r["p99_ms"] < 1000 for r in gate_runs)
        complete = len(gate_runs) == len(CFG["paced_streaming"]["durations_min"])
        write_json(OUT / "gate_I.json", dict(evaluated_utc=utc_now(), rule=CFG["gate_I"], runs=gate_runs, all_runs_present=complete,
                                              decision=("PASS" if ok and complete else "PARTIAL" if part else "FAIL")))


if __name__ == "__main__":
    torch.set_num_threads(CFG["torch_threads"])
    mode = sys.argv[1]
    log = RunLog(f"EXP59-{mode}" + (f"-{sys.argv[2]}" if len(sys.argv) > 2 else ""), Path(__file__))
    try:
        if mode == "throughput":
            throughput()
        elif mode == "paced":
            paced(int(sys.argv[2]))
        else:
            summarise()
        log.close("completed", "results/EXP59_cpu_application/")
    except Exception as error:
        log.close("error", note=repr(error))
        raise
