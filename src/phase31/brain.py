"""Persistent, full v630 C0 runtime on the locked Brian2 Cython scheduler.

One Brain at a time per process: Brian's default clock and runtime RNG are global.
The model builder and native taste inputs come directly from the pinned source.
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import brian2 as b2
import numpy as np
import pandas as pd
from brian2.codegen.generators.cython_generator import _BUFFER_SIZE

from src.circuits import COMP, CON, MODEL_SHA, ROOT, official_ids, protocol, sha

DT = 0.0001
SHAPE = (127400, 14687178)
NATIVE = {"sugar100": ("neu_sugar", 100), "water160": ("neu_water", 160)}
GRAPH_SHA = (
    "e6b71e17671a9bdb05f55e4bc6774640a1418cb7a05125e0fc994ad40f9bfdfb",
    "94db8c650533bc36ffa3223f2e62325d5648b8d6bd31c3a4e1c804628c7557b3",
)
STATE_NAMES = ("v", "g", "lastspike", "not_refractory", "rfc")
BUFFER_NAMES = ("rand", "randn")
CHECKPOINT_VERSION = 1


class PreparedNetwork(b2.Network):
    """Use Network.run's real timestep loop, preparing its fixed objects once.

    This is restricted to our immutable schedule, clock step, and graph. Online
    pulses only update a Python event inbox. No generated code is replaced.
    Brian's C++ queue prepare rebuilds a source lookup over all 14.7M edges.
    """

    def __init__(self, *objects, reuse_preparation):
        super().__init__(*objects)
        self.reuse_preparation = reuse_preparation
        self.prepared_key = None
        self.prepare_s = 0.0

    def before_run(self, run_namespace):
        # Do not silently skip preparation if someone changed the graph schedule.
        key = tuple((obj.id, obj.name, obj.active, obj.clock.dt_) for obj in self.sorted_objects)
        if self.prepared_key is not None and self.reuse_preparation:
            if key != self.prepared_key:
                raise RuntimeError("Persistent C0 schedule or integration step changed")
            return
        started = time.perf_counter()
        super().before_run(run_namespace)
        self.prepare_s += time.perf_counter() - started
        self.prepared_key = key


class Brain:
    def __init__(self, *, seed, mode="pulses", trace_ids=(), silence_ids=(),
                 refractory_free=(), measure_native_inputs=False,
                 reuse_preparation=True):
        if b2.__version__ != "2.5.1" or b2.get_device().__class__.__name__ != "RuntimeDevice":
            raise RuntimeError("Requires Brian2 2.5.1 runtime device")
        if mode not in {*NATIVE, "pulses"}:
            raise ValueError(f"Unsupported mode: {mode}")
        if measure_native_inputs and mode not in NATIVE:
            raise ValueError("Native input monitoring requires a native taste mode")
        if len(refractory_free) and mode in NATIVE:
            raise ValueError("Native mode has a fixed target refractory rule")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        started = time.perf_counter()
        protocol()
        if (sha(COMP), sha(CON)) != GRAPH_SHA:
            raise ValueError("Pinned C0 graph files changed")
        spec = importlib.util.spec_from_file_location("shiu630_model", ROOT / ".external/shiu/model.py")
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        self.seed = seed
        self.mode = mode
        self.tick = 0
        self.trace_ids = tuple(int(i) for i in trace_ids)
        self.silence_ids = tuple(int(i) for i in silence_ids)
        self.refractory_free = tuple(int(i) for i in refractory_free)
        b2.prefs.codegen.target = "cython"
        b2.prefs.codegen.runtime.cython.cache_dir = str(ROOT / ".cache/brian2")
        b2.defaultclock.dt = DT * b2.second
        b2.seed(seed)
        params = dict(model.default_params)
        self.ids = pd.read_csv(COMP, index_col=0).index.to_numpy(dtype=np.int64)
        self.index = {int(root_id): i for i, root_id in enumerate(self.ids)}
        if mode in NATIVE:
            name, hz = NATIVE[mode]
            params["r_poi"] = hz * b2.Hz
            self.native_ids = tuple(int(i) for i in official_ids(name))
        self.neurons, self.synapses, self.monitor = model.create_model(COMP, CON, params)
        if (len(self.neurons), len(self.synapses)) != SHAPE or len(self.index) != SHAPE[0]:
            raise RuntimeError("Full v630 graph shape mismatch")
        self.kick = float(params["w_syn"] * params["f_poi"])
        self.delay_ticks = int(round(float(params["t_dly"]) / DT))
        self.clock = self.neurons.clock
        self.clock_tick = self.clock.variables["timestep"].get_value()
        self.state = {key: self.neurons.variables[key].get_value() for key in STATE_NAMES}
        self.queue = self.synapses.pre.queue
        if self.queue.__class__.__module__ != "brian2.synapses.cythonspikequeue":
            raise RuntimeError("Persistent checkpoint requires the locked Cython/C++ SpikeQueue")
        self.staged = {}
        self.delivered = []
        self.suppressed = []
        self.before = self.after = self.trace_monitor = None
        objects = [self.neurons, self.synapses, self.monitor]
        if mode in NATIVE:
            native_indices = self.indices(self.native_ids)
            sources, _ = model.poi(self.neurons, native_indices, [], params)
            objects.extend(sources)
            if measure_native_inputs:
                self.before = b2.StateMonitor(self.neurons, "v", record=native_indices,
                                              when="before_synapses", name="input_before")
                self.after = b2.StateMonitor(self.neurons, "v", record=native_indices,
                                             when="after_synapses", name="input_after")
                objects.extend((self.before, self.after))
        else:
            if self.refractory_free:
                self.neurons.rfc[self.indices(self.refractory_free)] = 0 * b2.ms
            objects.append(b2.NetworkOperation(self._apply_pulses, clock=self.clock,
                                               when="synapses", name="phase31_input"))
        if self.trace_ids:
            self.trace_monitor = b2.StateMonitor(
                self.neurons, ("v", "g"), record=self.indices(self.trace_ids),
                when="after_synapses", name="phase31_trace",
            )
            objects.append(self.trace_monitor)
        if self.silence_ids:
            # Assay variant only; no connection rows are removed.
            outgoing = np.flatnonzero(np.isin(self.synapses.i[:], self.indices(self.silence_ids)))
            self.synapses.w[outgoing] = 0 * b2.mV
        self.network = PreparedNetwork(*objects, reuse_preparation=reuse_preparation)
        self.init_s = time.perf_counter() - started
        started = time.perf_counter()
        self.network.run(0 * b2.second, namespace={})
        self.first_prepare_s = time.perf_counter() - started
        self.initial_state = {key: value.copy() for key, value in self.state.items()}
        self.initial_queue = self.queue._full_state()

    def indices(self, root_ids):
        out = []
        for root_id in root_ids:
            if not isinstance(root_id, (int, np.integer)) or isinstance(root_id, bool):
                raise ValueError(f"Root ID is not an integer: {root_id!r}")
            try:
                out.append(self.index[int(root_id)])
            except KeyError:
                raise ValueError(f"Unknown v630 root ID: {root_id}") from None
        return np.asarray(out, dtype=np.int32)

    def _apply_pulses(self):
        tick = int(self.clock_tick[0])
        indices = self.staged.pop(tick, None)
        if indices is not None:
            # Match Brian's `v +=` write guard. Reference taste targets use rfc=0;
            # synthetic perturbations keep the default guard unless declared.
            eligible = self.state["not_refractory"][indices]
            active = indices[eligible]
            self.state["v"][active] += self.kick
            self.delivered.extend((tick, int(root)) for root in self.ids[active])
            self.suppressed.extend((tick, int(root)) for root in self.ids[indices[~eligible]])

    def advance(self, end_tick, pulses=()):
        """Run [tick,end_tick), consuming prescribed pulses at the synapses slot."""
        if type(end_tick) is not int or not self.tick < end_tick < 2**31:
            raise ValueError("Invalid end tick")
        if self.mode != "pulses" and len(pulses):
            raise ValueError("Prescribed pulses cannot be mixed into native reference mode")
        at = defaultdict(list)
        seen = set()
        for tick, root_id in pulses:
            if not isinstance(tick, (int, np.integer)) or isinstance(tick, bool) or not self.tick <= tick < end_tick:
                raise ValueError("Pulse tick outside requested window")
            idx = int(self.indices([root_id])[0])
            pair = (int(tick), idx)
            if pair in seen:
                raise ValueError("Duplicate pulse")
            seen.add(pair)
            at[int(tick)].append(idx)
        before = int(self.monitor.num_spikes)
        self.staged = {k: np.asarray(v, dtype=np.int32) for k, v in at.items()}
        self.delivered, self.suppressed = [], []
        started = time.perf_counter()
        prep_before = self.network.prepare_s
        self.network.run((end_tick * DT - float(self.network.t_)) * b2.second, namespace={})
        brain_s = time.perf_counter() - started
        if self.staged or len(self.delivered) + len(self.suppressed) != len(seen):
            raise RuntimeError("Prescribed pulses were not accounted for")
        if int(self.clock_tick[0]) != end_tick or abs(float(self.network.t_) - end_tick * DT) > 1e-12:
            raise RuntimeError("Brain tick drift")
        self._check_state()
        ticks = np.rint(np.asarray(self.monitor.t_[before:]) / DT).astype(np.int32)
        ids = self.ids[np.asarray(self.monitor.i[before:])]
        if (ticks < self.tick).any() or (ticks >= end_tick).any():
            raise RuntimeError("Spike outside acknowledged window")
        self.tick = end_tick
        # Window output owns the events; SpikeMonitor history does not grow with
        # episode length. Optional assay StateMonitors retain their traces.
        self.monitor.resize(0)
        self.monitor.variables["N"].set_value(0)
        return {"ids": ids, "ticks": ticks, "delivered": self.delivered,
                "suppressed": self.suppressed, "finite": True, "brain_s": brain_s,
                "prepare_s": self.network.prepare_s - prep_before}

    def _check_state(self):
        if (any(not np.isfinite(self.state[key]).all() for key in ("v", "g", "rfc"))
                or np.any(np.isnan(self.state["lastspike"]) | np.isposinf(self.state["lastspike"]))):
            raise RuntimeError("Nonfinite neural state")

    def trace(self):
        if self.trace_monitor is None:
            raise ValueError("No assay traces configured")
        m = self.trace_monitor
        return {"ids": np.asarray(self.trace_ids, dtype=np.int64),
                "ticks": np.rint(np.asarray(m.t_) / DT).astype(np.int32),
                "v_mv": np.asarray(m.v / b2.mV), "g_mv": np.asarray(m.g / b2.mV)}

    def native_inputs(self):
        if self.before is None:
            raise ValueError("Native pulse measurement was not enabled")
        delta = np.asarray(self.after.v_ - self.before.v_) / self.kick
        binary = np.rint(delta)
        if not (np.allclose(delta, binary, atol=1e-10) and np.isin(binary, [0, 1]).all()):
            raise RuntimeError("Native input pulse measurement was not Bernoulli")
        return np.asarray(self.native_ids, dtype=np.int64), binary.astype(np.uint8)

    def state_fingerprint(self):
        return hashlib.sha256(np.stack([self.state[k] for k in ("v", "g", "lastspike")]).tobytes()).hexdigest()

    def _clear_monitors(self):
        self.monitor.resize(0)
        self.monitor.variables["N"].set_value(0)
        self.monitor.variables["count"].get_value().fill(0)
        for m in (self.trace_monitor, self.before, self.after):
            if m is not None:
                m.resize(0)

    def _set_tick(self, tick):
        self.tick = tick
        self.network.t_ = tick * DT
        self.clock._set_t_update_dt(target_t=self.network.t)
        self.staged = {}
        self.delivered = []
        self.suppressed = []

    def reset(self, seed):
        """Restore the episode start; preserve the configured topology/variant."""
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        self.seed = seed
        b2.seed(seed)
        for key, value in self.initial_state.items():
            self.state[key][...] = value
        self.queue._restore_from_full_state(self.initial_queue)
        self._clear_monitors()
        self._set_tick(0)

    def _checkpoint_identity(self):
        return {"version": CHECKPOINT_VERSION, "model": MODEL_SHA, "graph": list(GRAPH_SHA),
                "brian2": b2.__version__, "dt": DT, "seed": self.seed, "mode": self.mode,
                "refractory_free": list(self.refractory_free)}

    @staticmethod
    def _buffer_view(device, name):
        addr = int(getattr(device, f"{name}_buffer")[0])
        if not addr:
            raise RuntimeError(f"Missing allocated Brian {name} buffer")
        return np.ctypeslib.as_array((ctypes.c_double * _BUFFER_SIZE).from_address(addr))

    def store(self, path, *, context):
        """Atomic numeric snapshot at a window boundary; no raw pointers or pickle.

        The worker has no weight-variant interface. Assay trace monitors and
        weight variants are deliberately excluded from this production snapshot.
        """
        if self.trace_ids or self.silence_ids or self.before is not None:
            raise ValueError("Checkpoints are supported for runtime episodes only")
        path = Path(path)
        offset, buckets = self.queue._full_state()
        q_lengths = np.asarray([len(bucket) for bucket in buckets], dtype=np.int64)
        q_spikes = np.asarray([syn for bucket in buckets for syn in bucket], dtype=np.int32)
        rng = np.random.get_state()
        device = b2.get_device()
        random_buffers = {}
        for name in BUFFER_NAMES:
            index = int(getattr(device, f"{name}_buffer_index")[0])
            random_buffers[f"{name}_index"] = np.asarray(index, dtype=np.int32)
            random_buffers[name] = self._buffer_view(device, name).copy() if index else np.empty(0)
        metadata = self._checkpoint_identity() | {"tick": self.tick, "context": context}
        fd, interim = tempfile.mkstemp(prefix=".brain-", suffix=".npz", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(handle, meta=json.dumps(metadata, allow_nan=False),
                                    q_offset=np.asarray(offset, dtype=np.int32),
                                    q_lengths=q_lengths, q_spikes=q_spikes,
                                    rng_keys=rng[1], rng_pos=rng[2], rng_has_gauss=rng[3], rng_gauss=rng[4],
                                    **random_buffers, **self.state)
            os.replace(interim, path)
        finally:
            Path(interim).unlink(missing_ok=True)

    def restore(self, path, *, expected_context=None):
        """Restore numeric state into a worker with matching episode configuration."""
        if self.trace_ids or self.silence_ids or self.before is not None:
            raise ValueError("Checkpoints are supported for runtime episodes only")
        with np.load(path, allow_pickle=False) as snapshot:
            meta = json.loads(snapshot["meta"].item())
            if self._checkpoint_identity() != {k: meta[k] for k in self._checkpoint_identity()}:
                raise ValueError("Incompatible C0 checkpoint")
            if expected_context is not None and any(meta["context"].get(k) != v for k, v in expected_context.items()):
                raise ValueError("Incompatible C0 checkpoint context")
            tick = meta["tick"]
            if type(tick) is not int or not 0 <= tick < 2**31:
                raise ValueError("Invalid checkpoint tick")
            saved_state = {key: snapshot[key] for key in STATE_NAMES}
            if any(saved_state[k].shape != v.shape or saved_state[k].dtype != v.dtype for k, v in self.state.items()):
                raise ValueError("Invalid checkpoint state arrays")
            offset = int(snapshot["q_offset"])
            lengths, syn = snapshot["q_lengths"], snapshot["q_spikes"]
            if (lengths.shape != (self.delay_ticks + 1,) or lengths.dtype != np.int64
                    or np.any(lengths < 0) or not 0 <= offset < len(lengths)
                    or syn.ndim != 1 or syn.dtype != np.int32 or int(lengths.sum()) != len(syn)
                    or np.any((syn < 0) | (syn >= SHAPE[1]))):
                raise ValueError("Invalid checkpoint delay queue")
            queue = np.split(syn, np.cumsum(lengths)[:-1])
            rng = ("MT19937", snapshot["rng_keys"], int(snapshot["rng_pos"]),
                   int(snapshot["rng_has_gauss"]), float(snapshot["rng_gauss"]))
            if rng[1].shape != (624,) or rng[1].dtype != np.uint32 or not 0 <= rng[2] <= 624 or rng[3] not in (0, 1):
                raise ValueError("Invalid checkpoint RNG state")
            device = b2.get_device()
            for name in BUFFER_NAMES:
                index = int(snapshot[f"{name}_index"])
                data = snapshot[name]
                if (not 0 <= index < _BUFFER_SIZE or data.shape != ((_BUFFER_SIZE,) if index else (0,))
                        or data.dtype != np.float64 or not np.isfinite(data).all()
                        or (index and (name != "rand" or self.mode not in NATIVE))):
                    raise ValueError("Invalid checkpoint RNG buffer")
                if index:
                    if not getattr(device, f"{name}_buffer")[0]:
                        # One native tick asks Brian to allocate its own buffer;
                        # subsequent restoration discards this tick and its RNG.
                        self.advance(self.tick + 1)
                    self._buffer_view(device, name)[...] = data
                getattr(device, f"{name}_buffer_index")[0] = index
            np.random.set_state(rng)
            for key, data in saved_state.items():
                self.state[key][...] = data
            self.queue._restore_from_full_state((offset, [item.tolist() for item in queue]))
            self._clear_monitors()
            self._set_tick(tick)
            self._check_state()
            return meta["context"]
