# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Vector Borne Disease Control Environment Implementation.

Graph-based, stochastic, episodic RL environment simulating vector-borne
disease spread across a city modelled as a random graph of zones.
The agent allocates limited spray and trap resources to reduce infestation.
"""

import random
from typing import Dict, List, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import (
        ActionType,
        VectorBorneDiseaseControlAction,
        VectorBorneDiseaseControlObservation,
        ZoneState,
    )
except ImportError:
    from models import (
        ActionType,
        VectorBorneDiseaseControlAction,
        VectorBorneDiseaseControlObservation,
        ZoneState,
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_ZONES = 25
MAX_ZONES = 75
MAX_STEPS = 30           # 1 episode = 1 month (1 step = 1 day)
MIN_SPRAY = 2
MAX_SPRAY = 10
MIN_TRAPS = 2
MAX_TRAPS = 10
TREATMENT_DURATION = 2   # spray effective for 2 days
TRAP_DURATION = 3        # trap effective for 3 days

INITIAL_INFESTED_RATIO = 0.30  # fraction of zones seeded as infested at reset

# Population tiers  (LOW, MEDIUM, HIGH)
_POP_RANGES = [(3_000, 8_000), (15_000, 30_000), (50_000, 100_000)]
_POP_WEIGHTS = [0.30, 0.45, 0.25]

# Infestation dynamics
BASE_GROWTH_RATE  = 0.08   # per-step growth added to infestation_rate when untreated
BASE_SPREAD_RATE  = 0.1   # base probability coefficient for spread along an edge

SPRAY_REDUCTION          = 0.85   # infestation knocked down in the sprayed zone
SPRAY_NEIGHBOR_REDUCTION = 0.09   # partial knockdown in immediate neighbours
TRAP_GROWTH_FACTOR       = 0.40   # traps cut growth rate to 40 % of normal
TRAP_SPREAD_FACTOR       = 0.50   # traps cut spread probability to 50 % at each end


class VectorBorneDiseaseControlEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._setup()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _setup(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)

        n = random.randint(MIN_ZONES, MAX_ZONES)
        self._n_zones: int = n

        self._adjacency: Dict[int, List[int]] = self._build_graph(n)

        # Fixed-for-episode zone properties
        self._population: List[int] = [
            random.randint(*random.choices(_POP_RANGES, weights=_POP_WEIGHTS)[0])
            for _ in range(n)
        ]

        # Dynamic per-zone environmental conditions
        self._humidity:     List[float] = [random.random() for _ in range(n)]
        self._temperature:  List[float] = [random.uniform(15.0, 45.0) for _ in range(n)]
        self._rained:       List[int]   = [int(random.random() < 0.25) for _ in range(n)]

        # Continuous infestation state
        self._infestation_rate: List[float] = [0.0] * n
        n_seed = max(2, int(n * INITIAL_INFESTED_RATIO))
        for idx in random.sample(range(n), n_seed):
            self._infestation_rate[idx] = random.uniform(0.25, 0.65)

        # Treatment tracking
        self._is_treated:  List[bool] = [False] * n
        self._has_trap:    List[bool] = [False] * n
        self._treatment_timer: List[int] = [0] * n
        self._trap_timer:      List[int] = [0] * n

        self._remaining_spray = random.randint(MIN_SPRAY, MAX_SPRAY)
        self._remaining_traps = random.randint(MIN_TRAPS, MAX_TRAPS)
        self._step = 0
        self._done = False
        self._cumulative_avg_infestation = 0.0

    def _build_graph(self, n: int) -> Dict[int, List[int]]:
        """Random connected graph: spanning tree + extra edges for avg degree ~3-4."""
        adj: Dict[int, List[int]] = {i: [] for i in range(n)}

        # Guarantee connectivity via a random spanning tree
        nodes = list(range(n))
        random.shuffle(nodes)
        in_tree = {nodes[0]}
        for node in nodes[1:]:
            parent = random.choice(list(in_tree))
            adj[parent].append(node)
            adj[node].append(parent)
            in_tree.add(node)

        # Sprinkle extra edges
        for _ in range(n // 2):
            u = random.randint(0, n - 1)
            v = random.randint(0, n - 1)
            if u != v and v not in adj[u]:
                adj[u].append(v)
                adj[v].append(u)

        return adj

    # ------------------------------------------------------------------
    # Dynamics helpers
    # ------------------------------------------------------------------

    def _zone_growth_rate(self, i: int) -> float:
        """Per-step growth added to infestation_rate for zone i."""
        if self._is_treated[i]:
            return 0.0  # spray fully suppresses growth while active

        t = self._temperature[i]
        h = self._humidity[i]
        r = self._rained[i]

        # Temperature factor peaks near 30 °C, drops toward 15 °C and 45 °C
        temp_factor = max(0.0, 1.0 - abs(t - 30.0) / 15.0)
        rate = BASE_GROWTH_RATE * (1.0 + temp_factor + h * 0.5 + r * 0.4)

        if self._has_trap[i]:
            rate *= TRAP_GROWTH_FACTOR

        return rate

    def _spread_prob(self, src: int, dst: int) -> float:
        """Probability that infestation diffuses from src into dst this step."""
        rate = self._infestation_rate[src]
        if rate < 0.05:
            return 0.0

        p = BASE_SPREAD_RATE * rate
        p *= 1.0 + self._humidity[src] * 0.3 + self._rained[src] * 0.25

        if self._has_trap[src]:
            p *= TRAP_SPREAD_FACTOR
        if self._has_trap[dst]:
            p *= TRAP_SPREAD_FACTOR
        if self._is_treated[dst]:
            p *= 0.15  # treated zone strongly resists incoming spread

        return min(p, 0.90)

    def _drift_environment(self):
        """Stochastically drift per-zone weather each step."""
        for i in range(self._n_zones):
            self._humidity[i] = max(0.0, min(1.0,
                self._humidity[i] + random.uniform(-0.05, 0.05)))
            self._temperature[i] = max(15.0, min(45.0,
                self._temperature[i] + random.uniform(-0.5, 0.5)))
            rain_prob = 0.10 + self._humidity[i] * 0.25
            self._rained[i] = int(random.random() < rain_prob)

    # ------------------------------------------------------------------
    # OpenEnv core API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs,
    ) -> VectorBorneDiseaseControlObservation:
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        self._setup(seed=seed)
        return self._make_observation(reward=0.0)

    def step(
        self,
        action: VectorBorneDiseaseControlAction,
    ) -> VectorBorneDiseaseControlObservation:
        if self._done:
            return self._make_observation(reward=0.0)

        self._state.step_count += 1
        self._step += 1
        action_reward = 0.0

        # ---- Apply action ------------------------------------------------
        if action.action_type == ActionType.SPRAY:
            zid = action.zone_id
            if (
                self._remaining_spray > 0
                and zid is not None
                and 0 <= zid < self._n_zones
            ):
                self._remaining_spray -= 1
                old_rate = self._infestation_rate[zid]

                # Knock down infestation in target
                self._infestation_rate[zid] = max(0.0, old_rate - SPRAY_REDUCTION)
                self._is_treated[zid] = True
                self._treatment_timer[zid] = TREATMENT_DURATION

                if old_rate > 0.1:
                    action_reward += 1.0 + old_rate * self._population[zid] / 50_000.0
                else:
                    action_reward -= 0.5  # wasted spray on a clean zone

                # Partial knockdown in neighbours
                for nid in self._adjacency[zid]:
                    self._infestation_rate[nid] = max(
                        0.0, self._infestation_rate[nid] - SPRAY_NEIGHBOR_REDUCTION
                    )
            else:
                action_reward -= 0.1  # no resources or invalid zone

        elif action.action_type == ActionType.TRAP:
            zid = action.zone_id
            if (
                self._remaining_traps > 0
                and zid is not None
                and 0 <= zid < self._n_zones
            ):
                if not self._has_trap[zid]:
                    self._remaining_traps -= 1
                    self._has_trap[zid] = True
                    self._trap_timer[zid] = TRAP_DURATION

                    # Better reward for placing near infested neighbours
                    near_infested = any(
                        self._infestation_rate[nb] > 0.1
                        for nb in self._adjacency[zid]
                    )
                    action_reward += 0.5 if near_infested else 0.1
                else:
                    action_reward -= 0.1  # trap already deployed here
            else:
                action_reward -= 0.1  # no resources or invalid zone

        # ActionType.WAIT → no action reward

        # ---- Infestation growth ------------------------------------------
        new_rates = list(self._infestation_rate)
        for i in range(self._n_zones):
            new_rates[i] = min(1.0, new_rates[i] + self._zone_growth_rate(i))

        # ---- Spread across graph edges -----------------------------------
        for src in range(self._n_zones):
            for dst in self._adjacency[src]:
                # Only spread from higher to lower infestation
                if self._infestation_rate[src] > self._infestation_rate[dst]:
                    if random.random() < self._spread_prob(src, dst):
                        delta = (self._infestation_rate[src] - new_rates[dst]) * 0.15
                        new_rates[dst] = min(1.0, new_rates[dst] + max(0.0, delta))

        # ---- Age treatment / trap timers ---------------------------------
        for i in range(self._n_zones):
            if self._is_treated[i]:
                self._treatment_timer[i] -= 1
                if self._treatment_timer[i] <= 0:
                    self._is_treated[i] = False
            if self._has_trap[i]:
                self._trap_timer[i] -= 1
                if self._trap_timer[i] <= 0:
                    self._has_trap[i] = False

        # ---- Spread penalty (population-weighted new infestation) --------
        spread_penalty = sum(
            (new_rates[i] - self._infestation_rate[i]) * self._population[i] / 50_000.0
            for i in range(self._n_zones)
            if new_rates[i] > self._infestation_rate[i]
        )

        self._infestation_rate = new_rates

        # ---- Reward & terminal check ------------------------------------
        reward = action_reward - spread_penalty - 0.01

        avg_infestation = sum(self._infestation_rate) / self._n_zones
        self._cumulative_avg_infestation = (
            (self._cumulative_avg_infestation * (self._step - 1) + avg_infestation)
            / self._step
        )

        if avg_infestation < 0.01:
            reward += 10.0
            self._done = True
        elif self._step >= MAX_STEPS:
            self._done = True

        # ---- Drift environment -------------------------------------------
        self._drift_environment()

        return self._make_observation(reward=reward)

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _make_observation(self, reward: float) -> VectorBorneDiseaseControlObservation:
        zones = {
            i: ZoneState(
                infestation_rate=round(self._infestation_rate[i], 4),
                population=self._population[i],
                humidity=round(self._humidity[i], 4),
                rained=self._rained[i],
                temperature=round(self._temperature[i], 2),
                has_trap=self._has_trap[i],
                trap_steps_remaining=self._trap_timer[i],
                is_treated=self._is_treated[i],
                treatment_steps_remaining=self._treatment_timer[i],
            )
            for i in range(self._n_zones)
        }

        return VectorBorneDiseaseControlObservation(
            zones=zones,
            adjacency={k: list(v) for k, v in self._adjacency.items()},
            remaining_spray=self._remaining_spray,
            remaining_traps=self._remaining_traps,
            step=self._step,
            cumulative_avg_infestation_rate=round(self._cumulative_avg_infestation, 4),
            done=self._done,
            reward=reward,
        )

    @property
    def state(self) -> State:
        return self._state
