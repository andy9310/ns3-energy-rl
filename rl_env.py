#!/usr/bin/env python3
import numpy as np
import gymnasium as gym
import logging
from collections import deque
import networkx as nx

# Import backbone module
import backbone as ctrl
from backbone import core

class EnergyRoutingEnv(gym.Env):
    """
    Action  : 3 floats in [0,1]  →  thresholds (bufLow, utilHi, utilCap)
    State   : (bufUtil, linkUtil, isUp)  × every backbone link
    Reward  : throughput - 0.5 · "energy"   (energy ≈ fraction of links that stay up)
    """
    metadata = {"render_modes": []}

    def __init__(self, step_t: float = 0.25, sim_t: float = 768.0, pairs=None, history_length=3):
        super().__init__()
        self.last_info = {}
        self.logger = logging.getLogger("EnergyRoutingEnv")
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        self.min_link_state_duration = 5.0
        self._max_observed_throughput = 1.0

        self.step_t = step_t
        self.sim_t = sim_t
        
        # Build the backbone
        if pairs is None:
            pairs = ctrl.build()
        self._pairs = pairs
        n_links = len(ctrl.get_link_stats())

        # Store history for temporal features
        self.history_length = history_length
        self.buffer_history = [deque(maxlen=history_length) for _ in range(n_links)]
        self.util_history = [deque(maxlen=history_length) for _ in range(n_links)]

        # Track when links last changed state
        self.last_link_change = np.zeros(n_links)

        # Build network topology graph for features
        self.graph = nx.Graph()
        for i, (u, v) in enumerate(self._pairs):
            self.graph.add_edge(u, v, link_idx=i)
        
        # Calculate node degrees
        self.node_degrees = np.zeros(n_links)
        for i, (u, v) in enumerate(self._pairs):
            self.node_degrees[i] = (self.graph.degree[u] + self.graph.degree[v]) / 2.0

        # Spaces
        self.action_space = gym.spaces.Box(0.0, 1.0, (3,), np.float32)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (n_links, 7), np.float32)

        self.time = 0.0
        
        # Initialize histories
        stats = ctrl.get_link_stats()
        for i, (buf, util, _) in enumerate(stats):
            self.buffer_history[i].extend([buf] * history_length)
            self.util_history[i].extend([util] * history_length)

        self.baseline_delay = None
        self.delay_threshold = 1.1  # Allow 10% increase in delay
        
        # NEW: Store simulation state for validation
        self.sim_state = None
        self.is_validation = False

    def _measure_delay(self):
        """Get average end-to-end delay from the network using the backend's measurement."""
        # Use the backend's delay measurement directly to avoid duplication
        return ctrl.measure_delay()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # If in validation mode and we have a saved state, load it
        if self.is_validation and self.sim_state is not None:
            ctrl.load_state(self.sim_state)
            # Generate new traffic schedule for each validation episode
            ctrl.generate_new_traffic_schedule()
            self.logger.info("Loaded simulation state and generated new traffic schedule for validation")
        else:
            # Normal reset for training
            ctrl.set_links([True] * self.observation_space.shape[0])
            core.stop(0.0)
            core.run()
            
            # Measure baseline delay
            if self.baseline_delay is None:
                core.stop(5.0)  # Run for 5 seconds to get stable measurements
                core.run()
                self.baseline_delay = self._measure_delay()
                self.logger.info(f"Baseline delay established: {self.baseline_delay:.2f} ms")
                core.stop(0.0)
                core.run()

        self.time = 0.0
        
        # Reset throughput calculation state for each episode
        if hasattr(self, '_prev_rx'):
            self._prev_rx = 0
        
        return self._state(), {}

    def calculate_reward(self, delay, energy_usage, throughput):
        # Calculate energy saving with higher weight
        energy_saving = 1.0 - energy_usage
        
        # Normalize delay
        if self.baseline_delay is None or self.baseline_delay == 0:
            normalized_delay = 1.0
        else:
            normalized_delay = delay / self.baseline_delay
        
        # Progressive energy saving reward (higher rewards for higher savings)
        # This creates a non-linear reward that accelerates as energy saving increases
        energy_reward = 8.0 * (energy_saving ** 2)  # Quadratic scaling
        
        # Penalty for exceeding delay threshold (more aggressive)
        delay_penalty = 0.0
        if normalized_delay > self.delay_threshold:
            delay_penalty = 12.0 * ((normalized_delay - self.delay_threshold) ** 2)
        
        # Throughput component (with diminishing returns beyond a threshold)
        throughput_normalized = min(1.0, throughput / (0.1 * self._max_observed_throughput))
        throughput_reward = 2.0 * throughput_normalized
        
        # Combined reward: emphasize energy saving while maintaining throughput and delay
        reward = throughput_reward + energy_reward - normalized_delay - delay_penalty
        
        # Apply energy boosting when energy saving is higher than 30%
        if energy_saving > 0.3:
            reward += 5.0 * (energy_saving - 0.3)  # Bonus for significant energy savings
        
        return reward

    def step(self, action):
        # Get previous link states
        prev_stats = ctrl.get_link_stats()
        prev_states = [isup for *_, isup in prev_stats]
        
        # Map thresholds - ADJUSTED FOR LOW LOAD (30% capacity)
        bufLow, utilHi, utilCap = np.clip(action, 0.0, 1.0)
        bufLow *= 0.30                 # 0.00 - 0.30 (lower buffer threshold)
        utilHi = 0.05 + utilHi * 0.15  # 0.05 - 0.20 (much lower for 30% load)
        utilCap = 0.15 + utilCap * 0.25 # 0.15 - 0.40 (lower capacity threshold)
        
        # Link selection
        stats = ctrl.get_link_stats()
        upmask = [isup for *_ , isup in stats]
        
        # Debug: Show current network utilization distribution
        if hasattr(self, '_debug_step_count'):
            self._debug_step_count += 1
        else:
            self._debug_step_count = 0
            
        if self._debug_step_count % 100 == 0:  # Every 100 steps
            utilizations = [util for _, util, _ in stats]
            active_utils = [u for u in utilizations if u > 0.01]
            if active_utils:
                print(f"Network utilization stats: avg={np.mean(active_utils):.3f}, "
                      f"max={np.max(active_utils):.3f}, "
                      f"active_links={len(active_utils)}/{len(stats)}")
                print(f"Thresholds: bufLow={bufLow:.3f}, utilHi={utilHi:.3f}, utilCap={utilCap:.3f}")
        
        # Close links with low buffer and utilization
        closed_links = 0
        for k, (buf, util, _) in enumerate(stats):
            buffer_trend = list(self.buffer_history[k])
            weights = np.exp(np.linspace(0, 1, len(buffer_trend)))
            weighted_avg = np.average(buffer_trend, weights=weights)
            buffer_change = buffer_trend[-1] - weighted_avg
            
            if buf < bufLow and util < utilHi and buffer_change <= 0.05:
                upmask[k] = False
                closed_links += 1
        
        # Debug: Print link closure info every 100 steps
        if self._debug_step_count % 100 == 0:
            print(f"DEBUG Link closure: {closed_links} links closed this step")
                
        # Ensure every node has at least one active link
        deg = {}
        for k, (u, v) in enumerate(self._pairs):
            deg[u] = deg.get(u, 0) + upmask[k]
            deg[v] = deg.get(v, 0) + upmask[k]
        for k, (u, v) in enumerate(self._pairs):
            if not upmask[k] and (deg[u] == 0 or deg[v] == 0):
                upmask[k] = True
                deg[u] += 1
                deg[v] += 1

        # Apply hysteresis
        for k in range(len(upmask)):
            if not prev_states[k] and upmask[k]:
                self.last_link_change[k] = 0
            elif prev_states[k] != upmask[k]:
                if self.last_link_change[k] < self.min_link_state_duration:
                    upmask[k] = prev_states[k]
                else:
                    self.last_link_change[k] = 0
            else:
                self.last_link_change[k] += self.step_t
                
            if not prev_states[k] and upmask[k] and self.last_link_change[k] < self.min_link_state_duration:
                upmask[k] = True

        ctrl.set_links(upmask)

        # Run simulation
        try:
            self.time += self.step_t
            core.stop(self.time)
            core.run()

            # Calculate reward
            obs = self._state()
            thr = self._throughput()
            eng = self._energy()
            delay = self._measure_delay()
            
            self._max_observed_throughput = max(self._max_observed_throughput, thr)
            reward = self.calculate_reward(delay, eng, thr)
            
            terminated = self.time >= self.sim_t
            truncated = False
            
            info = {
                "throughput": thr, 
                "energy": eng,
                "delay": delay,
                "normalized_delay": delay / self.baseline_delay if self.baseline_delay else 1.0,
                "energy_saving": 1.0 - eng,
                "reward": reward
            }
            self.last_info = info
            return obs, reward, terminated, truncated, info
        except Exception as e:
            print(f"Simulation error: {e}")
            return self._state(), -10, True, False, {"error": str(e)}

    def _state(self):
        """Enhanced state including temporal and topological features"""
        stats = ctrl.get_link_stats()
        state = np.zeros((len(stats), 7), dtype=np.float32)

        for i, (buf, util, up) in enumerate(stats):
            # Update histories
            self.buffer_history[i].append(buf)
            self.util_history[i].append(util)
            
            buffer_history = list(self.buffer_history[i])
            util_history = list(self.util_history[i])
            
            buffer_change = buffer_history[-1] - buffer_history[0]
            util_change = util_history[-1] - util_history[0]
            
            buffer_change = np.clip(buffer_change * 2, -1.0, 1.0)
            util_change = np.clip(util_change * 2, -1.0, 1.0)
            
            time_since_change = min(1.0, self.last_link_change[i] / 10.0)
            
            norm_degree = self.node_degrees[i] / max(d for _, d in self.graph.degree())
            
            state[i] = [
                buf,                # Buffer utilization
                util,               # Link utilization
                float(up),          # Link status
                buffer_change,      # Buffer change rate
                util_change,        # Utilization change rate
                time_since_change,  # Time since last change
                norm_degree,        # Normalized node degree
            ]
        return state

    # THE KEY FIX: Updated clone method that preserves simulation state
    def clone(self):
        """Create a clone of this environment for validation with preserved flows"""
        # Clone the simulation state before creating a new environment
        sim_state = ctrl.clone_state()
        
        # Create new environment instance
        cloned_env = EnergyRoutingEnv(
            step_t=self.step_t,
            sim_t=self.sim_t,
            pairs=self._pairs,
            history_length=self.history_length
        )
        
        # Copy important state
        cloned_env.baseline_delay = self.baseline_delay
        cloned_env.delay_threshold = self.delay_threshold
        cloned_env._max_observed_throughput = self._max_observed_throughput
        
        # Mark as validation environment and store sim state
        cloned_env.is_validation = True
        cloned_env.sim_state = sim_state
        cloned_env.logger.info("Created clone with preserved simulation state")
        
        return cloned_env
        
    def _throughput(self) -> float:
        current_rx = ctrl.get_global_rx() * 8
        if not hasattr(self, '_prev_rx'):
            self._prev_rx = 0
        throughput = (current_rx - self._prev_rx) / (1e6 * self.step_t)
        self._prev_rx = current_rx
        return throughput

    def _energy(self) -> float:
        stats = ctrl.get_link_stats()
        # Count individual link directions (not physical links)
        total_link_directions = len(stats)  # 50 total (25 physical × 2 directions)
        active_link_directions = sum(1 for _, _, up in stats if up)
        
        energy_usage = active_link_directions / total_link_directions
        
        # Debug: Print energy calculation every 100 steps
        if hasattr(self, 'time') and self.time % 25 == 0:  # Every 100 steps
            print(f"DEBUG Energy: {active_link_directions}/{total_link_directions} active directions = {energy_usage:.3f}")
            # Additional debug: show first few link states
            print(f"DEBUG Link states (first 10): {[(i, up) for i, (_, _, up) in enumerate(stats[:10])]}")
        
        return energy_usage

    def link_count(self) -> int:
        return self.observation_space.shape[0]
