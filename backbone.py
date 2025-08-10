#!/usr/bin/env python3
"""
Python simulation of the NS-3 backbone network with fixed topology
This script mimics the functionality of backbone.cc without requiring NS-3
"""
import numpy as np
import random
from collections import defaultdict
import networkx as nx
import copy

class PythonBackbone:
    """
    Python implementation of NS-3 backbone.cc simulation with fixed topology
    """
    # Global parameters (matching backbone.cc)
    NUM_CORE = 17
    NUM_LINKS = 25
    LINK_RATE = 10e9  # 10Gbps in bps
    MAX_QUEUE_PKTS = 1000
    SIM_TIME = 120.0
    SINK_PORT = 9000
    FLOWS_PER_NODE = 3
    PACKET_SIZE = 1400  # bytes
    
    # Traffic generation constants
    CAPACITY_LIMIT_PERCENT = 0.30  # 30% maximum network utilization
    MIN_FLOW_RATE_PERCENT = 0.01   # 1% of link capacity per flow minimum
    MAX_FLOW_RATE_PERCENT = 0.05   # 5% of link capacity per flow maximum
    MIN_FLOW_DURATION = 50         # Minimum flow duration in steps (12.5s)
    MAX_FLOW_DURATION = 200        # Maximum flow duration in steps (50s)
    
    def __init__(self):
        # Initialize simulation components
        self.nodes = range(self.NUM_CORE)
        self.links = []  # Will be filled by build()
        self.pairs = []  # (u,v) node pairs with links
        self.link_status = []  # Boolean for each link (up/down)
        self.buffer_occupancy = []  # For each link
        self.link_utilization = []  # For each link
        
        # Tracking variables
        self.current_time = 0.0
        self.prev_tx_bytes = []  # Previous transmitted bytes for utilization calculation
        self.total_rx_bytes = 0  # Total received bytes
        
        # Flow tracking
        self.flows = []  # List of active flows
        self.rx_per_step = []  # Bytes received per time step
        
        # Network graph for path calculations
        self.graph = nx.Graph()
        
        # Baseline delay measurement
        self.baseline_delay = None
        
        # Traffic generation system
        self.traffic_schedule = {}  # Per-node traffic generation schedule
        self.step_count = 0  # Current simulation step
        self.flow_id_counter = 0  # Unique flow ID generator
        self.episode_seed = None  # Random seed for episode reproducibility
        
        # Calculate network capacity once
        self._total_network_capacity = self.LINK_RATE * self.NUM_LINKS * 2  # Bidirectional
        self._max_allowed_traffic = self._total_network_capacity * self.CAPACITY_LIMIT_PERCENT
    
    def build(self):
        """
        Build the fixed topology network as specified
        Returns list of (u,v) node pairs
        """
        # Reset all tracking
        self._reset_simulation_state()
        
        # Define the fixed topology with the exact 25 undirected links
        # Format is (smaller_node_index, larger_node_index) for each link
        # Node indexes are 0-based (s1 = index 0, s17 = index 16)
        hardcoded_links = [
            (0, 1),  # S1-S2
            (0, 2),  # S1-S3
            (0, 3),  # S1-S4
            (0, 8),  # S1-S9
            (1, 3),  # S2-S4
            (1, 8),  # S2-S9
            (2, 3),  # S3-S4
            (2, 8),  # S3-S9
            (3, 4),  # S4-S5
            (3, 5),  # S4-S6
            (3, 6),  # S4-S7
            (3, 7),  # S4-S8
            (3, 8),  # S4-S9
            (3, 9),  # S4-S10
            (3, 10), # S4-S11
            (3, 14), # S4-S15
            (4, 8),  # S5-S9
            (5, 14), # S6-S15
            (6, 8),  # S7-S9
            (7, 8),  # S8-S9
            (8, 9),  # S9-S10
            (8, 14), # S9-S15
            (9, 14), # S10-S15
            (9, 15), # S10-S16
            (9, 16)  # S10-S17
        ]
        
        self.pairs = hardcoded_links
        assert len(self.pairs) == self.NUM_LINKS, f"Expected {self.NUM_LINKS} links, got {len(self.pairs)}"
        
        # Build network graph
        self._build_network_graph()
        
        # Initialize link tracking (each physical link has 2 entries, one for each direction)
        self._initialize_link_tracking()
        
        # Generate initial traffic schedule
        self._generate_traffic_schedule()
        
        # Measure baseline delay
        self._initialize_baseline_delay()
        
        return self.pairs
    
    def _reset_simulation_state(self):
        """Reset all simulation state for a fresh start"""
        self.links = []
        self.pairs = []
        self.link_status = []
        self.buffer_occupancy = []
        self.link_utilization = []
        self.prev_tx_bytes = []
        self.total_rx_bytes = 0
        self.flows = []
        self.rx_per_step = []
        self.graph = nx.Graph()
        self.step_count = 0
        self.flow_id_counter = 0
        self.current_time = 0.0
    
    def _build_network_graph(self):
        """Build the NetworkX graph representation"""
        # Add all nodes to the graph first
        for node in self.nodes:
            self.graph.add_node(node)
        
        # Add edges to the graph
        for u, v in self.pairs:
            delay = 1  # 1ms delay
            self.graph.add_edge(u, v, delay=delay, capacity=self.LINK_RATE, 
                               status=True, buffer=0.0)
    
    def _initialize_link_tracking(self):
        """Initialize tracking arrays for all links"""
        for _ in range(self.NUM_LINKS * 2):
            self.links.append({"queue_size": 0})
            self.link_status.append(True)
            self.buffer_occupancy.append(0.0)
            self.link_utilization.append(0.0)
            self.prev_tx_bytes.append(0)
    
    def _generate_traffic_schedule(self, total_steps=3072):
        """Generate dynamic traffic schedule with low-load constraints"""
        # Set episode seed for reproducible but different traffic patterns
        if self.episode_seed is None:
            self.episode_seed = random.randint(0, 1000000)
        random.seed(self.episode_seed)
        
        self.traffic_schedule = {}
        
        # For each node, generate random traffic generation events
        for node in range(self.NUM_CORE):
            self.traffic_schedule[node] = []
            
            # Generate 2-5 events per node to maintain low loading (reduced from 3-8)
            num_events = random.randint(2, 5)
            event_steps = sorted(random.sample(range(1, total_steps), num_events))
            
            for step in event_steps:
                # Generate 1-3 flows per event
                num_flows = random.randint(1, 3)
                flows_in_event = []
                
                for _ in range(num_flows):
                    # Random destination (not self)
                    candidates = [n for n in range(self.NUM_CORE) if n != node]
                    dst = random.choice(candidates)
                    
                    # Flow rate: 1-5% of single link capacity
                    base_rate = self.LINK_RATE * random.uniform(
                        self.MIN_FLOW_RATE_PERCENT, self.MAX_FLOW_RATE_PERCENT)
                    flow_rate = max(1e6, base_rate)  # Minimum 1 Mbps
                    
                    # Flow duration: 30-150 steps (7.5-37.5 seconds) - shorter for more cycles
                    duration_steps = random.randint(30, 150)
                    duration_seconds = duration_steps * 0.25  # 0.25s per step
                    
                    flow_info = {
                        'src': node,
                        'dst': dst,
                        'rate': flow_rate,
                        'duration': duration_seconds,
                        'start_step': step
                    }
                    flows_in_event.append(flow_info)
                
                self.traffic_schedule[node].append({
                    'step': step,
                    'flows': flows_in_event
                })
        
        # Reset random seed
        random.seed()
        print(f"Generated traffic schedule (max {self.CAPACITY_LIMIT_PERCENT*100}% capacity) with seed {self.episode_seed}")
        print(f"Network capacity: {self._total_network_capacity/1e9:.1f} Gbps, "
              f"Max allowed: {self._max_allowed_traffic/1e9:.1f} Gbps")
    
    def _initialize_baseline_delay(self):
        """Initialize baseline delay measurement"""
        self._update_flow_paths()
        self._step_simulation(1.0)  # Generate some initial traffic
        self.baseline_delay = max(10.0, self._calculate_avg_delay())  # Ensure non-zero baseline
        
    def generate_new_traffic_schedule(self, total_steps=3072):
        """Generate a completely new traffic schedule with fresh random seed"""
        # Force new episode seed
        self.episode_seed = random.randint(0, 1000000)
        
        # Reset flow and simulation state
        self.flows = []
        self.step_count = 0
        self.flow_id_counter = 0
        self.total_rx_bytes = 0
        self.rx_per_step = []
        self.current_time = 0.0
        
        # Generate new traffic schedule
        self._generate_traffic_schedule(total_steps)
        print(f"Generated NEW traffic schedule with fresh seed {self.episode_seed}")
        
    def _generate_flows_for_step(self, current_step):
        """Generate new flows for the current simulation step"""
        new_flows = []
        
        # Check if any node should generate traffic at this step
        for node in range(self.NUM_CORE):
            if node in self.traffic_schedule:
                for event in self.traffic_schedule[node]:
                    if event['step'] == current_step:
                        # Generate flows for this event
                        for flow_info in event['flows']:
                            flow = {
                                'id': self.flow_id_counter,
                                'src': flow_info['src'],
                                'dst': flow_info['dst'],
                                'rate': flow_info['rate'],
                                'start_time': self.current_time,
                                'end_time': self.current_time + flow_info['duration'],
                                'total_bytes': 0,
                                'path': None
                            }
                            new_flows.append(flow)
                            self.flow_id_counter += 1
        
        # CONTINUOUS TRAFFIC GENERATION: Cycle between 6-30% utilization
        if not new_flows and current_step > 300:  # After initial traffic schedule runs out
            # Calculate current network utilization
            current_total_rate = sum(flow['rate'] for flow in self.flows)
            current_utilization = current_total_rate / self._total_network_capacity
            
            # Debug: Check if continuous generation should trigger
            if current_step % 50 == 0:
                print(f"DEBUG Continuous check: util={current_utilization:.3f}, threshold=0.06, should_generate={current_utilization < 0.06}")
            
            # Generate flows when utilization is below 6% (cycle restart point)
            if current_utilization < 0.06:  # Below 6% (further lowered threshold)
                # Calculate target utilization (25-30%)
                target_utilization = random.uniform(0.25, 0.30)  # Random target between 25-30%
                target_total_rate = target_utilization * self._total_network_capacity
                
                # ITERATIVE GENERATION: Keep generating until reaching target
                max_iterations = 5  # Prevent infinite loops
                iteration = 0
                
                while current_utilization < target_utilization and iteration < max_iterations:
                    iteration += 1
                    current_total_rate = sum(flow['rate'] for flow in self.flows)
                    current_utilization = current_total_rate / self._total_network_capacity
                    
                    # Calculate how much more we need
                    target_additional_rate = target_total_rate - current_total_rate
                    
                    if target_additional_rate > self.LINK_RATE * 0.01:  # At least 1% of link capacity
                        # Generate flows for this iteration
                        num_random_flows = random.randint(8, 15)  # Smaller batches per iteration
                        iteration_flows = []
                        
                        for _ in range(num_random_flows):
                            src = random.randint(0, self.NUM_CORE - 1)
                            dst = random.randint(0, self.NUM_CORE - 1)
                            while dst == src:  # Ensure different source and destination
                                dst = random.randint(0, self.NUM_CORE - 1)
                            
                            # Flow rate: 8-20% of link capacity
                            flow_rate = random.uniform(0.08, 0.20) * self.LINK_RATE
                            # Safety check: ensure we don't exceed 30% total utilization
                            projected_total_rate = current_total_rate + sum(f['rate'] for f in new_flows) + sum(f['rate'] for f in iteration_flows) + flow_rate
                            if projected_total_rate > self._max_allowed_traffic:
                                flow_rate = max(self.LINK_RATE * 0.02, self._max_allowed_traffic - projected_total_rate + flow_rate)
                            flow_duration = random.uniform(40.0, 120.0)  # 40-120 seconds
                            
                            flow = {
                                'id': self.flow_id_counter,
                                'src': src,
                                'dst': dst,
                                'rate': flow_rate,
                                'start_time': self.current_time,
                                'end_time': self.current_time + flow_duration,
                                'total_bytes': 0,
                                'path': None
                            }
                            iteration_flows.append(flow)
                            self.flow_id_counter += 1
                        
                        # Add iteration flows to new_flows
                        new_flows.extend(iteration_flows)
                        
                        # Print iteration progress
                        new_total_rate = current_total_rate + sum(flow['rate'] for flow in iteration_flows)
                        new_utilization = new_total_rate / self._total_network_capacity
                        print(f"Step {current_step} (iter {iteration}): Generated {len(iteration_flows)} flows "
                              f"(util: {current_utilization:.1%} -> {new_utilization:.1%})")
                        
                        # Update current utilization for next iteration
                        current_utilization = new_utilization
                    else:
                        break  # No more capacity needed
                
                # Print final result
                if new_flows:
                    final_total_rate = sum(flow['rate'] for flow in self.flows) + sum(flow['rate'] for flow in new_flows)
                    final_utilization = final_total_rate / self._total_network_capacity
                    print(f"DEBUG: Final target was {target_utilization:.1%}, "
                          f"reached {final_utilization:.1%}, "
                          f"added {sum(f['rate'] for f in new_flows)/1e9:.1f}Gbps in {iteration} iterations")
        
        # Debug print every 50 steps to monitor utilization (only for current episode)
        if current_step % 50 == 0 and current_step <= 3072:
            current_total_rate = sum(flow['rate'] for flow in self.flows)
            current_utilization = current_total_rate / self._total_network_capacity
            print(f"DEBUG Step {current_step}: util={current_utilization:.3f} ({len(self.flows)} flows, "
                  f"total_rate={current_total_rate/1e9:.1f}Gbps, "
                  f"capacity={self._total_network_capacity/1e9:.1f}Gbps)")
        
        # Add new flows to active flows list
        self.flows.extend(new_flows)
        
        # Only print occasionally to reduce verbosity
        if new_flows and current_step % 100 == 0 and current_step <= 300:
            print(f"Step {current_step}: Generated {len(new_flows)} new flows")
        
        return len(new_flows)
    
    def _cleanup_expired_flows(self):
        """Remove flows that have expired"""
        initial_count = len(self.flows)
        
        # Remove flows that have naturally expired
        self.flows = [flow for flow in self.flows if flow['end_time'] > self.current_time]
        expired_count = initial_count - len(self.flows)
        
        # Only print occasionally to reduce verbosity
        if expired_count > 0 and self.step_count % 200 == 0:
            print(f"Removed {expired_count} expired flows, {len(self.flows)} active flows remaining")
            
        # Monitor network utilization every 100 steps
        if len(self.flows) > 0 and self.step_count % 100 == 0:
            total_flow_rate = sum(flow['rate'] for flow in self.flows)
            utilization_percent = (total_flow_rate / self._total_network_capacity) * 100
            print(f"Current network utilization: {utilization_percent:.1f}% ({len(self.flows)} active flows)")
            
            if utilization_percent > self.CAPACITY_LIMIT_PERCENT * 100:
                print(f"WARNING: Network utilization ({utilization_percent:.1f}%) "
                      f"exceeds {self.CAPACITY_LIMIT_PERCENT*100}% target!")
    
    def _update_flow_paths(self):
        """Update paths for all flows based on current link status"""
        # Convert link status to weights for shortest path
        for u, v in self.graph.edges():
            if self.graph[u][v]['status']:
                # If link is up, weight is delay
                self.graph[u][v]['weight'] = self.graph[u][v]['delay']
            else:
                # If link is down, set to infinity (or very large number)
                self.graph[u][v]['weight'] = 1000000  # Effectively infinite
        
        # Compute shortest path for each flow
        for flow in self.flows:
            try:
                # Find shortest path using Dijkstra
                flow['path'] = nx.shortest_path(
                    self.graph, 
                    flow['src'], 
                    flow['dst'], 
                    weight='weight'
                )
            except nx.NetworkXNoPath:
                # No path available, flow is disconnected
                flow['path'] = None
    
    def _step_simulation(self, time_delta):
        """Advance simulation by time_delta seconds"""
        # Increment step counter for dynamic traffic generation
        self.step_count += 1
        
        # Generate new flows for this step (dynamic traffic generation)
        self._generate_flows_for_step(self.step_count)
        
        # Clean up expired flows
        self._cleanup_expired_flows()
        
        # Update flow paths if needed
        self._update_flow_paths()
        
        # Process active flows
        bytes_per_link = defaultdict(float)
        total_rx_this_step = 0
        
        # Count active flows to detect issues
        active_flows = 0
        routed_flows = 0
        
        for flow in self.flows:
            # Skip flows that haven't started or have ended
            if (self.current_time < flow['start_time'] or 
                self.current_time >= flow['end_time']):
                continue
            
            active_flows += 1
            
            # Skip flows with no path
            if not flow['path']:
                continue
            
            routed_flows += 1
            
            # Calculate bytes transferred in this step
            bytes_this_step = (flow['rate'] * time_delta) / 8  # Convert bits to bytes
            
            # Check if flow can be routed through all links
            can_route = True
            path_edges = []
            
            # Get edges in the path
            for i in range(len(flow['path']) - 1):
                u, v = flow['path'][i], flow['path'][i+1]
                path_edges.append((u, v))
                
                # Check if any link is too congested (>95% buffer)
                # Find the actual edge index in our structure
                link_idx = -1
                for j, (s, t) in enumerate(self.pairs):
                    if (s == min(u, v) and t == max(u, v)):
                        link_idx = j * 2
                        if u > v:  # Use correct direction
                            link_idx += 1
                        break
                
                if link_idx >= 0 and self.buffer_occupancy[link_idx] > 0.95:
                    can_route = False
                    break
            
            if can_route:
                # Update bytes for each link in the path
                for u, v in path_edges:
                    # Find the actual edge index
                    link_idx = -1
                    for j, (s, t) in enumerate(self.pairs):
                        if (s == min(u, v) and t == max(u, v)):
                            link_idx = j * 2
                            if u > v:  # Use correct direction
                                link_idx += 1
                            break
                    
                    if link_idx >= 0:
                        bytes_per_link[link_idx] += bytes_this_step
                
                # Add to total received bytes if flow reaches destination
                flow['total_bytes'] += bytes_this_step
                total_rx_this_step += bytes_this_step
        
        # Update link utilization and buffer occupancy
        for i in range(len(self.links)):
            if self.link_status[i]:
                # Update buffer occupancy based on traffic
                # Simple model: current buffer + new traffic - drained traffic
                max_drain = (self.LINK_RATE * time_delta) / 8  # Max bytes drained
                new_bytes = bytes_per_link[i]
                
                # Buffer increases with new bytes and decreases with drain
                old_buffer_bytes = self.buffer_occupancy[i] * self.MAX_QUEUE_PKTS * self.PACKET_SIZE
                new_buffer_bytes = old_buffer_bytes + new_bytes - max_drain
                new_buffer_bytes = max(0, new_buffer_bytes)
                
                # Convert back to buffer utilization [0,1]
                self.buffer_occupancy[i] = min(1.0, new_buffer_bytes / (self.MAX_QUEUE_PKTS * self.PACKET_SIZE))
                
                # Update utilization based on traffic
                bytes_sent = min(new_bytes, max_drain)
                self.link_utilization[i] = bytes_sent * 8 / (self.LINK_RATE * time_delta)
                self.prev_tx_bytes[i] += bytes_sent
            else:
                # Link is down, no traffic
                self.buffer_occupancy[i] = 0.0
                self.link_utilization[i] = 0.0
        
        # Update global state
        self.total_rx_bytes += total_rx_this_step
        self.rx_per_step.append(total_rx_this_step)
        self.current_time += time_delta
    
    def get_link_stats(self):
        """
        Return list of (bufUtil, linkUtil, isUp) for each link
        Matches the format from backbone.cc
        """
        stats = []
        for i in range(len(self.links)):
            # Add some small utilization/buffer even when zero to prevent training stagnation
            # This ensures the agent still has a signal to learn from
            buf_util = max(0.01, self.buffer_occupancy[i])
            link_util = max(0.01, self.link_utilization[i])
            
            stats.append((
                buf_util,
                link_util,
                self.link_status[i]
            ))
        return stats
    
    def set_links(self, mask):
        """
        Set links up or down based on mask
        mask: list of boolean values (even indices affect link directions)
        """
        changes_made = False
        for i, is_up in enumerate(mask):
            if i < len(self.link_status) and self.link_status[i] != is_up:
                changes_made = True
                self.link_status[i] = is_up
                
                # Update graph status for path calculations
                if i % 2 == 0:  # Only update graph once per physical link
                    pair_idx = i // 2
                    if pair_idx < len(self.pairs):
                        u, v = self.pairs[pair_idx]
                        self.graph[u][v]['status'] = is_up
        
        # If links changed, update flow paths immediately
        if changes_made:
            self._update_flow_paths()
    
    def get_global_rx(self):
        """Return total received bytes (in bits)"""
        # Return at least a small value to prevent zero division
        return max(100, self.total_rx_bytes * 8)  # Convert to bits, minimum 100 bits
    
    def measure_delay(self):
        """
        Estimate average end-to-end delay based on buffer occupancy
        Returns delay in milliseconds
        """
        delay = self._calculate_avg_delay()
        # Return at least 1ms delay to prevent zero values
        return max(1.0, delay)  
    
    def _calculate_avg_delay(self):
        """Calculate average delay across all active links"""
        delays = []
        
        for i, (buf_util, link_util, is_up) in enumerate(zip(
            self.buffer_occupancy, self.link_utilization, self.link_status)):
            
            if not is_up:  # Skip inactive links
                continue
            
            # Little's Law approximation: delay ~ queue length / throughput
            # Convert to milliseconds with scaling factor
            # Add a small utilization for more realistic delay values
            effective_util = max(0.01, link_util)  # Minimum 1% utilization for calculation
            link_delay = buf_util * 100.0 / effective_util  # ms
            delays.append(link_delay)
        
        # Return average with a minimum value
        return max(1.0, np.mean(delays) if delays else 10.0)  # Default 10ms if no active links
    
    def run(self, stop_time):
        """Run simulation until stop_time (in seconds)"""
        while self.current_time < stop_time:
            # Determine step size (smaller steps for more accuracy)
            step_size = 0.01  # 10ms steps
            self._step_simulation(step_size)
    
    def stop(self, time):
        """
        Set stop time for simulation
        For compatibility with ns-3 backbone API
        """
        target_time = time
        if target_time > self.current_time:
            self.run(target_time)
    
    def clone_state(self):
        """
        Create a deep copy of the simulation state for validation
        Returns a state dictionary that can be loaded by another instance
        """
        state = {
            'links': copy.deepcopy(self.links),
            'pairs': copy.deepcopy(self.pairs),
            'link_status': copy.deepcopy(self.link_status),
            'buffer_occupancy': copy.deepcopy(self.buffer_occupancy),
            'link_utilization': copy.deepcopy(self.link_utilization),
            'prev_tx_bytes': copy.deepcopy(self.prev_tx_bytes),
            'total_rx_bytes': self.total_rx_bytes,
            'flows': copy.deepcopy(self.flows),
            'current_time': self.current_time,
            'baseline_delay': self.baseline_delay,
            # Traffic generation state
            'traffic_schedule': copy.deepcopy(self.traffic_schedule),
            'step_count': self.step_count,
            'flow_id_counter': self.flow_id_counter,
            'episode_seed': self.episode_seed
        }
        return state
    
    def load_state(self, state):
        """
        Load a previously saved simulation state
        Used for validation to maintain flow and network state
        """
        self.links = state['links']
        self.pairs = state['pairs']
        self.link_status = state['link_status']
        self.buffer_occupancy = state['buffer_occupancy']
        self.link_utilization = state['link_utilization']
        self.prev_tx_bytes = state['prev_tx_bytes']
        self.total_rx_bytes = state['total_rx_bytes']
        self.flows = state['flows']
        self.current_time = state['current_time']
        self.baseline_delay = state['baseline_delay']
        
        # Load traffic generation state
        self.traffic_schedule = state.get('traffic_schedule', {})
        self.step_count = state.get('step_count', 0)
        self.flow_id_counter = state.get('flow_id_counter', 0)
        self.episode_seed = state.get('episode_seed', None)
        
        # Rebuild graph with loaded state
        self.graph = nx.Graph()
        for node in self.nodes:
            self.graph.add_node(node)
        
        for i, (u, v) in enumerate(self.pairs):
            link_idx = i * 2
            is_up = self.link_status[link_idx] or self.link_status[link_idx + 1]
            delay = random.uniform(1, 5)  # Assign a delay value
            self.graph.add_edge(u, v, delay=delay, capacity=self.LINK_RATE, 
                                status=is_up, buffer=self.buffer_occupancy[link_idx])
        
        # Update flow paths based on current state
        self._update_flow_paths()

# Namespace compatibility with NS-3 module
class Core:
    """Wrapper class to match the NS-3 'core' module API"""
    
    def __init__(self, backbone):
        self.backbone = backbone
    
    def stop(self, time):
        """Set stop time for simulation"""
        self.backbone.stop(time)
    
    def run(self):
        """Run the simulation - already handled by stop()"""
        pass
    
    def now(self):
        """Return current simulation time"""
        return self.backbone.current_time
    
    def schedule(self, delay, func):
        """Schedule a function to run after delay"""
        # Simple implementation just runs immediately
        # Could be enhanced with proper event queue
        old_time = self.backbone.current_time
        self.backbone.stop(old_time + delay)
        func()


# Create singleton instance for module-level API compatibility
_backbone_instance = PythonBackbone()
core = Core(_backbone_instance)

# Module-level functions that match NS-3 backbone API
def build():
    """Build the network and return node pairs"""
    return _backbone_instance.build()

def get_link_stats():
    """Get link statistics"""
    return _backbone_instance.get_link_stats()

def set_links(mask):
    """Set links up/down based on mask"""
    return _backbone_instance.set_links(mask)

def get_global_rx():
    """Get total received bytes"""
    return _backbone_instance.get_global_rx()

def measure_delay():
    """Measure average network delay"""
    return _backbone_instance.measure_delay()

# State management functions
def clone_state():
    """Clone the simulation state"""
    return _backbone_instance.clone_state()

def load_state(state):
    """Load a saved simulation state"""
    return _backbone_instance.load_state(state)

def generate_new_traffic_schedule():
    """Generate new traffic schedule for validation episodes"""
    return _backbone_instance.generate_new_traffic_schedule()


# Example usage
if __name__ == "__main__":
    # Test the simulation
    print("Building network...")
    pairs = build()
    print(f"Created {len(pairs)} node pairs")
    
    print("Initial link stats:")
    stats = get_link_stats()
    print(f"Number of links: {len(stats)}")
    
    # Run for 10 seconds
    print("Running simulation for 10 seconds...")
    core.stop(10.0)
    
    print("Link stats after 10 seconds:")
    stats = get_link_stats()
    for i, (buf, util, up) in enumerate(stats[:5]):  # Show first 5 links
        print(f"Link {i}: buffer={buf:.3f}, util={util:.3f}, up={up}")
    
    print(f"Total received data: {get_global_rx() / 8 / 1024 / 1024:.2f} MB")
    print(f"Average delay: {measure_delay():.2f} ms")
    
    # Test state cloning
    print("\nTesting state cloning...")
    state = clone_state()
    print("State cloned successfully")
    
    # Create a new instance and load the state
    print("Creating a new instance and loading state...")
    new_instance = PythonBackbone()
    new_instance.build()  # Create basic structure
    new_instance.load_state(state)  # Load saved state
    
    # Verify the state was loaded correctly
    print("Verifying state...")
    print(f"Original delay: {measure_delay():.2f} ms")
    print(f"Cloned delay: {new_instance.measure_delay():.2f} ms")
    print(f"Original throughput: {get_global_rx() / 8 / 1e6:.2f} MB")
    print(f"Cloned throughput: {new_instance.get_global_rx() / 8 / 1e6:.2f} MB")
