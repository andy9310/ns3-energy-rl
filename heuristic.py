#!/usr/bin/env python3
"""
Rule-based controller for NS-3 backbone network using constant thresholds
"""
import sys
import pathlib
# ────────────────────────────────────────────────────────────────
# Add the Python bindings directory to sys.path
# ────────────────────────────────────────────────────────────────
root = pathlib.Path(__file__).resolve().parents[2]          # …/ns-3-dev
py_bind_dir = root / "build" / "bindings" / "python"
if str(py_bind_dir) not in sys.path:
    sys.path.insert(0, str(py_bind_dir))

lib_dir = root / "build" / "lib"
if str(lib_dir) not in sys.path:
    sys.path.insert(0, str(lib_dir))
import networkx as nx
import numpy as np
import time
import argparse
import matplotlib.pyplot as plt
from rl_env import EnergyRoutingEnv
import ns3_backbone_ctrl as ctrl

class RuleBasedController:
    def __init__(self, buffer_threshold=0.3, buffer_growth_threshold=0.3, 
                 util_preserve_threshold=0.5, util_cap_threshold=0.7):
        """
        Initialize controller with threshold values
        
        :param buffer_threshold: Links with buffer utilization below this will be considered for shutdown
        :param buffer_growth_threshold: Links with buffer growth rate below this will be considered for shutdown
        :param util_preserve_threshold: Links with utilization above this will be preserved (not shutdown)
        :param util_cap_threshold: Maximum allowed utilization; exceeding this will trigger link reopening
        """
        self.buffer_threshold = buffer_threshold
        self.buffer_growth_threshold = buffer_growth_threshold
        self.util_preserve_threshold = util_preserve_threshold
        self.util_cap_threshold = util_cap_threshold
        
        # For storing metrics during simulation
        self.energy_savings = []
        self.throughputs = []
        self.delays = []
        self.steps = []
        
    def run(self, env, num_steps=100, visualize=True, log_dir="./rule_based_logs"):
        """
        Run the rule-based controller for specified steps
        
        :param env: EnergyRoutingEnv instance
        :param num_steps: Number of simulation steps to run
        :param visualize: Whether to generate visualization of results
        :param log_dir: Directory to save logs and visualizations
        :return: Dictionary with simulation results
        """
        # Reset metrics storage
        self.energy_savings = []
        self.throughputs = []
        self.delays = []
        self.steps = []
        
        # Reset environment
        obs, _ = env.reset()
        total_links = len(obs)
        
        # Initial state: all links are on
        link_states = np.ones(total_links, dtype=bool)
        
        print(f"Starting rule-based simulation with thresholds:")
        print(f"  Buffer threshold: {self.buffer_threshold}")
        print(f"  Buffer growth threshold: {self.buffer_growth_threshold}")
        print(f"  Utilization preserve threshold: {self.util_preserve_threshold}")
        print(f"  Utilization cap threshold: {self.util_cap_threshold}")
        
        # Track closed links for reopening priority
        closed_links = []
        
        # Run simulation for specified steps
        for step in range(num_steps):
            print(f"\nStep {step+1}/{num_steps}")
            
            # Get current state from environment
            stats = ctrl.get_link_stats()
            if np.sum(link_states) == 0:
                print("  Warning: No active links detected - activating all links")
                link_states = np.ones(total_links, dtype=bool)
                ctrl.set_links(link_states.tolist())
                # Skip the rest of this iteration to let traffic stabilize
                continue
            # Track buffer history for growth rate calculation
            if step == 0:
                # Initialize buffer history
                buffer_history = {i: [stats[i][0]] for i in range(total_links)}
            else:
                # Update buffer history (keep last 5 seconds of data)
                for i in range(total_links):
                    buffer_history[i].append(stats[i][0])
                    if len(buffer_history[i]) > 5/env.step_t:  # 5 seconds of history
                        buffer_history[i].pop(0)
            
            # Calculate buffer growth rates
            buffer_growth_rates = np.zeros(total_links)
            for i in range(total_links):
                if len(buffer_history[i]) >= 2:
                    # Simple growth rate calculation (current - oldest) / time
                    buffer_growth_rates[i] = (buffer_history[i][-1] - buffer_history[i][0]) / (len(buffer_history[i]) * env.step_t)
            
            # Apply rule-based control logic
            new_link_states = np.copy(link_states)
            
            # Phase 1: Identify links that can be closed based on buffer utilization and growth rate
            for i in range(total_links):
                buf_util = stats[i][0]
                link_util = stats[i][1]
                
                # Rule 1: Close links with low buffer AND low growth rate, but preserve high utilization links
                if buf_util < self.buffer_threshold and buffer_growth_rates[i] < self.buffer_growth_threshold:
                    if link_util < self.util_preserve_threshold:
                        new_link_states[i] = False
                        if i not in closed_links:
                            closed_links.append(i)
            
            # Phase 2: Ensure every node has at least one active link
            network_graph = nx.Graph()
            # Add all nodes to the graph first (regardless of links)
            for u, v in env._pairs:
                network_graph.add_node(u)
                network_graph.add_node(v)

            for i, (u, v) in enumerate(env._pairs):
                if new_link_states[i]:  # Only add links that are active
                    network_graph.add_edge(u, v)

            # Get all nodes from original topology
            all_nodes = set()
            for u, v in env._pairs:
                all_nodes.add(u)
                all_nodes.add(v)

            # Check if graph is connected (all switches can reach each other)
            if len(network_graph.nodes) > 1:
                if not nx.is_connected(network_graph):
                    print("  Warning: Network would become disconnected - restoring connectivity")
                    
                    # Find all connected components
                    components = list(nx.connected_components(network_graph))
                    
                    # Need to connect all components to the largest one
                    largest_component = max(components, key=len)
                    
                    # For each smaller component, find and enable a link to connect it
                    for component in components:
                        if component == largest_component:
                            continue
                            
                        # Find a link that connects this component to any other
                        for i, (u, v) in enumerate(env._pairs):
                            if not new_link_states[i]:  # Only consider links we've turned off
                                # If this link connects the component to another component
                                if (u in component and v not in component) or (v in component and u not in component):
                                    new_link_states[i] = True
                                    print(f"  Restoring link {i} to maintain network connectivity")
                                    if i in closed_links:
                                        closed_links.remove(i)
                                    break
            else:
                print("  Warning: No active links found or only single node in graph")
                # Force all links to be active if graph is empty
                new_link_states = np.ones(total_links, dtype=bool)

            # Phase 3: Check if any active link exceeds the cap threshold and reopen links if needed
            active_links_utilization = [stats[i][1] if new_link_states[i] else 0 for i in range(total_links)]
            overloaded = any(util > self.util_cap_threshold for util in active_links_utilization)
            
            if overloaded:
                print(f"  Overloaded links detected, reopening closed links")
                # Reopen links in the order they were closed until no link exceeds cap
                while closed_links and overloaded:
                    # Pop the most recently closed link
                    link_to_reopen = closed_links.pop()
                    new_link_states[link_to_reopen] = True
                    print(f"  Reopening link {link_to_reopen}")
                    
                    # Simulate redistribution of traffic (simplified model)
                    # We can't actually calculate this without running the simulation,
                    # so we'll just assume reopening helps and check next step
                    overloaded = False
            
            # Apply the new link states
            ctrl.set_links(new_link_states.tolist())
            link_states = new_link_states
            
            # Run simulation step
            obs, reward, terminated, truncated, info = env.step(np.array([
                self.buffer_threshold, self.util_preserve_threshold, self.util_cap_threshold
            ]))
            
            # Extract metrics
            energy_usage = info.get('energy', 0)
            energy_saving = 1.0 - energy_usage
            throughput = info.get('throughput', 0)
            delay = info.get('delay', 0)
            normalized_delay = info.get('normalized_delay', 1.0)
            
            # Store metrics
            self.energy_savings.append(energy_saving)
            self.throughputs.append(throughput)
            self.delays.append(delay)
            self.steps.append(step)
            
            # Print status
            # active_links = np.sum(link_states)
            active_physical_links = sum(1 for i in range(0, total_links, 2) 
                           if i+1 < total_links and (link_states[i] or link_states[i+1]))
            physical_links = total_links // 2
            print(f"  Active links: {active_physical_links}/{physical_links} ({active_physical_links/physical_links*100:.1f}%)")
            print(f"  Energy saving: {energy_saving:.3f}")
            print(f"  Throughput: {throughput:.2f} Mbps")
            print(f"  Delay: {delay:.2f} ms (normalized: {normalized_delay:.2f})")
            
            if terminated or truncated:
                print("Environment signaled termination")
                break
        
        # Generate visualization if requested
        if visualize:
            self.visualize_results(log_dir)
        
        # Return results
        return {
            'energy_savings': self.energy_savings,
            'throughputs': self.throughputs,
            'delays': self.delays,
            'steps': self.steps,
            'final_energy_saving': self.energy_savings[-1] if self.energy_savings else 0,
            'final_throughput': self.throughputs[-1] if self.throughputs else 0,
            'final_delay': self.delays[-1] if self.delays else 0
        }
    
    def visualize_results(self, log_dir="./rule_based_logs"):
        """Generate visualization of simulation results"""
        import os
        os.makedirs(log_dir, exist_ok=True)
        
        # Create figure with 3 subplots
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        # Plot energy savings
        ax1.plot(self.steps, self.energy_savings, 'g-')
        ax1.set_title('Energy Savings')
        ax1.set_ylabel('Energy Saving Ratio')
        ax1.set_ylim(0, 1)
        ax1.grid(True)
        
        # Plot throughput
        ax2.plot(self.steps, self.throughputs, 'b-')
        ax2.set_title('Network Throughput')
        ax2.set_ylabel('Throughput (Mbps)')
        ax2.grid(True)
        
        # Plot delay
        ax3.plot(self.steps, self.delays, 'r-')
        ax3.set_title('Network Delay')
        ax3.set_xlabel('Simulation Step')
        ax3.set_ylabel('Delay (ms)')
        ax3.grid(True)
        
        # Save figure
        plt.tight_layout()
        plt.savefig(f"{log_dir}/rule_based_results.png")
        plt.close()
        
        print(f"Visualization saved to {log_dir}/rule_based_results.png")


def main():
    """Main function to run the rule-based controller"""
    parser = argparse.ArgumentParser(description="Rule-based controller for NS-3 backbone network")
    parser.add_argument("--buffer", type=float, default=0.3,
                        help="Buffer utilization threshold for closing links")
    parser.add_argument("--growth", type=float, default=0.3,
                        help="Buffer growth rate threshold for closing links")
    parser.add_argument("--preserve", type=float, default=0.5,
                        help="Link utilization threshold to preserve links")
    parser.add_argument("--cap", type=float, default=0.7,
                        help="Maximum allowed link utilization")
    parser.add_argument("--steps", type=int, default=100,
                        help="Number of simulation steps to run")
    parser.add_argument("--step-time", type=float, default=0.5,
                        help="Simulation step time in seconds")
    parser.add_argument("--sim-time", type=float, default=60.0,
                        help="Total simulation time in seconds")
    parser.add_argument("--log-dir", type=str, default="./rule_based_logs",
                        help="Directory to save logs and visualizations")
    parser.add_argument("--no-viz", action="store_true",
                        help="Disable visualization")
    
    args = parser.parse_args()
    
    # Create environment
    env = EnergyRoutingEnv(step_t=args.step_time, sim_t=args.sim_time)
    
    # Create controller
    controller = RuleBasedController(
        buffer_threshold=args.buffer,
        buffer_growth_threshold=args.growth,
        util_preserve_threshold=args.preserve,
        util_cap_threshold=args.cap
    )
    
    # Run controller
    results = controller.run(
        env, 
        num_steps=args.steps,
        visualize=not args.no_viz,
        log_dir=args.log_dir
    )
    
    # Print final results
    print("\nSimulation completed")
    print(f"Final energy saving: {results['final_energy_saving']:.3f}")
    print(f"Final throughput: {results['final_throughput']:.2f} Mbps")
    print(f"Final delay: {results['final_delay']:.2f} ms")


if __name__ == "__main__":
    main()