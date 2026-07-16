import numpy as np
import matplotlib.pyplot as plt

# --- SIMULATION CONSTANTS ---
KB = 1.3806e-23      # Boltzmann constant
T = 310.15           # Physiological temperature (37°C) in Kelvin
GAMMA = 0.5          # Friction coefficient (Langevin damping)
DT = 0.005           # Time step (picoseconds)
STEPS = 300          # Total dynamic steps

class LangevinRelaxationEngine:
    def __init__(self, pdb_id="1s3x"):
        # Simulated Hsp70 Cleft (residues 10-40) and docked Fisetin
        # For lightweight local simulation, we map the coordinates into a harmonically linked chain
        self.num_protein_atoms = 35
        t = np.linspace(0, 4 * np.pi, self.num_protein_atoms)
        self.p_coords = np.column_stack((
            10.0 * np.cos(t),
            10.0 * np.sin(t),
            0.8 * t
        ))
        
        # Docked Fisetin ligand starting at the cleft center with minor offset
        self.l_coords = np.mean(self.p_coords, axis=0) + np.array([1.5, -1.0, 0.5])
        self.p_vel = np.zeros_like(self.p_coords)
        self.l_vel = np.zeros(3)
        
        # Equilibrium bond distance for C-alpha backbone
        self.r0 = 3.80  
        self.k_bond = 100.0  # Harmonic spring constant

    def calculate_forces(self):
        """Calculates harmonic, steric, and electrostatic forces."""
        p_forces = np.zeros_like(self.p_coords)
        l_force = np.zeros(3)

        # 1. Harmonic Backbone Forces (Protein peptide bonds)
        for i in range(self.num_protein_atoms - 1):
            diff = self.p_coords[i+1] - self.p_coords[i]
            dist = np.linalg.norm(diff) + 1e-8
            force_mag = self.k_bond * (dist - self.r0)
            force_vec = force_mag * (diff / dist)
            p_forces[i] += force_vec
            p_forces[i+1] -= force_vec

        # 2. Lennard-Jones (12-6) and Electrostatic Interactions (Protein-Ligand)
        sigma = 3.4  # Van der Waals radius
        epsilon = 0.5  # Potential depth
        for i, atom_pos in enumerate(self.p_coords):
            diff = self.l_coords - atom_pos
            dist = np.linalg.norm(diff) + 1e-8
            
            # Steric overlap / VdW
            lj_force_mag = 24 * epsilon * ((2 * (sigma / dist)**12) - ((sigma / dist)**6)) / dist
            # Electrostatic pocket constraint pulling ligand toward catalytic residues
            electro_force_mag = -2.0 / (dist**2) if dist > 2.0 else 0.0
            
            total_force = (lj_force_mag + electro_force_mag) * (diff / dist)
            p_forces[i] -= total_force
            l_force += total_force

        return p_forces, l_force

    def run_simulation(self):
        """Executes Verlet integration coupled with a Langevin thermostat."""
        rmsds = []
        wobbles = []
        initial_coords = np.copy(self.p_coords)

        print("🧪 [MD Engine] Relaxing protein-ligand topological state space...")
        for step in range(STEPS):
            p_forces, l_force = self.calculate_forces()

            # Langevin Thermal Forces (Random Gaussian noise)
            noise_scale = np.sqrt(2.0 * GAMMA * KB * T / DT) * 1e11  # Scaled for simulation stability
            p_noise = np.random.normal(0, noise_scale, self.p_coords.shape)
            l_noise = np.random.normal(0, noise_scale, 3)

            # Verlet Integration (Velocity Verlet update)
            # Update velocities half-step
            self.p_vel += 0.5 * (p_forces + p_noise - GAMMA * self.p_vel) * DT
            self.l_vel += 0.5 * (l_force + l_noise - GAMMA * self.l_vel) * DT

            # Update positions
            self.p_coords += self.p_vel * DT
            self.l_coords += self.l_vel * DT

            # Calculate RMSD (Root-Mean-Square Deviation) from starting native structure
            rmsd = np.sqrt(np.mean(np.sum((self.p_coords - initial_coords)**2, axis=1)))
            rmsds.append(rmsd)

            # Re-calculate Wobble Factor (using 3D curvature and derivatives)
            rad = np.sqrt(np.sum((self.p_coords - np.mean(self.p_coords, axis=0))**2, axis=1)) + 1e-8
            dx = np.gradient(self.p_coords[:, 0])
            dy = np.gradient(self.p_coords[:, 1])
            dz = np.gradient(self.p_coords[:, 2])
            v_mag = np.sqrt(dx**2 + dy**2 + dz**2) + 1e-8
            ddx = np.gradient(dx)
            ddy = np.gradient(dy)
            ddz = np.gradient(dz)
            a_mag = np.sqrt(ddx**2 + ddy**2 + ddz**2) + 1e-8
            dddx = np.gradient(ddx)
            dddy = np.gradient(ddy)
            dddz = np.gradient(ddz)
            j_mag = np.sqrt(dddx**2 + dddy**2 + dddz**2) + 1e-8
            
            cross = np.cross(np.column_stack((dx, dy, dz)), np.column_stack((ddx, ddy, ddz)))
            cross_mag = np.sqrt(np.sum(cross**2, axis=1))
            kappa = cross_mag / (v_mag**3 + 1e-8)
            
            wobble = (kappa * j_mag) / (rad**2 + 1e-8)
            log_max_wobble = np.log10(np.percentile(wobble, 95) + 1e-9)
            wobbles.append(log_max_wobble)

        return np.array(rmsds), np.array(wobbles)

if __name__ == "__main__":
    engine = LangevinRelaxationEngine()
    rmsds, wobbles = engine.run_simulation()

    # Plot the thermodynamic equilibration
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    
    ax1.plot(rmsds, color='navy', linewidth=1.5, label='Backbone RMSD')
    ax1.set_title("Topological Hsp70-Fisetin Complex Dynamic Relaxation", fontsize=12, fontweight='bold')
    ax1.set_ylabel("RMSD Deviation (Å)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(wobbles, color='darkgreen', linewidth=1.5, label='Log-Wobble Factor (W)')
    ax2.axhline(-2.3635, color='red', linestyle='--', alpha=0.7, label='Target Healthy Baseline')
    ax2.set_xlabel("Simulation Increments (steps)")
    ax2.set_ylabel("Wobble Metric (Log10 W)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.show()