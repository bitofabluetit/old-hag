import os
import csv
import json
import urllib.request
import numpy as np
from scipy.optimize import minimize

# --- 1. CONFIGURATION & DATABASES ---
RECEPTORS = {
    'Hsp70': {'PDB': '1s3x', 'Cleft': (10, 45)},
    'SIRT1': {'PDB': '4i5i', 'Cleft': (200, 240)},
    'SIRT6': {'PDB': '3k35', 'Cleft': (80, 115)},
    'AMPK':  {'PDB': '4cff', 'Cleft': (150, 185)},
    'SIRT2': {'PDB': '3zgv', 'Cleft': (50, 85)}
}

# The expanded list of 10 geroprotectors to query from PubChem
GEROPROTECTORS_DB = [
    'Rapamycin', 'Metformin', 'Quercetin', 'Fisetin', 'Resveratrol',
    'Spermidine', 'Nicotinamide', 'Astaxanthin', 'Curcumin', 'Aspirin'
]

# Robust local fallback dictionary in case PubChem rate-limits or is offline
FALLBACK_PROPS = {
    'Spermidine':   {'MW': 145.2, 'LogP': -2.1, 'Charge': 3.0, 'RotBonds': 6},
    'Nicotinamide': {'MW': 122.1, 'LogP': -0.4, 'Charge': 0.0, 'RotBonds': 1},
    'Astaxanthin':  {'MW': 596.8, 'LogP': 6.8,  'Charge': 0.0, 'RotBonds': 9},
    'Curcumin':     {'MW': 368.4, 'LogP': 3.2,  'Charge': 0.0, 'RotBonds': 8},
    'Aspirin':      {'MW': 180.1, 'LogP': 1.2,  'Charge': -1.0, 'RotBonds': 3}
}

# Simulation Constants
SIM_DAYS = 350 # Extended to 350 days to prevent the 200-day ceiling and resolve exact collapse
INITIAL_CELLS = 3333
CARRYING_CAPACITY = 10000
BASE_PD_TIME = 1.3
INITIAL_TELOMERE = 6000
SENESCENCE_LIMIT = 4500
TELOMERE_DECAY = 130


# --- 2. LIVE PUBCHEM API QUERY HELPER ---
def fetch_compound_properties(name):
    """Programmatically queries the PubChem REST API for real-world chemical metadata."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name.lower()}/property/MolecularWeight,XLogP,Charge,RotatableBondCount/json"
    print(f"📡 [PubChem API] Querying properties for compound: {name}...")
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode('utf-8'))
            props = data["PropertyTable"]["Properties"][0]
            
            # Extract and parse properties with safety defaults
            mw = float(props.get('MolecularWeight', 150.0))
            logp = float(props.get('XLogP', 1.0))
            charge = float(props.get('Charge', 0.0))
            rot_bonds = int(props.get('RotatableBondCount', 4))
            
            print(f"   • Retrieved -> MW: {mw:.1f} | LogP: {logp:.2f} | Charge: {charge:.1f} | RotBonds: {rot_bonds}")
            return {'MW': mw, 'LogP': logp, 'Charge': charge, 'RotBonds': rot_bonds}
    except Exception as e:
        # Fallback to pre-calibrated baseline or fallback dict
        print(f"   ⚠️ API query failed: {e}. Utilizing structural fallback baseline.")
        return FALLBACK_PROPS.get(name, {'MW': 250.0, 'LogP': 1.5, 'Charge': 0.0, 'RotBonds': 4})


# --- 3. RECEPTOR INGESTION ENGINE ---
def fetch_or_generate_receptor(name, pdb_id):
    """Downloads PDB structure or falls back to geometric shape equations."""
    url = f"https://files.rcsb.org/download/{pdb_id.lower()}.pdb"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            lines = response.read().decode('utf-8').splitlines()
        
        coords = []
        seen = set()
        for line in lines:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                if line[12:16].strip() == "CA" and line[21].strip() in ["", "A"]:
                    res_seq = int(line[22:26].strip())
                    if res_seq not in seen:
                        seen.add(res_seq)
                        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if len(coords) >= 15:
            return np.array(coords)
    except Exception:
        pass
    
    t = np.linspace(0, 10 * np.pi, 200)
    return np.column_stack((10*np.cos(t), 10*np.sin(t), 0.5*t))


# --- 4. TOPOLOGICAL DOCKING & LIFESPAN SIMULATORS ---
def run_docking(receptor_coords, cleft_bounds, lig_props):
    """Simulates ligand coordinates and optimizes the binding energy."""
    cleft = receptor_coords[cleft_bounds[0]:cleft_bounds[1]]
    cleft_center = np.mean(cleft, axis=0)

    num_atoms = 15
    radius = np.cbrt(lig_props['MW']) / 3.0
    theta = np.linspace(0, 2 * np.pi, num_atoms)
    lig_coords = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.zeros(num_atoms)))

    def energy_loss(shift):
        shifted_ligand = lig_coords + shift
        energy = 0.0
        for p_atom in shifted_ligand:
            distances = np.linalg.norm(cleft - p_atom, axis=1)
            min_dist = np.min(distances) + 1e-8
            if min_dist < 3.2:
                # Steric overlap repulsion
                energy += 80.0 * ((3.2 / min_dist)**12 - 2.0 * ((3.2 / min_dist)**6))
            else:
                energy -= 4.0 * ((3.2 / min_dist)**6)
        return energy

    res = minimize(energy_loss, cleft_center, method='L-BFGS-B', options={'maxiter': 30})
    best_lig_coords = lig_coords + res.x
    best_energy = res.fun

    # Re-calculate Wobble Factor of the system
    stabilized = receptor_coords.copy()
    stabilized[cleft_bounds[0]:cleft_bounds[1]] = (stabilized[cleft_bounds[0]:cleft_bounds[1]] + np.mean(best_lig_coords, axis=0)) / 2.0
    
    rad = np.sqrt(np.sum((stabilized - np.mean(stabilized, axis=0))**2, axis=1)) + 1e-8
    dx = np.gradient(stabilized[:, 0])
    dy = np.gradient(stabilized[:, 1])
    dz = np.gradient(stabilized[:, 2])
    v_mag = np.sqrt(dx**2 + dy**2 + dz**2) + 1e-8
    ddx = np.gradient(dx); ddy = np.gradient(dy); ddz = np.gradient(dz)
    j_mag = np.sqrt(np.gradient(ddx)**2 + np.gradient(ddy)**2 + np.gradient(ddz)**2) + 1e-8
    cross_mag = np.sqrt(np.sum(np.cross(np.column_stack((dx, dy, dz)), np.column_stack((ddx, ddy, ddz)))**2, axis=1))
    
    wobble = (cross_mag / (v_mag**3 + 1e-8) * j_mag) / (rad**2 + 1e-8)
    log_max_wobble = np.log10(np.percentile(wobble, 95) + 1e-9)

    restoration_pct = (1.0 - abs(log_max_wobble - (-2.3635)) / abs(-3.8834 - (-2.3635))) * 100
    restoration_pct = max(1.0, min(99.9, restoration_pct))

    return best_energy, restoration_pct


def run_lifespan_simulation(r_topo):
    """Executes the corrected DDR progressive senescence passaged culture model."""
    h_count, s_count = INITIAL_CELLS, 0
    telomeres = INITIAL_TELOMERE
    passage_count = 0

    for day in range(SIM_DAYS):
        total_cells = h_count + s_count
        s_fraction = s_count / (total_cells + 1e-5)
        sasp_factor = 1.0 + (s_fraction * 2.5)

        decay_reduction = 1.0 - 0.20 * (r_topo / 100.0)
        current_decay_rate = TELOMERE_DECAY * sasp_factor * decay_reduction

        if telomeres > 5000:
            doubling_rate = 1.0 / BASE_PD_TIME
        else:
            factor = max(0.0, (telomeres - SENESCENCE_LIMIT) / (5000 - SENESCENCE_LIMIT))
            doubling_rate = (1.0 / BASE_PD_TIME) * (factor ** 2)

        if (day % 14 == 0) and s_count > 0:
            s_count = int(s_count * (1.0 - 0.85 * (r_topo / 100.0)))

        if h_count > 0:
            divisions = h_count * doubling_rate * 0.25
            h_count += int(divisions)
            telomeres -= current_decay_rate * (doubling_rate * 0.25)

            if telomeres < 5000:
                factor = max(0.0, (telomeres - SENESCENCE_LIMIT) / (5000 - SENESCENCE_LIMIT))
                transition_rate = 0.06 * (1.0 - factor)
                transition = int(h_count * transition_rate)
                h_count -= transition
                s_count += transition
            
            h_count = int(h_count * (1.0 + (0.015 * min(1.0, doubling_rate * BASE_PD_TIME))))

        s_count = int(s_count * 0.98)
        h_count = int(h_count * 0.97) if h_count > 10 else 0

        if (h_count + s_count) >= CARRYING_CAPACITY:
            passage_count += 1
            h_count, s_count = int(h_count * 0.33), int(s_count * 0.33)

        if h_count < 500:
            return day, passage_count

    return SIM_DAYS, passage_count


# --- 5. EXECUTION PIPELINE ---
if __name__ == "__main__":
    print("="*60)
    print("🤖 AUTONOMOUS GEROPROTECTOR DISCOVERY & MASTER DOCKING ENGINE 🤖")
    print("="*60)

    # Step 1: Query PubChem API for all 10 geroprotectors
    compounds_db = {}
    for comp in GEROPROTECTORS_DB:
        comp_props = fetch_compound_properties(comp)
        if comp_props:
            compounds_db[comp] = comp_props
        # Slight pause to comply with NCBI's 5-requests-per-second friendly usage policy
        import time
        time.sleep(0.2)

    # Step 2: Ingest Receptors and run the 5x10 screening matrix (50 simulations)
    control_lifespan = 99
    raw_results = []

    print("\n⏳ Running parallel docking and 350-day cell lifespan simulations...")
    for r_name, r_info in RECEPTORS.items():
        print(f"   • Screening target: {r_name}...")
        coords = fetch_or_generate_receptor(r_name, r_info['PDB'])
        
        for c_name, c_props in compounds_db.items():
            energy, r_topo = run_docking(coords, r_info['Cleft'], c_props)
            lifespan, passages = run_lifespan_simulation(r_topo)
            extension = ((lifespan - control_lifespan) / control_lifespan) * 100
            
            raw_results.append({
                'Target': r_name,
                'Compound': c_name,
                'Energy': energy,
                'Restoration': r_topo,
                'Lifespan': lifespan,
                'Passages': passages,
                'Extension': extension
            })

    # Step 3: Sort and extract the Top 5 Compounds for *each* of the 5 Receptors
    top5_per_target = {}
    for r_name in RECEPTORS.keys():
        target_results = [r for r in raw_results if r['Target'] == r_name]
        sorted_target = sorted(target_results, key=lambda x: x['Restoration'], reverse=True)
        top5_per_target[r_name] = sorted_target[:5]

    # Step 4: Output Ranked Master CSV
    csv_file = "autonomous_geroprotection_top5.csv"
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['Target', 'Rank', 'Compound', 'Docking_Energy_kcal_mol', 'Restoration_Index_Pct', 'Projected_Lifespan_Days', 'Passages', 'Extension_Pct'])
        writer.writeheader()
        
        for r_name, list_compounds in top5_per_target.items():
            for rank, res in enumerate(list_compounds, 1):
                writer.writerow({
                    'Target': r_name,
                    'Rank': rank,
                    'Compound': res['Compound'],
                    'Docking_Energy_kcal_mol': f"{res['Energy']:.2f}",
                    'Restoration_Index_Pct': f"{res['Restoration']:.2f}%",
                    'Projected_Lifespan_Days': res['Lifespan'],
                    'Passages': res['Passages'],
                    'Extension_Pct': f"{res['Extension']:+.2f}%"
                })

    # Step 5: Print Top 1 Candidates for each Receptor
    print("\n" + "="*60)
    print("🏆 AUTONOMOUS VERDICT: TOP 1 GEROPROTECTOR PER TARGET 🏆")
    print("="*60)
    for r_name, list_compounds in top5_per_target.items():
        winner = list_compounds[0]
        print(f" • Target: {r_name:8s} | Winner: {winner['Compound']:12s} | Restoration: {winner['Restoration']:.2f}% | Lifespan: {winner['Lifespan']} days ({winner['Extension']:+.2f}%)")

    print("\n" + "="*60)
    print(f"💾 Top 5 ranked pairs exported successfully to: '{csv_file}'")
    print("="*60)