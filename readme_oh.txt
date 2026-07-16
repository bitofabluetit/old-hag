hii

So I wanted to upload this before but wasn't sure of the response/redyness - there seems to be a bit of positive momentum with the knotreel project though so im just sharing a more recent application of the projects concept. For speed ive relied on ai to produce this readme - hehe 

# Computational Aging & Alzheimer's Topological Screener

This repository contains a standalone bio-computational screening and simulation suite. It is designed to explore the relationship between molecular structure, drug docking, and cellular longevity. 

By modeling structural proteins as 3D coordinate trajectories in phase space, we apply classical kinematics to evaluate anomalies like "Frozen Wobble" (rigidity aggregates) and "Attractor Collapse" in biological systems.

---

## 🔬 Core Modeling Concepts

Instead of relying on heavy deep-learning frameworks, this suite uses lightweight in silico mathematical models, classic distance geometry, and procedural physical proxies to simulate complex biological phenomena:

* **Topological Wobble Factor ($W$)**: A custom kinematic metric evaluating the relationship between a protein backbone's spatial radius, velocity, second-derivative curvature, and third-derivative jerk.
* **PubChem REST API Integration**: Dynamically queries the National Institutes of Health (NCBI) database to fetch real-world molecular weight, LogP (hydrophobicity), rotatable bonds, and formal charges for virtual screening [cite: 3.1].
* **Homotopy Transition Barriers**: Models folding transition pathways between native (high-entropy) and pathological (flat, low-entropy rigid sheet) conformations to calculate how effectively small molecules mechanically inhibit aggregation.
* **Progressive DNA Damage Response (DDR) Cell Culture**: A passaged cell culture model tracking HUVEC population dynamics, telomeric decay, and the SASP (Senescence-Associated Secretory Phenotype) bystander cascade.

---

## 📁 File Directory & Workflows

### 🧬 Endothelial Aging & Senolytics
* `endo_aging_scanner.py`: Performs a 4-point topological scan of vascular endothelial aging hallmarks (Loss of Proteostasis, Genomic Instability, Mitochondrial Decay, and Cellular Senescence). Computes baseline topological drift and exports a detailed PDF analysis report.
* `lifespan_sim.py`: Simulates passaged cell culture dynamics over 200 days under control conditions versus intermittent senolytic treatment (e.g., Fisetin), charting telomeric exhaustion.
* `comp_age.py`: Runs a virtual screening pipeline docking senolytics and geroprotective compounds into the ATP-binding cleft of human chaperone Hsp70 (PDB: `1S3X`), evaluating system wobble restoration.
* `MASTER_TOPO_AGE.py`: A master coordinator script executing a parallel 5x5 screening matrix (docking 5 compounds across 5 different human receptors) and running 500-day cellular lifespan simulations to project overall population longevity gains.
* `pubchem_age_topo.py`: An autonomous discovery engine that queries the live PubChem REST API for properties of an expanded library of 10 geroprotectors, running parallel docking against all 5 receptors.
* `relax.py`: A molecular dynamics sandbox that simulates the thermodynamic relaxation and equilibration of the Hsp70-Fisetin docked complex using Verlet integration coupled to a Langevin thermostat.

### 🧠 Alzheimer's Disease Fibrillization Prevention
* `what.py`: Focuses on Alzheimer's disease pathology. It downloads or procedurally models 5 major AD biotargets (including Beta-amyloid monomer, Tau protofibril filament, and BACE1) and screens 5 stabilizers (e.g., Donepezil, EGCG, Curcumin). It calculates a **Misfolding Inhibition Index** by evaluating the mechanical energy barrier the compound introduces along the aggregate folding pathway.

(Also as per usual this is by no means a finished product and any questions then let me know - I also have 30 odd colab scripts from the lead up to knotreel which im going to start going through and getting ready to atleast give the history of its development)
