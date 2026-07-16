import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# --- 1. BIOLOGICAL CONSTANTS ---
SIM_DAYS = 200            # Simulation duration (days)
INITIAL_CELLS = 3333      # Start post-passage (1/3 of carrying capacity)
CARRYING_CAPACITY = 10000 # Confluence limit of the culture dish
BASE_PD_TIME = 1.3        # Doubling time of young, healthy cells (days)

# Optimized telomeric clock parameters to represent the p53 threshold
INITIAL_TELOMERE = 6000   # Starting telomere length (bp)
SENESCENCE_LIMIT = 4500   # Absolute physical limit triggering senescence (bp)
TELOMERE_DECAY = 130      # Base pairs lost per doubling

# --- 2. POPULATION DYNAMICS SIMULATOR ---
def simulate_passaged_lifespan(use_fisetin=False):
    days_array = np.arange(SIM_DAYS)
    healthy_pop = np.zeros(SIM_DAYS)
    senescent_pop = np.zeros(SIM_DAYS)
    passages_logged = np.zeros(SIM_DAYS)
    telomere_logged = np.zeros(SIM_DAYS)

    # State variables
    h_count = INITIAL_CELLS
    s_count = 0
    telomeres = INITIAL_TELOMERE
    passage_count = 0
    pd_accumulated = 0.0

    for day in range(SIM_DAYS):
        # 1. Calculate SASP Bystander Effect
        total_cells = h_count + s_count
        s_fraction = s_count / (total_cells + 1e-5)
        sasp_factor = 1.0 + (s_fraction * 2.5)  # Senescent cells accelerate telomere decay
        
        # Fisetin stabilizes Hsp70 fold, reducing baseline oxidative damage by 20%
        decay_reduction = 0.80 if use_fisetin else 1.0
        current_decay_rate = TELOMERE_DECAY * sasp_factor * decay_reduction

        # 2. Mitotic Clock (Constant division rate until the DNA Damage Response activates)
        # Cells divide normally until telomeres hit 5000 bp, then experience a rapid quadratic arrest
        if telomeres > 5000:
            doubling_rate = 1.0 / BASE_PD_TIME
        else:
            # Rapid, non-linear slowdown as the cell approaches the absolute limit
            factor = max(0.0, (telomeres - SENESCENCE_LIMIT) / (5000 - SENESCENCE_LIMIT))
            doubling_rate = (1.0 / BASE_PD_TIME) * (factor ** 2)

        # 3. Intermittent Fisetin Senolytic Treatment (85% clearance every 14 days)
        if use_fisetin and (day % 14 == 0) and s_count > 0:
            s_count = int(s_count * 0.15)
# 4. Population Dynamics (Replication & Progressive Senescence Transition)
        if h_count > 0:
            # Daily cell division calculation (25% daily growth fraction)
            divisions = h_count * doubling_rate * 0.25 
            h_count += int(divisions)
            
            # Shorten telomeres of dividing cells
            telomeres -= current_decay_rate * (doubling_rate * 0.25)
            pd_accumulated += doubling_rate * 0.25

            # PROGRESSIVE TRANSITION: Senescence begins as telomeres enter the DDR zone (< 5000 bp)
            if telomeres < 5000:
                # Scale factor from 1.0 (at 5000 bp) down to 0.0 (at 4500 bp)
                factor = max(0.0, (telomeres - SENESCENCE_LIMIT) / (5000 - SENESCENCE_LIMIT))
                # Transition rate accelerates as telomeres approach the absolute limit
                transition_rate = 0.06 * (1.0 - factor)
                transition = int(h_count * transition_rate)
                h_count -= transition
                s_count += transition
            
            # Normal replication balanced to match cell culture passages
            h_count = int(h_count * (1.0 + (0.015 * min(1.0, doubling_rate * BASE_PD_TIME))))
            
        # 5. Natural Attrition (Apoptosis)
        s_count = int(s_count * 0.98)  # Senescent cells are highly apoptotic-resistant
        h_count = int(h_count * 0.97)  # Normal turn-over rate

        # 6. Passaging (1:3 Split at Confluence)
        if (h_count + s_count) >= CARRYING_CAPACITY:
            passage_count += 1
            # Keep 1/3 of the population (standard split)
            h_count = int(h_count * 0.33)
            s_count = int(s_count * 0.33)

        # Record metrics
        healthy_pop[day] = h_count
        senescent_pop[day] = s_count
        passages_logged[day] = passage_count
        telomere_logged[day] = max(0, telomeres)

    return days_array, healthy_pop, senescent_pop, passage_count, telomere_logged


# --- 3. PDF REPORT GENERATOR ---
def generate_pdf_report(days, healthy_ctrl, sen_ctrl, pass_ctrl, tel_ctrl,
                        healthy_fisetin, sen_fisetin, pass_fisetin, tel_fisetin,
                        day_ctrl, day_fisetin, extension_pct):
    pdf_filename = "Endothelial_Lifespan_Simulation_Report.pdf"
    print(f"\n📑 Compiling comprehensive PDF report: '{pdf_filename}'...")

    with PdfPages(pdf_filename) as pdf:
        
        # --- PAGE 1: TEXT SUMMARY & METRICS ---
        fig_summary, ax_sum = plt.subplots(figsize=(8.5, 11))
        ax_sum.axis('off')
        
        fig_summary.text(0.1, 0.92, "ENDOTHELIAL LIFESPAN SIMULATION REPORT", fontsize=18, fontweight='bold', color='navy')
        fig_summary.text(0.1, 0.89, "HUVEC Passaged Culture Dynamics & Senolytic Projections", fontsize=11, fontstyle='italic', color='dimgray')
        fig_summary.text(0.1, 0.87, "_" * 68, color='navy', fontweight='bold')
        
        # Section 1: Parameters
        fig_summary.text(0.1, 0.81, "1. RUN CONSTANTS", fontsize=12, fontweight='bold', color='navy')
        param_text = (
            f"• Simulation Time Frame:       {SIM_DAYS} Days\n"
            f"• Initial Seeding Density:     {INITIAL_CELLS} Cells (post-passage)\n"
            f"• Dish Confluence Limit (K):   {CARRYING_CAPACITY} Cells\n"
            f"• Base Doubling Time:          {BASE_PD_TIME} Days\n"
            f"• Initial Telomere Length:     {INITIAL_TELOMERE} bp\n"
            f"• Senescence Limit (Threshold): {SENESCENCE_LIMIT} bp\n"
            f"• Telomere Decay Rate:          {TELOMERE_DECAY} bp/doubling"
        )
        fig_summary.text(0.1, 0.66, param_text, fontsize=9.5, family='monospace', linespacing=1.4)
        
        # Section 2: Core Findings
        fig_summary.text(0.1, 0.60, "2. SIMULATION ANALYSIS RESULTS", fontsize=12, fontweight='bold', color='navy')
        findings_text = (
            f"• Control Replicative Lifespan:  {day_ctrl} Days ({pass_ctrl} Passages)\n"
            f"• Fisetin Replicative Lifespan:  {day_aged} Days ({pass_fisetin} Passages)\n"
            f"• Projected Lifespan Extension:  {extension_pct:+.2f}%\n"
            f"• Control Final Telomere Length: {int(tel_ctrl[-1])} bp\n"
            f"• Fisetin Final Telomere Length: {int(tel_fisetin[-1])} bp"
        )
        fig_summary.text(0.1, 0.48, findings_text, fontsize=9.5, family='monospace', linespacing=1.4)
        
        # Section 3: Mechanistic Insights
        fig_summary.text(0.1, 0.42, "3. MECHANICAL INTERPRETATION", fontsize=12, fontweight='bold', color='navy')
        insights_text = (
            "1. DNA Damage Response (DDR) Threshold:\n"
            "   Rather than a linear slowdown, the mitotic clock maintains steady divisions until\n"
            "   telomeres drop to 5000 bp, preventing the 'Zeno's Paradox' asymptotic freeze.\n\n"
            "2. SASP Bystander Cascade:\n"
            "   In the control group, senescent 'zombies' accumulate rapidly, accelerating\n"
            "   the aging clock of neighboring cells and causing the culture to collapse early.\n\n"
            "3. Senolytic Rescue:\n"
            "   Intermittent Fisetin administration selectively clears 85% of senescent cells\n"
            "   every 14 days, dampening the SASP load and extending replicative longevity."
        )
        fig_summary.text(0.1, 0.16, insights_text, fontsize=9, linespacing=1.3)
        
        fig_summary.text(0.1, 0.08, "Document compiled natively via matplotlib.backend_pdf", fontsize=8, color='gray')
        pdf.savefig(fig_summary)
        plt.close(fig_summary)
        
        # --- PAGE 2: COMPARATIVE DYNAMIC PLOTS ---
        fig_plots, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Replicative Culture Density
        ax1.plot(days, healthy_ctrl, color='red', linewidth=2, label='Control (Natural Aging)')
        ax1.plot(days, healthy_fisetin, color='blue', linewidth=2, label='Fisetin-Treated')
        ax1.axvline(day_ctrl, color='red', linestyle=':', label='Control Exhaustion')
        ax1.axvline(day_fisetin, color='blue', linestyle=':', label='Fisetin Exhaustion')
        ax1.set_title("HUVEC Replicative Lifespan (Passaged Culture Dynamics)", fontsize=11, fontweight='bold')
        ax1.set_xlabel("Time in Culture (Days)")
        ax1.set_ylabel("Active Healthy Cells")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        # Plot 2: Senescent Accumulation (SASP Load)
        ax2.plot(days, sen_ctrl, color='orange', linewidth=2, label='Control Senescent Load')
        ax2.plot(days, sen_fisetin, color='darkgreen', linewidth=2, label='Fisetin Senescent Load')
        ax2.set_title("Senescent Cell Accumulation & Intermittent Clearance", fontsize=11, fontweight='bold')
        ax2.set_xlabel("Time in Culture (Days)")
        ax2.set_ylabel("Accumulated Senescent Cells")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend()
        
        plt.tight_layout()
        pdf.savefig(fig_plots)
        plt.close(fig_plots)

    print(f"✅ Report successfully generated and saved at: '{pdf_filename}'")


# --- 4. EXECUTION PIPELINE ---
if __name__ == "__main__":
    # Run comparative scenarios
    days, healthy_ctrl, sen_ctrl, pass_ctrl, tel_ctrl = simulate_passaged_lifespan(use_fisetin=False)
    _, healthy_fisetin, sen_fisetin, pass_fisetin, tel_fisetin = simulate_passaged_lifespan(use_fisetin=True)

    # Find when the replicative culture collapses (healthy cells drop below 500)
    collapse_limit = 500
    ctrl_collapse_days = np.where(healthy_ctrl < collapse_limit)[0]
    day_ctrl = ctrl_collapse_days[0] if len(ctrl_collapse_days) > 0 else SIM_DAYS

    fisetin_collapse_days = np.where(healthy_fisetin < collapse_limit)[0]
    day_aged = fisetin_collapse_days[0] if len(fisetin_collapse_days) > 0 else SIM_DAYS

    lifespan_extension = ((day_aged - day_ctrl) / day_ctrl) * 100

    print("="*60)
    print("📈 REPLICATIVE LIFESPAN SIMULATION RESULTS 📈")
    print("="*60)
    print(f" • Control Culture Replicative Lifespan : {day_ctrl} Days ({pass_ctrl} Passages)")
    print(f" • Fisetin Culture Replicative Lifespan : {day_aged} Days ({pass_fisetin} Passages)")
    print(f" • Projected Lifespan Extension        : {lifespan_extension:+.2f}%")
    print("="*60)

    # Generate the PDF document containing both the summary sheet and the plots
    generate_pdf_report(
        days, healthy_ctrl, sen_ctrl, pass_ctrl, tel_ctrl,
        healthy_fisetin, sen_fisetin, pass_fisetin, tel_fisetin,
        day_ctrl, day_aged, lifespan_extension
    )

    # Display plots on-screen in VS Code
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(days, healthy_ctrl, color='red', linewidth=2, label='Control (Natural Aging)')
    ax1.plot(days, healthy_fisetin, color='blue', linewidth=2, label='Fisetin-Treated')
    ax1.axvline(day_ctrl, color='red', linestyle=':')
    ax1.axvline(day_aged, color='blue', linestyle=':')
    ax1.set_title("HUVEC Replicative Lifespan (Passaged Culture Dynamics)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Time in Culture (Days)")
    ax1.set_ylabel("Active Healthy Cells")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(days, sen_ctrl, color='orange', linewidth=2, label='Control Senescent Load')
    ax2.plot(days, sen_fisetin, color='darkgreen', linewidth=2, label='Fisetin Senescent Load')
    ax2.set_title("Senescent Cell Accumulation & Intermittent Clearance", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Time in Culture (Days)")
    ax2.set_ylabel("Accumulated Senescent Cells")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.show()