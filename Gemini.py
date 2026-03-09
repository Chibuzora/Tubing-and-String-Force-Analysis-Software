import numpy as np

def calculate_well_tensions(well_params, tool_params):
    """
    Analyzes forces on a string in a live oil well.
    All units in Imperial (ft, lbs, psi, inches) for industry standard.
    """
    # Constants
    SF = 0.6  # Safety Factor (60% of breaking strength)
    
    depths = np.arange(0, well_params['TD'] + 100, 100)
    results = []
    
    # 1. Piston Force (Upward force at stuffing box)
    area_string = np.pi * (tool_params['line_dia']**2) / 4
    piston_force = well_params['WHP'] * area_string
    
    for depth in depths:
        # 2. Hydrostatic/Buoyancy
        # Simplified: average fluid density used for buoyancy factor (BF)
        bf = 1 - (well_params['fluid_dens'] / 489.5) # 489.5 lb/ft3 is steel density
        
        # 3. Weight of string + tool
        w_string = depth * tool_params['unit_weight'] * bf
        w_tool = tool_params['tool_weight'] * bf
        
        # 4. Inclination / Friction (Normal Force)
        # Assuming a simplified build-up profile or average inclination
        inc_rad = np.radians(well_params['avg_inclination'])
        axial_weight = (w_string + w_tool) * np.cos(inc_rad)
        normal_force = (w_string + w_tool) * np.sin(inc_rad)
        friction_drag = normal_force * well_params['mu']
        
        # 5. Fluid Drag (Varies with velocity, simplified here as constant for RIH)
        fluid_drag = 0.001 * depth * well_params['viscosity'] 

        # TOTAL DYNAMIC TENSION (T_total)
        # Tension = Piston Force + Friction + Fluid Drag - (Weight * Cos(inc))
        # Note: In RIH (Running In Hole), weight works for you, others work against.
        total_tension = piston_force + friction_drag + fluid_drag - axial_weight
        
        # 6. Maximum Allowable Tension (Safety Limit)
        max_limit = min(tool_params['breaking_strength'], tool_params['weaklink']) * SF
        
        # Available 'Overpull' or Max Running Margin
        max_running_margin = max_limit - total_tension
        
        results.append({
            'depth': depth,
            'tension': round(total_tension, 2),
            'max_safe_pull': round(max_limit, 2),
            'margin': round(max_running_margin, 2)
        })
        
    return results

# Example Configuration
well = {
    'TD': 10000,            # ft
    'WHP': 3000,            # psi (Live well pressure)
    'fluid_dens': 62.4,     # lb/ft3
    'avg_inclination': 15,  # degrees
    'mu': 0.2,              # Friction coefficient (steel on steel)
    'viscosity': 5          # cp
}

tool = {
    'line_dia': 0.108,      # inches (Standard slickline)
    'unit_weight': 0.031,   # lb/ft
    'tool_weight': 150,     # lb
    'breaking_strength': 2200, 
    'weaklink': 1800
}

# Run Analysis
report = calculate_well_tensions(well, tool)

print(f"{'Depth (ft)':<10} | {'Tension (lbs)':<15} | {'Max Margin (lbs)'}")
print("-" * 45)
for r in report[::10]: # Print every 1000ft
    print(f"{r['depth']:<10} | {r['tension']:<15} | {r['margin']}")