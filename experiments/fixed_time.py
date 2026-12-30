"""Historical fixed-time traffic controller (2025).

Portable extraction of the original notebook experiment; see README for limitations.
"""

import os
import csv
from pathlib import Path
import traci
import random
import numpy as np
import matplotlib.pyplot as plt

sumo_binary = os.environ.get("SUMO_BINARY", "sumo")
ROOT = Path(__file__).resolve().parents[1]
config_file = str(ROOT / "simulation" / "simulation.sumocfg")
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

TLS_ID = "C"

# Vehicle categories (ambulance most critical, bike least)
vehicle_types = ["ambulance", "bus", "truck", "car", "bike"]

# Routes dictionary
routes_dict = {
    "north": ["N_left", "N_straight", "N_right"],
    "south": ["S_left", "S_straight", "S_right"],
    "east":  ["E_left", "E_straight", "E_right"],
    "west":  ["W_left", "W_straight", "W_right"]
}

lanes = ["N_C_0", "S_C_0", "E_C_0", "W_C_0", "C_N_0", "C_S_0", "C_E_0", "C_W_0"]

vehicle_counter = 0

def get_state():
    """Return the number of vehicles and waiting time per lane."""
    state = []
    for lane in lanes:
        count = traci.lane.getLastStepVehicleNumber(lane)
        wait = traci.lane.getWaitingTime(lane)
        state.append(count)
        state.append(wait)
    return np.array(state)

def get_reward():
    """Reward function: negative of total waiting time."""
    total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
    return -total_wait

def take_action(phase):
    """Set traffic light phase."""
    traci.trafficlight.setPhase(TLS_ID, phase)

def run(sim_steps=5000):
    global vehicle_counter

    traci.start([sumo_binary, "-c", config_file])
    step = 0
    current_phase = 0
    phase_duration = 172
    
    waiting_history_total = []
    waiting_history_by_type = {vtype: [] for vtype in vehicle_types}

    while step < sim_steps:
        traci.simulationStep()

        # -------- VEHICLE GENERATION --------
        if step % 3 == 0:
            incoming = random.choice(["north", "south", "east", "west"])
            route = random.choice(routes_dict[incoming])

            # Inversely proportional spawn probability
            # Ambulance rarest, bikes most frequent
            spawn_probs = [0.02, 0.08, 0.15, 0.35, 0.40]
            vtype = random.choices(vehicle_types, weights=spawn_probs, k=1)[0]

            veh_id = f"veh{vehicle_counter}"
            if veh_id not in traci.vehicle.getIDList():
                traci.vehicle.add(veh_id, routeID=route, typeID=vtype)
                vehicle_counter += 1

        # -------- TRAFFIC LIGHT CONTROL --------
        if step % phase_duration == 0:
            current_phase = (current_phase + 1) % 2
            take_action(current_phase)

        # -------- METRICS --------
        total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
        waiting_history_total.append(total_wait)

        # Collect average waiting time by vehicle type
        type_wait = {vtype: 0 for vtype in vehicle_types}
        type_count = {vtype: 0 for vtype in vehicle_types}

        for veh in traci.vehicle.getIDList():
            vtype = traci.vehicle.getTypeID(veh)
            if vtype in vehicle_types:
                type_wait[vtype] += traci.vehicle.getWaitingTime(veh)
                type_count[vtype] += 1

        for vtype in vehicle_types:
            avg_wait = type_wait[vtype] / (type_count[vtype] + 1e-5)
            waiting_history_by_type[vtype].append(avg_wait)

        # -------- LOGGING --------
        if step % 100 == 0:
            print(f"Step {step}: Total Wait = {total_wait:.2f}, Active Vehicles = {len(traci.vehicle.getIDList())}")

        step += 1

    traci.close()

    # Export measurements from this run; these are not the saved 2025 results.
    with (OUTPUT / "baseline_trace.csv").open("w", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(["step", "lane_wait_sum"] + [
            f"{vt}_mean_wait" for vt in vehicle_types
        ])
        for index, value in enumerate(waiting_history_total):
            writer.writerow([index, value] + [waiting_history_by_type[vt][index] for vt in vehicle_types])

    # -------- PLOTTING --------
    steps = list(range(len(waiting_history_total)))
    total_wait_avg = np.mean(waiting_history_total)  
    print(f"Average Total Waiting Time (all vehicles): {total_wait_avg:.2f} seconds")
    for vt in ["ambulance", "truck", "bus"]:
        vt_avg = np.mean(waiting_history_by_type[vt])
        print(f"Average Waiting Time ({vt}): {vt_avg:.2f} seconds")

    # Plot total waiting time
    plt.figure(figsize=(15,5))
    plt.plot(steps, waiting_history_total, color='blue')
    plt.title("Existing", fontsize=22)
    plt.xlabel("Simulation Step", fontsize=18)
    plt.ylabel("Total Waiting Time (Seconds)", fontsize=18)
    plt.xticks(fontsize=14) 
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.show()
    color_map = {
        "ambulance": "blue",
        "truck": "red",
        "bus": "green"
    }
    # Plot waiting time by vehicle type
    plt.figure(figsize=(15,5))
    for vtype in ["ambulance", "truck", "bus"]:  # only these
        plt.plot(waiting_history_by_type[vtype], label=f"{vtype} Waiting Time", color=color_map[vtype])
    plt.title("Existing (Vehicle Type)", fontsize=22)
    plt.xlabel("Simulation Step", fontsize=18)
    plt.ylabel("Average Waiting Time (Seconds)", fontsize=18)
    plt.legend()
    plt.xticks(fontsize=14) 
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    run(sim_steps=int(os.environ.get("HYFURE_STEPS", "5000")))
