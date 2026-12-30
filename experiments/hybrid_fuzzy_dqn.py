"""Historical HyFURE controller with fuzzy urgency and vehicle tiers (2025).

Portable extraction of the original notebook experiment; see README for limitations.
"""

import os
import csv
from pathlib import Path
import traci
import random
import numpy as np
from collections import deque
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import matplotlib.pyplot as plt
import pickle

# SUMO CONFIG
sumo_binary = os.environ.get("SUMO_BINARY", "sumo")
ROOT = Path(__file__).resolve().parents[1]
config_file = str(ROOT / "simulation" / "simulation.sumocfg")
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)
TLS_ID = "C"

# VEHICLES
vehicle_types = ["ambulance", "bus", "truck", "car", "bike"]
# frequencies (relative); lower means rarer
vehicle_freq_weights = {
    "ambulance": 0.02,
    "bus": 0.05,
    "truck": 0.1,
    "car": 0.4,
    "bike": 0.43
}

routes_dict = {
    "north": ["N_left", "N_straight", "N_right"],
    "south": ["S_left", "S_straight", "S_right"],
    "east":  ["E_left", "E_straight", "E_right"],
    "west":  ["W_left", "W_straight", "W_right"]
}

# lanes used for state (incoming lanes to junction C)
lanes = ["N_C_0", "S_C_0", "E_C_0", "W_C_0",
         "C_N_0", "C_S_0", "C_E_0", "C_W_0"]

vehicle_counter = 0

# DQN + RL PARAMETERS
# Original state: counts+waits for 8 lanes => 16 entries.
# We append 4 fuzzy urgency scores (one per incoming road) -> new state_size = 20
STATE_BASE = len(lanes) * 2
FUZZY_SIZE = 4
STATE_SIZE = STATE_BASE + FUZZY_SIZE

ACTION_SIZE = 4
MIN_GREEN = 10     # minimum seconds/steps to keep a phase

GAMMA = 0.95
LEARNING_RATE = 0.001
MEMORY_SIZE = 50000
BATCH_SIZE = 64
EPSILON = 1.0
EPSILON_DECAY = 0.99995
EPSILON_MIN = 0.05

REPLAY_MEMORY = deque(maxlen=MEMORY_SIZE)

# Traffic light states (unchanged)
actions = [
    "GGGGggrrrrrrrrrrrrrrrrrr",  # North
    "rrrrrrGGGGggrrrrrrrrrrrr",  # East
    "rrrrrrrrrrrrGGGGggrrrrrr",  # South
    "rrrrrrrrrrrrrrrrrrGGGGgg",  # West
]

# Vehicle tier weights in the historical reward
vehicle_tiers = {
    "ambulance": 5,
    "bus": 4,
    "truck": 3,
    "car": 2,
    "bike": 1
}

# DQN MODEL
def build_model(state_size, action_size):
    model = models.Sequential()
    model.add(layers.Dense(128, input_dim=state_size, activation='relu'))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(action_size, activation='linear'))
    model.compile(loss='mse', optimizer=optimizers.Adam(learning_rate=LEARNING_RATE))
    return model

model = build_model(STATE_SIZE, ACTION_SIZE)
target_model = build_model(STATE_SIZE, ACTION_SIZE)
target_model.set_weights(model.get_weights())

# SIMPLE FUZZY MODULE
# Purpose: compute urgency in [0,1] for each incoming direction (N,S,E,W)
# Inputs: count and waiting time (aggregate for that direction)
# Approach: simple triangular membership functions and rules:
#    - if (count is high) OR (wait is high) => urgency high
#    - else if (count is medium) OR (wait is medium) => urgency medium
#    - else urgency low
# Output: numerical urgency in [0,1]

def mf_low(x, a, b):
    # decreasing linear from 1 at <= a to 0 at >= b
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / (b - a)

def mf_med(x, a, b, c):
    # triangular peak at b, zero at a and c
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

def mf_high(x, a, b):
    # increasing linear from 0 at <= a to 1 at >= b
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / (b - a)

def compute_direction_aggregates():
    """
    Returns per-direction aggregates: counts and waits aggregated from lane
    mapping: north -> N_C_0 ; south-> S_C_0 ; east-> E_C_0 ; west-> W_C_0
    (If there are multiple approach lanes for directions modify here)
    """
    counts = {}
    waits = {}
    counts['north'] = traci.lane.getLastStepVehicleNumber("N_C_0")
    waits['north'] = traci.lane.getWaitingTime("N_C_0")
    counts['south'] = traci.lane.getLastStepVehicleNumber("S_C_0")
    waits['south'] = traci.lane.getWaitingTime("S_C_0")
    counts['east'] = traci.lane.getLastStepVehicleNumber("E_C_0")
    waits['east'] = traci.lane.getWaitingTime("E_C_0")
    counts['west'] = traci.lane.getLastStepVehicleNumber("W_C_0")
    waits['west'] = traci.lane.getWaitingTime("W_C_0")
    return counts, waits

def fuzzy_urgency_for_direction(count, wait):
    """
    count: integer vehicles on lane
    wait: waiting time seconds (SUMO uses seconds for waiting time)
    returns urgency in [0,1]
    """
    # Original fuzzy membership thresholds
    # counts: low <=1, med ~3, high >=6
    c_low_a, c_low_b = 0.5, 2.0
    c_med_a, c_med_b, c_med_c = 1.0, 3.0, 6.0
    c_high_a, c_high_b = 4.0, 7.0

    # waits: low <=2s, med ~8s, high >=20s
    w_low_a, w_low_b = 0.5, 4.0
    w_med_a, w_med_b, w_med_c = 2.0, 8.0, 20.0
    w_high_a, w_high_b = 10.0, 30.0

    # membership degrees
    c_low = mf_low(count, c_low_a, c_low_b)
    c_med = mf_med(count, c_med_a, c_med_b, c_med_c)
    c_high = mf_high(count, c_high_a, c_high_b)

    w_low = mf_low(wait, w_low_a, w_low_b)
    w_med = mf_med(wait, w_med_a, w_med_b, w_med_c)
    w_high = mf_high(wait, w_high_a, w_high_b)

    # Rules (Mamdani-style - using max/min; then defuzzify by weighted average of output labels)
    # Define output labels numeric centers: low=0.2, med=0.5, high=0.9
    out_low = 0.2
    out_med = 0.5
    out_high = 0.9

    # Rule strengths:
    # R1: if count high OR wait high -> urgency high
    r1 = max(c_high, w_high)
    # R2: if count med OR wait med -> urgency med
    r2 = max(c_med, w_med)
    # R3: if count low AND wait low -> urgency low
    r3 = min(c_low, w_low)

    # Combine via weighted average (simple centroid approximation)
    numer = r1 * out_high + r2 * out_med + r3 * out_low
    denom = (r1 + r2 + r3) if (r1 + r2 + r3) > 0 else 1e-6
    urgency = numer / denom
    # clamp
    return float(max(0.0, min(1.0, urgency)))

def compute_fuzzy_urgencies():
    counts, waits = compute_direction_aggregates()
    urgencies = [
        fuzzy_urgency_for_direction(counts['north'], waits['north']),
        fuzzy_urgency_for_direction(counts['south'], waits['south']),
        fuzzy_urgency_for_direction(counts['east'], waits['east']),
        fuzzy_urgency_for_direction(counts['west'], waits['west']),
    ]
    return urgencies  # [north, south, east, west]

# HELPER FUNCTIONS FOR RL
def get_state():
    """Return combined state: lane counts, lane waits, and 4 fuzzy urgencies."""
    state = []
    # lane-level counts & waits (order same as 'lanes' list)
    for lane in lanes:
        state.append(traci.lane.getLastStepVehicleNumber(lane))
        state.append(traci.lane.getWaitingTime(lane))
    # fuzzy urgencies: [N, S, E, W]
    urg = compute_fuzzy_urgencies()
    state.extend(urg)
    return np.array(state, dtype=np.float32)

def get_reward(prev_total_wait, teleport_count, action_idx, urgencies):
    """
    Reward = reduction in total waiting (prev_total - curr_total)
           + urgency_bonus * urgency_of_chosen_action
           + tier_bonus (optional) - teleport_penalty
    """
    curr_total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
    delta_wait = prev_total_wait - curr_total_wait

    # small coefficient to scale the urgency influence (tune as needed)
    URGENCY_COEF = 1.0

    urgency_bonus = URGENCY_COEF * urgencies[action_idx]

    # Historical tier reward depends on vehicle presence, not service by the selected phase.
    tier_reward = 0.0
    for veh in traci.vehicle.getIDList():
        vtype = traci.vehicle.getTypeID(veh)
        tier_reward += vehicle_tiers.get(vtype, 1) * 0.01  # small scale

    TELEPORT_PENALTY = 50
    reward = delta_wait + urgency_bonus + tier_reward - teleport_count * TELEPORT_PENALTY
    return reward, curr_total_wait

def take_action(action_idx):
    state_str = actions[action_idx]
    traci.trafficlight.setRedYellowGreenState(TLS_ID, state_str)

def choose_action(state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(ACTION_SIZE)
    q_values = model.predict(state[np.newaxis], verbose=0)
    return int(np.argmax(q_values[0]))

def replay():
    if len(REPLAY_MEMORY) < BATCH_SIZE:
        return
    batch = random.sample(REPLAY_MEMORY, BATCH_SIZE)
    states = np.array([b[0] for b in batch])
    actions_idx = np.array([b[1] for b in batch])
    rewards = np.array([b[2] for b in batch])
    next_states = np.array([b[3] for b in batch])
    dones = np.array([b[4] for b in batch])

    target = model.predict(states, verbose=0)
    target_next = target_model.predict(next_states, verbose=0)

    for i in range(BATCH_SIZE):
        if dones[i]:
            target[i][actions_idx[i]] = rewards[i]
        else:
            target[i][actions_idx[i]] = rewards[i] + GAMMA * np.max(target_next[i])

    model.fit(states, target, epochs=1, verbose=0)

def update_target():
    target_model.set_weights(model.get_weights())

def save_dqn(filename=OUTPUT / "hybrid_weights.pkl"):
    with open(filename, "wb") as f:
        pickle.dump(model.get_weights(), f)
    print(f"DQN model weights saved to {filename}")


# MAIN TRAINING LOOP
def run(sim_steps=5000):
    global vehicle_counter, EPSILON
    # Start with fresh weights; historical checkpoints are not included.

    traci.start([sumo_binary, "-c", config_file])

    step = 0
    phase_timer = 0
    current_phase = 0
    prev_total_wait = 0

    waiting_history_total = []
    waiting_history_by_type = {vtype: [] for vtype in vehicle_types}
    active_counts_by_type = {vtype: [] for vtype in vehicle_types}
    phase_history = []
    reward_history = []
    urg_history = []

    while step < sim_steps:
        traci.simulationStep()

        # ------- VEHICLE GENERATION (tiered frequency) -------
        if step % 3 == 0:
            incoming = random.choice(["north", "south", "east", "west"])
            # sample vehicle type with weights (ambulance least frequent)
            weights = [vehicle_freq_weights[vt] for vt in vehicle_types]
            vtype = random.choices(vehicle_types, weights=weights, k=1)[0]
            route = random.choice(routes_dict[incoming])
            veh_id = f"veh{vehicle_counter}"
            if veh_id not in traci.vehicle.getIDList():
                try:
                    traci.vehicle.add(veh_id, routeID=route, typeID=vtype)
                    vehicle_counter += 1
                except Exception:
                    pass

        # ------- TELEPORTATION COUNT (penalty) -------
        teleport_count = 0
        for veh in traci.vehicle.getIDList():
            # traci.vehicle.getWaitingTime(veh) gives per-vehicle waiting time (seconds)
            if traci.vehicle.getWaitingTime(veh) > 1000:
                teleport_count += 1

        # compute fuzzy urgencies at this step (for state & reward)
        urgencies = compute_fuzzy_urgencies()
        urg_history.append(urgencies)

        # ------- RL ACTION (respect min green) -------
        reward = 0.0
        if phase_timer >= MIN_GREEN:
            state = get_state()
            action_idx = choose_action(state, EPSILON)

            # perform the chosen action
            take_action(action_idx)

            # compute reward using previous total wait and urgency for the chosen action
            reward, prev_total_wait = get_reward(prev_total_wait, teleport_count, action_idx, urgencies)

            # Historical same-step next-state observation (not a delayed transition).
            next_state = get_state()
            done = False

            REPLAY_MEMORY.append((state, action_idx, reward, next_state, done))
            replay()
            update_target()

            current_phase = action_idx
            phase_timer = 0
        else:
            # no action taken this step (we still want reward=0 for bookkeeping)
            reward = 0.0

        phase_timer += 1

        # ------- LOGGING / METRICS -------
        total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
        waiting_history_total.append(total_wait)
        reward_history.append(reward)
        phase_history.append(current_phase)

        # collect waiting per vehicle type (total & counts)
        type_wait = {vt: 0.0 for vt in vehicle_types}
        type_cnt = {vt: 0 for vt in vehicle_types}
        for veh in traci.vehicle.getIDList():
            vtype = traci.vehicle.getTypeID(veh)
            wt = traci.vehicle.getWaitingTime(veh)
            if vtype in type_wait:
                type_wait[vtype] += wt
                type_cnt[vtype] += 1
        for vt in vehicle_types:
            avg_wait = type_wait[vt] / (type_cnt[vt] + 1e-6)  # avoid divide by zero
            waiting_history_by_type[vt].append(avg_wait)
            active_counts_by_type[vt].append(type_cnt[vt])

        # epsilon decay
        if EPSILON > EPSILON_MIN:
            EPSILON *= EPSILON_DECAY

        if step % 100 == 0:
            print(f"Step {step}, Active Vehicles={len(traci.vehicle.getIDList())}, TotalWait={total_wait:.2f}, Eps={EPSILON:.3f}")

        step += 1

    # end main loop
    traci.close()

    # Export measurements from this run; these are not the saved 2025 results.
    with (OUTPUT / "hybrid_trace.csv").open("w", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(["step", "lane_wait_sum"] + [
            f"{vt}_mean_wait" for vt in vehicle_types
        ])
        for index, value in enumerate(waiting_history_total):
            writer.writerow([index, value] + [waiting_history_by_type[vt][index] for vt in vehicle_types])

    # save model
    save_dqn()

    # ------------------- PLOTS -------------------
    steps = range(len(waiting_history_total))

    total_wait_avg = np.mean(waiting_history_total)  
    print(f"Average Total Waiting Time (all vehicles): {total_wait_avg:.2f} seconds")
    for vt in ["ambulance", "truck", "bus"]:
        vt_avg = np.mean(waiting_history_by_type[vt])
        print(f"Average Waiting Time ({vt}): {vt_avg:.2f} seconds")

    plt.figure(figsize=(15,5))
    plt.plot(steps, waiting_history_total, color='blue')
    plt.xlabel("Simulation step", fontsize=22)
    plt.ylabel("Total waiting time (Seconds)", fontsize=18)
    plt.title("Reinforcement Learning and Fuzzy Logic", fontsize=18)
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

    plt.figure(figsize=(15,5))
    for vt in ["ambulance", "truck", "bus"]:
        plt.plot(waiting_history_by_type[vt], label=f"{vt} Waiting Time", color=color_map[vt])
    plt.xlabel("Simulation step", fontsize=22)
    plt.ylabel("Waiting time (Seconds)", fontsize=18)
    plt.title("Reinforcement Learning and Fuzzy Logic (Vehicle type)", fontsize=18)
    plt.legend()
    plt.xticks(fontsize=14) 
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(12,5))
    urg_array = np.array(urg_history)  # shape (steps,4)
    if urg_array.size:
        plt.plot(steps, urg_array[:,0], label="urg_North")
        plt.plot(steps, urg_array[:,1], label="urg_South")
        plt.plot(steps, urg_array[:,2], label="urg_East")
        plt.plot(steps, urg_array[:,3], label="urg_West")
        plt.xlabel("Simulation step")
        plt.ylabel("Fuzzy urgency")
        plt.title("Fuzzy urgency per direction")
        plt.legend()
        plt.xticks(fontsize=14) 
        plt.yticks(fontsize=14)
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    run(sim_steps=int(os.environ.get("HYFURE_STEPS", "5000")))
