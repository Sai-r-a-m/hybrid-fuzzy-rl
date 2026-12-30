"""Historical DQN controller without fuzzy urgency (2025).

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
vehicle_types = ["car", "truck", "bike", "bus", "ambulance"]
vehicle_freq = {
    "car": 1.0,
    "truck": 0.8,
    "bike": 1.0,
    "bus": 0.3,
    "ambulance": 0.1
}

routes_dict = {
    "north": ["N_left", "N_straight", "N_right"],
    "south": ["S_left", "S_straight", "S_right"],
    "east":  ["E_left", "E_straight", "E_right"],
    "west":  ["W_left", "W_straight", "W_right"]
}

lanes = ["N_C_0", "S_C_0", "E_C_0", "W_C_0", "C_N_0", "C_S_0", "C_E_0", "C_W_0"]
vehicle_counter = 0

# DQN PARAMETERS
STATE_SIZE = len(lanes) * 2
ACTION_SIZE = 4
MIN_GREEN = 10

GAMMA = 0.95
LEARNING_RATE = 0.001
MEMORY_SIZE = 50000
BATCH_SIZE = 64
EPSILON = 1.0
EPSILON_DECAY = 0.99995
EPSILON_MIN = 0.05

REPLAY_MEMORY = deque(maxlen=MEMORY_SIZE)

actions = [
    "GGGGggrrrrrrrrrrrrrrrrrr",  # North
    "rrrrrrGGGGggrrrrrrrrrrrr",  # East
    "rrrrrrrrrrrrGGGGggrrrrrr",  # South
    "rrrrrrrrrrrrrrrrrrGGGGgg",  # West
]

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

# HELPER FUNCTIONS
def get_state():
    state = []
    for lane in lanes:
        count = traci.lane.getLastStepVehicleNumber(lane)
        wait = traci.lane.getWaitingTime(lane)
        state.append(count)
        state.append(wait)
    return np.array(state)

def get_reward(prev_total_wait, teleport_count):
    curr_total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
    delta_wait = prev_total_wait - curr_total_wait
    reward = delta_wait - teleport_count * 50
    return reward, curr_total_wait

def take_action(action_idx):
    state_str = actions[action_idx]
    traci.trafficlight.setRedYellowGreenState(TLS_ID, state_str)

def choose_action(state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(ACTION_SIZE)
    q_values = model.predict(state[np.newaxis], verbose=0)
    return np.argmax(q_values[0])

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

def save_dqn(filename=OUTPUT / "dqn_weights.pkl"):
    with open(filename, "wb") as f:
        pickle.dump(model.get_weights(), f)
    print(f"DQN model weights saved to {filename}")


# MAIN LOOP
def run(sim_steps=5000):
    global vehicle_counter, EPSILON
    traci.start([sumo_binary, "-c", config_file])

    step = 0
    phase_timer = 0
    current_phase = 0
    prev_total_wait = 0

    waiting_history_total = []
    waiting_history_types = {vt: [] for vt in vehicle_types}
    phase_history = []
    reward_history = []

    while step < sim_steps:
        traci.simulationStep()

        # Vehicle generation with tiered frequency
        if step % 3 == 0:
            incoming = random.choice(["north", "south", "east", "west"])
            vtype = random.choices(vehicle_types, weights=[vehicle_freq[vt] for vt in vehicle_types])[0]
            route = random.choice(routes_dict[incoming])
            veh_id = f"veh{vehicle_counter}"
            if veh_id not in traci.vehicle.getIDList():
                try:
                    traci.vehicle.add(veh_id, routeID=route, typeID=vtype)
                    vehicle_counter += 1
                except:
                    pass

        # Count teleported vehicles
        teleport_count = 0
        for veh in traci.vehicle.getIDList():
            if traci.vehicle.getWaitingTime(veh) > 1000:
                teleport_count += 1

        # RL action
        reward = 0
        if phase_timer >= MIN_GREEN:
            state = get_state()
            action_idx = choose_action(state, EPSILON)
            take_action(action_idx)

            reward, prev_total_wait = get_reward(prev_total_wait, teleport_count)
            next_state = get_state()
            done = False

            REPLAY_MEMORY.append((state, action_idx, reward, next_state, done))
            replay()
            update_target()

            current_phase = action_idx
            phase_timer = 0

        phase_timer += 1

        # Logging
        total_wait = sum(traci.lane.getWaitingTime(lane) for lane in lanes)
        waiting_history_total.append(total_wait)
        reward_history.append(reward)
        phase_history.append(current_phase)

        # Waiting time per vehicle type
        type_wait = {vt: 0 for vt in vehicle_types}
        for veh in traci.vehicle.getIDList():
            vt = traci.vehicle.getTypeID(veh)
            if vt in type_wait:
                type_wait[vt] += traci.vehicle.getWaitingTime(veh)
        for vt in vehicle_types:
            waiting_history_types[vt].append(type_wait[vt])

        if EPSILON > EPSILON_MIN:
            EPSILON *= EPSILON_DECAY

        if step % 100 == 0:
            print(f"Step {step}, Active Vehicles: {len(traci.vehicle.getIDList())}, Total Wait: {total_wait:.2f}, Epsilon: {EPSILON:.3f}")

        step += 1

    traci.close()

    # Export measurements from this run; these are not the saved 2025 results.
    with (OUTPUT / "dqn_trace.csv").open("w", newline="") as trace:
        writer = csv.writer(trace)
        writer.writerow(["step", "lane_wait_sum"] + [
            f"{vt}_total_wait" for vt in vehicle_types
        ])
        for index, value in enumerate(waiting_history_total):
            writer.writerow([index, value] + [waiting_history_types[vt][index] for vt in vehicle_types])
    save_dqn()
    total_wait_avg = np.mean(waiting_history_total)  
    print(f"Average Total Waiting Time (all vehicles): {total_wait_avg:.2f} seconds")
    for vt in ["ambulance", "truck", "bus"]:
        vt_avg = np.mean(waiting_history_types[vt])
        print(f"Average Waiting Time ({vt}): {vt_avg:.2f} seconds")
    # ------------------- GRAPHS -------------------
    # Total waiting time
    plt.figure(figsize=(15,5))
    plt.plot(waiting_history_total, color='blue', label='Lane waiting time sum')
    plt.title("Reinforcement Learning - No Priority", fontsize=22)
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
    # Waiting time per vehicle type
    plt.figure(figsize=(15,5))
    for vt in ["ambulance", "truck", "bus"]:  # only these
        plt.plot(waiting_history_types[vt], label=f"{vt} Waiting Time", color=color_map[vt])
    plt.title("Reinforcement Learning - No Priority (Vehicle Type)", fontsize=22)  # Title bigger
    plt.xlabel("Simulation Step", fontsize=18)  # X-axis label bigger
    plt.ylabel("Waiting Time (Seconds)", fontsize=18)
    plt.xticks(fontsize=14) 
    plt.yticks(fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run(sim_steps=int(os.environ.get("HYFURE_STEPS", "5000")))
