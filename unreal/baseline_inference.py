import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ackermann_unreal_env import AckermannUnrealEnv

def compute_apf_action(obs, info, max_depth=20.0):
    """
    Computes [velocity, steering] using an Artificial Potential Field.
    Extracts the center row of the depth image to simulate a laser scan.
    """
    goal_x, goal_y = info["goal_relative"][0]
    
    # Attractive Force
    K_att = 1.0
    F_x = K_att * goal_x
    F_y = K_att * goal_y

    # Repulsive Force
    K_rep = 3.0
    D_obs = 6.0 # meters
    
    depth_img = obs["depth"][0]
    scan = depth_img[112, :, 0]
    
    # Calculate angular distribution of the scan (-45 deg right to +45 deg left)
    # The image X-axis usually maps left (+angle) to right (-angle)
    angles = np.linspace(np.pi/4, -np.pi/4, len(scan))

    for d_norm, theta in zip(scan, angles):
        d = d_norm * max_depth
        if 0.1 < d < D_obs:
            rep_mag = K_rep * (1.0/d - 1.0/D_obs) * (1.0/(d**2))
            
            F_x -= rep_mag * np.cos(theta)
            F_y -= rep_mag * np.sin(theta)

    desired_angle = np.arctan2(F_y, F_x)
    
    steering = desired_angle / (np.pi / 4.0)
    steering = np.clip(steering, -1.0, 1.0)
    
    v = 1.0 - 0.5 * abs(steering)
    v = np.clip(v, 0.2, 1.0)

    return np.array([[v, steering]], dtype=np.float32)


def main():
    NUM_TRIALS = 16
    RECORD_TRIALS = 4
    
    print(f"Initializing Environment for {NUM_TRIALS} baseline trials...")
    env = AckermannUnrealEnv(num_agents=1)
    os.makedirs("apf_videos", exist_ok=True)
    
    results = []
    steps_list = []
    efficiencies = []
    
    all_trajectories = []
    all_obstacles = []

    for trial in range(NUM_TRIALS):
        obs, info = env.reset()
        
        start_goal_abs = env.unwrapped.abs_goals[0].copy()
        ideal_dist = np.hypot(start_goal_abs[0], start_goal_abs[1])
        
        theta_G = np.arctan2(start_goal_abs[1], start_goal_abs[0])
        cos_tg, sin_tg = np.cos(-theta_G), np.sin(-theta_G)
        
        xs, ys = [0.0], [0.0]
        trial_obstacles = []
        frames = []
        
        done = False
        steps = 0
        actual_dist = 0.0

        while not done and steps < 150:
            # Video Recording
            if trial < RECORD_TRIALS:
                rgb_img = (obs["rgb"][0] * 255).astype(np.uint8)
                depth_img = (obs["depth"][0] * 255).astype(np.uint8)
                
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
                depth_img_3c = np.repeat(depth_img, 3, axis=-1)
                
                # Draw a red line on the depth image to show the 1D scan line
                cv2.line(depth_img_3c, (0, 112), (223, 112), (0, 0, 255), 1)
                
                combined = np.concatenate((rgb_img, depth_img_3c), axis=1)
                frames.append(combined)

            action = compute_apf_action(obs, info)
            
            if steps % 2 == 0:
                scan = obs["depth"][0][112, :, 0]
                angles = np.linspace(np.pi/4, -np.pi/4, len(scan))
                car_pos = info["car_position_m"][0]
                car_yaw = info["car_orientation_rad"][0]
                
                for i in range(0, len(scan), 4):
                    d = scan[i] * 20.0
                    if d < 10.0:
                        ox_rel = d * np.cos(angles[i])
                        oy_rel = d * np.sin(angles[i])
                        
                        ox = car_pos[0] + ox_rel * np.cos(car_yaw) - oy_rel * np.sin(car_yaw)
                        oy = car_pos[1] + ox_rel * np.sin(car_yaw) + oy_rel * np.cos(car_yaw)
                        
                        ox_aligned = ox * cos_tg - oy * sin_tg
                        oy_aligned = ox * sin_tg + oy * cos_tg
                        trial_obstacles.append((ox_aligned, oy_aligned))
                        
            obs, rewards, terminated, truncated, info = env.step(action)
            steps += 1
            
            car_pos = info["car_position_m"][0]
            actual_dist += np.hypot(car_pos[0] - xs[-1], car_pos[1] - ys[-1])
            xs.append(car_pos[0])
            ys.append(car_pos[1])
            
            done = terminated[0] or truncated[0]

        dist_to_goal = info["distance_to_goal"][0]
        ue_hit = info["ue_hit"][0]
        
        if dist_to_goal < 2.01:
            status = "Success"
        elif ue_hit or terminated[0]:
            status = "Collision"
        else:
            status = "Timeout"
            
        results.append(status)
        steps_list.append(steps)
        
        efficiency = actual_dist / ideal_dist if status == "Success" else 0.0
        if status == "Success":
            efficiencies.append(efficiency)
            
        print(f"Trial {trial+1:2d} | Status: {status:9s} | Steps: {steps:3d} | Efficiency: {efficiency:.2f}")

        if trial < RECORD_TRIALS:
            vid_path = f"apf_videos/baseline_trial_{trial}.mp4"
            out = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (448, 224))
            for f in frames: out.write(f)
            out.release()

        aligned_xs, aligned_ys = [], []
        for x, y in zip(xs, ys):
            aligned_xs.append(x * cos_tg - y * sin_tg)
            aligned_ys.append(x * sin_tg + y * cos_tg)
            
        all_trajectories.append((aligned_xs, aligned_ys, ideal_dist, status))
        all_obstacles.extend(trial_obstacles)

    successes = results.count("Success")
    collisions = results.count("Collision")
    timeouts = results.count("Timeout")
    
    avg_steps = np.mean([s for r, s in zip(results, steps_list) if r == "Success"]) if successes > 0 else 0
    avg_eff = np.mean(efficiencies) if efficiencies else 0.0

    print("\n" + "="*50)
    print(" APF BASELINE RESULTS (16 Trials)")
    print("="*50)
    print(f" Successes : {successes}/16")
    print(f" Collisions: {collisions}/16")
    print(f" Timeouts  : {timeouts}/16")
    print("-" * 50)
    print(f" Avg Steps to Goal (Success only): {avg_steps:.1f}")
    print(f" Path Efficiency   (Success only): {avg_eff:.3f}x ideal length")
    print("="*50)

    plt.figure(figsize=(12, 8))
    
    if all_obstacles:
        oxs, oys = zip(*all_obstacles)
        plt.scatter(oxs, oys, s=1, c='gray', alpha=0.15, label='Detected Geometry')
 
    for aligned_xs, aligned_ys, goal_dist, status in all_trajectories:
        color = 'mediumseagreen' if status == "Success" else ('crimson' if status == "Collision" else 'orange')
        plt.plot(aligned_xs, aligned_ys, c=color, alpha=0.7, linewidth=2)
        
        if status == "Collision":
            plt.scatter([aligned_xs[-1]], [aligned_ys[-1]], c='red', marker='x', s=100, zorder=7)
            
    plt.scatter([goal_dist], [0], c='gold', marker='*', s=200, edgecolors='black', zorder=5)
    plt.scatter([0], [0], c='dodgerblue', marker='s', s=120, edgecolors='black', zorder=6, label='Start')
    
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color='mediumseagreen', lw=3),
        Line2D([0], [0], color='crimson', lw=3),
        Line2D([0], [0], color='orange', lw=3),
        Line2D([0], [0], marker='x', color='w', markeredgecolor='red', markersize=10, markeredgewidth=2),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gold', markeredgecolor='black', markersize=15),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='dodgerblue', markeredgecolor='black', markersize=10)
    ]
    plt.legend(custom_lines, ['Successful Path', 'Collision Path', 'Timeout', 'Crash Location', 'Goal Position', 'Robot Start'])
    
    plt.title("APF Baseline Trajectories (Normalized to +X Axis)", fontsize=14)
    plt.xlabel("X (meters) - Forward Progress", fontsize=12)
    plt.ylabel("Y (meters) - Lateral Drift", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal') 
    plt.tight_layout()
    
    plt.savefig("apf_baseline_trajectories.png", dpi=300)
    print("Saved trajectory plot to 'apf_baseline_trajectories.png'")
    
if __name__ == "__main__":
    main()