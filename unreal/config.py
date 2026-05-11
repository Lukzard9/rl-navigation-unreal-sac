OBS_DIM = 2  # [goal_x, goal_y]
ACTION_DIM = 2  # [v, omega]
HIDDEN_DIM = 128
GRU_LAYERS = 2

# Asymmetric AC: Actor uses visual (RGB+Depth), Critic uses GPS
RGB_IMAGE_DIM = 128 * 128 * 3  # Flattened RGB: 49152
DEPTH_IMAGE_DIM = 128 * 128 * 1  # Flattened Depth: 16384
VISUAL_DIM = RGB_IMAGE_DIM + DEPTH_IMAGE_DIM  # 65536
GOAL_DIM = 2  # GPS coordinates from Unreal

COLLISION_DISTANCE = 5.0
GOAL_DISTANCE = 2.5

TOTAL_FRAMES = 3_000_000
FRAMES_PER_BATCH = 1000
INIT_RANDOM_FRAMES = 50_000
UPDATES_PER_BATCH = 20
EVAL_INTERVAL = 25_000

BUFFER_SIZE = 20_000
BATCH_SIZE = 2048
SEQ_LEN = 32
BURN_IN_LEN = 10

GAMMA = 0.96
EPS = 0.99  # Soft update
TARGET_ENTROPY = -2.0
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
LR_ALPHA = 1e-4





# ==========================================
# REAL TRAINING HYPERPARAMETERS (VISION + SAC + GRU)
# ==========================================

# --- High-Level Loop ---
TOTAL_FRAMES = 1_500_000    # Standard baseline for vision-based driving tasks
EVAL_INTERVAL = 10_000      # Evaluate every 20k steps to track progress

# --- Data Collection ---
FRAMES_PER_BATCH = 500     # Collect 1000 frames before pausing to train
INIT_RANDOM_FRAMES = 2000   # Let the buffer fill a bit with random exploration first
BUFFER_SIZE = 50_000        # **CRITICAL**: Caps memory at ~13 GB (See explanation below)

# --- Training / Updates ---
BATCH_SIZE = 128            # Number of sequences per gradient step
UPDATES_PER_BATCH = 20       # Update-to-Data (UTD) ratio. 10 is a safe balance for CNNs.

# --- GRU Specific ---
SEQ_LEN = 16                # Unroll length for BPTT. 16 frames = ~1.6 seconds of memory (at dt=0.1)
BURN_IN_LEN = 8             # Steps used to initialize the hidden state before calculating loss

# --- Network Architecture & Learning Rates ---
HIDDEN_DIM = 256            # Size of the GRU and dense layers
LR_ACTOR = 1e-4             # Slightly lower than critic to stabilize CNN feature extraction
LR_CRITIC = 3e-4            # Standard SAC critic learning rate
LR_ALPHA = 3e-4             # Entropy tuning rate
GAMMA = 0.99                # Discount factor
TARGET_ENTROPY = -2.0       # Heuristic is usually -dim(Action Space), which is -2 for Ackermann