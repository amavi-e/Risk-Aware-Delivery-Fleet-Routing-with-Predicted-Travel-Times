"""Central configuration for the whole pipeline (one place to change settings)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAXI_SAMPLE = os.path.join(DATA_DIR, "nyc_taxi_sample.csv")

# Study area: Manhattan bounding box (lat/lon)
LAT_MIN, LAT_MAX = 40.700, 40.880
LON_MIN, LON_MAX = -74.020, -73.905

# ---------------- ML travel-time model (Module 2) ----------------
QUANTILES = (0.1, 0.5, 0.9)
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, verbose=-1)

# ---------------- Delivery instance (Module 3) ----------------
N_CUSTOMERS = 50
N_VEHICLES = 5
VEHICLE_CAPACITY = 50          # parcel units per van
DEPOT = (40.7465, -74.0014)    # Chelsea, west Manhattan (micro-depot)
SHIFT_START = 8 * 60           # 08:00, minutes after midnight
SHIFT_END = 18 * 60            # 18:00 latest return
WEEKDAY = 1                    # Tuesday (0 = Monday)
FIRST_HOUR, LAST_HOUR = 6, 22  # hours covered by the time-dependent matrices

# ---------------- Cost model (fitness, Module 5) ----------------
COST_PER_MIN = 0.40      # GBP per van-minute (driver + vehicle)
COST_PER_VAN = 40.0      # GBP fixed cost for each van that leaves the depot
LATE_PER_MIN = 1.00      # GBP per minute a customer is served after its window
OVERTIME_PER_MIN = 2.00  # GBP per minute a van returns after SHIFT_END
CAPACITY_PENALTY = 1000.0  # GBP per unit of overload (hard constraint)
CVAR_ALPHA = 0.90        # tail level for Conditional Value at Risk
RISK_WEIGHT = 0.5        # lambda: 0 = risk-neutral, 1 = worst-case tail only

# ---------------- Scenario generation (Module 4) ----------------
N_TRAIN_SCENARIOS = 30   # scenarios the GA optimises on
N_TEST_SCENARIOS = 500   # fresh scenarios for out-of-sample evaluation

# ---------------- GA (Module 6) ----------------
GA_PARAMS = dict(pop_size=150, generations=700, cx_prob=0.9, mut_prob=0.4,
                 tournament=3, elite=4)
