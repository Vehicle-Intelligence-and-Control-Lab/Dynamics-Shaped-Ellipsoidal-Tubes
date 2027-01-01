# tube and controller
K_TRANSIENT = 11        # K', the steps that carry their own tube
HORIZON = 8             # H, prediction horizon
MERGE_BUDGET = 10       # m, components kept by the reduction
TAU = 0.35              # smoothing, as a fraction of the spread of the step
SHAPE_WEIGHT = 1e-3     # eps, weight of the unconstrained directions in the shape design
ETA = 0.05              # risk
ALPHA = 0.05            # confidence parameter
MEMBERS = 3             # M, the ellipsoid, union and constraint-shaped members
HOLD = 10               # N_h, samples a gust is held (1 s at 0.1 s)

# samples
N_CALIBRATION = 4000    # calibration trajectories
N_HELD_OUT = 20000      # held-out trajectories
N_SCALE, SCALE_STEPS = 8000, 240        # sample that sets the scale of each coordinate
N_REALIZATIONS = 400    # realizations of the closed loop
N_VIOLATION = 20000     # realizations behind the reported violations
N_DRAWS = 30            # calibration draws of Table 3
N_HELD_OUT_DRAWS = 100000               # held-out trajectories of each draw
N_REFERENCE, REFERENCE_BATCHES = 200000, 10     # trajectories of the simulated disturbance limit

# seeds
SEED_SAMPLES = 0        # scale, calibration, held-out
SEED_FIT = 0            # initial values of the mixture fit
SEED_REALIZATIONS = 11  # realizations of the closed loop
SEED_DRAWS = 73000      # first of the N_DRAWS consecutive seeds
SEED_REFERENCE = 910000 # first of the REFERENCE_BATCHES consecutive seeds

# mixture reduction
WEIGHT_DELETED = 1e-8   # minimum component weight
VARIANCE_FLOOR = 1e-24  # minimum variance in the smoothing

# solver and tolerances
OSQP_EPS = 1e-8         # absolute and relative tolerance
OSQP_MAX_ITER = 20000
TOL = 1e-7              # set membership and feasibility
WIDEN = 1e-8            # widening of a constraint set without interior
RESIDUAL = 1e-9         # residual of the second solver
RUN_FACTOR = 4          # maximum run length, in multiples of T
