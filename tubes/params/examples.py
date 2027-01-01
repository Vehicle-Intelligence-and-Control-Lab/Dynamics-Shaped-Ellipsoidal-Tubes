import numpy as np

from ..systems import lane_keeping, planar

TABLE2 = {
    'Example 1': lambda: planar(),
    'Example 2': lambda: lane_keeping('Example 2', 'Gangneung'),
    'Example 3': lambda: lane_keeping('Example 3', 'Gangneung', (0.9, 0.4, 0.5)),
}
# further settings of Table 3
TABLE3 = {
    'Ex1, soft R': lambda: planar(R=100.0, name='Ex1, soft R'),
    'Ex1, flat Q': lambda: planar(Q=np.diag([10.0, 10.0]), name='Ex1, flat Q'),
    'Ex2, Seoul': lambda: lane_keeping('Ex2, Seoul', 'Seoul'),
    'Ex2, Jeju': lambda: lane_keeping('Ex2, Jeju', 'Jeju'),
    'Ex3, mu_lo=0.3': lambda: lane_keeping('Ex3, mu_lo=0.3', 'Gangneung', (0.9, 0.3, 0.5)),
    'Ex3, mu_lo=0.2': lambda: lane_keeping('Ex3, mu_lo=0.2', 'Gangneung', (0.9, 0.2, 0.5)),
}
