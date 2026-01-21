import numpy as np
from better.obstacle import Obstacle
from better.solver import Solver
from better.recovery import Recovery


robot_solver = Solver(k=3, d=3, L=1.0, goal_theta=np.pi/4)
# robot_solver.add_obstacle(Obstacle(center=np.array([0.5, 0.5, 0.5]), radius=0.1))
robot_solver.solve()

recovery = Recovery(robot_solver)
theta, L, P, Q = recovery.recover_arc_params()
recovery.plot_final_arc(init_L=2.0, init_theta=0.0, show_triangles=True)




#List to do
# - enforce obstacle dimentions
# - length constraints
# - base constraints
# - ee_spec constraints
# - different k for different n
