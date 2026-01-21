import cvxpy as cp
import numpy as np
import time
from better.obstacle import Obstacle
import matplotlib.pyplot as plt
from cidgikc.utils import forward_kinematics
from utils import sub_theta_and_length, arc_samples


class Solver:
    def __init__(self, k, d, L, goal_theta, obstacles=None):
        self.n = 1
        self.d = d
        self.k = k
        self.L = L
        self.width = 0.05
        self.obstacles: list[Obstacle] = obstacles if obstacles is not None else [
        ]

        self.num_points = 2*k - 1
        self.omega_cols = 3 * d          # three omega blocks (c, b, e)
        self.center_cols = 1
        self.tail_cols = d
        self.m = self.num_points + self.omega_cols + self.center_cols + self.tail_cols

        # Indices
        self.points_start = 0
        self.omega_c_start = self.num_points
        self.omega_b_start = self.num_points + d
        self.omega_e_start = self.num_points + 2*d
        self.center_idx = self.num_points + self.omega_cols

        self.base = np.zeros(self.d)
        self.baseprime = np.zeros(self.d)
        self.baseprime[2] = -1.0  # negative z-axis
        self.goal_theta = goal_theta

        self.w_goal, self.wprime_goal, self.wpprime_goal, _, _ = forward_kinematics(
            [goal_theta], [0], [L], 1, d, 1.0
        )

        self.Z = self.get_Z_guess()
        self.Z_result = None

    def q_idx(self, i):
        return 2*i

    def p_idx(self, i):
        return 2*i + 1

    def add_obstacle(self, obstacle: Obstacle):
        self.obstacles.append(obstacle)

    def _get_init_points(self):
        """Initialize points along a straight line from base to goal position"""
        pts = np.zeros((self.d, self.num_points))
        direction = self.w_goal.reshape(-1) - self.base
        for i in range(self.num_points):
            t = (i + 1) / (2*self.k)
            pts[:, i] = self.base + t * direction
        return pts

    def _omega_eye(self):
        return np.eye(self.d) * (1.0 / (2*self.k))

    def get_Z_guess(self):
        pts = self._get_init_points()
        Om_c = self._omega_eye()
        Om_b = self._omega_eye()
        Om_e = self._omega_eye()
        u0 = np.zeros((self.d, 1))
        X = np.hstack((pts, Om_c, Om_b, Om_e, u0, np.eye(self.d)))
        Z_guess = X.T @ X
        Z = cp.Variable((self.m, self.m), PSD=True)
        Z.value = Z_guess  # np.eye(self.m) #Z_guess
        # A = np.random.randn(self.m, self.m)
        # Z_rand = A @ A.T
        # Z.value = (Z_rand / np.trace(Z_rand)) * self.m
        return Z

    def _omega_block_constraints(self, constraints, block_start):
        d, Z = self.d, self.Z

        # contrains off diagonal 0's
        for r in range(d):
            for c in range(d):
                if r != c:
                    constraints.append(
                        Z[block_start + r, block_start + c] == 0)

        # omegas in a block are equal
        ref_omega = Z[block_start, block_start]
        constraints.append(ref_omega >= 0)
        for j in range(1, d):
            constraints.append(
                ref_omega == Z[block_start + j, block_start + j])

        for j in range(d):
            constraints.append(Z[block_start + j, -d + j]
                               == Z[block_start, -d])
        for j in range(d):
            for t in range(d):
                if j != t:
                    constraints.append(Z[block_start + j, -d + t] == 0)

    def get_constraints(self):
        Z, d, k = self.Z, self.d, self.k
        constraints = []

        # Identity block
        constraints.append(Z[-d:, -d:] == np.eye(d))

        # Omega blocks
        self._omega_block_constraints(constraints, self.omega_c_start)
        self._omega_block_constraints(constraints, self.omega_b_start)
        self._omega_block_constraints(constraints, self.omega_e_start)

        # Base & tip anchors
        q0 = self.q_idx(0)
        qL = self.q_idx(k - 1)
        constraints += [
            Z[q0, -d:] == self.base + Z[self.omega_b_start, -d] *
            (self.base - self.baseprime)
        ]
        # constraints += [
        #     Z[qL, -d:] == self.w_goal + Z[self.omega_e_start, -d] * (self.w_goal - self.wprime_goal)
        # ]

        # triangle isosceles relations
        if k == 1:
            q0 = self.q_idx(0)
            constraints += [
                self.base @ self.base - 2 * (self.base @ Z[-d:, q0])
                == self.w_goal @ self.w_goal - 2 * (self.w_goal @ Z[-d:, q0])
            ]
        else:
            q0 = self.q_idx(0)
            p0 = self.p_idx(0)
            constraints += [
                self.base @ self.base - 2 * (self.base @ Z[-d:, q0])
                == Z[p0, p0] - 2 * Z[p0, q0]
            ]
            for i in range(1, k - 1):
                qi = self.q_idx(i)
                pL = self.p_idx(i - 1)
                pR = self.p_idx(i)
                constraints += [Z[pL, pL] - 2 * Z[pL, qi]
                                == Z[pR, pR] - 2 * Z[pR, qi]]

            qL = self.q_idx(k - 1)
            pk2 = self.p_idx(k - 2)
            constraints += [
                Z[pk2, pk2] - 2 * Z[pk2, qL]
                == self.w_goal @ self.w_goal - 2 * (self.w_goal @ Z[-d:, qL])
            ]

        # qi+1 = pi + w * (pi-qi)
        om = self.omega_c_start
        for i in range(k - 1):
            qi = self.q_idx(i)
            pi = self.p_idx(i)
            qi_next = self.q_idx(i + 1)
            constraints += [
                Z[qi_next, -d:] == Z[pi, -d:] +
                (Z[pi, om:om + d] - Z[qi, om:om + d])
            ]

        # constant curvature
        u = self.center_idx

        # q's
        q0 = self.q_idx(0)
        ref = q0
        for i in range(1, k):
            qi = self.q_idx(i)
            constraints += [Z[ref, ref] - 2 *
                            Z[ref, u] == Z[qi, qi] - 2 * Z[qi, u]]

        # p's
        if k > 1:
            ref = self.p_idx(0)
            for i in range(1, k - 1):
                pi = self.p_idx(i)
                constraints += [Z[ref, ref] - 2 *
                                Z[ref, u] == Z[pi, pi] - 2 * Z[pi, u]]

            # put base and ee on same sphere as ref
            constraints += [
                (self.base @ self.base) - 2*(self.base @
                                             Z[-d:, u]) == Z[ref, ref] - 2*Z[ref, u]
            ]
            constraints += [
                (self.w_goal @ self.w_goal) - 2 *
                (self.w_goal @ Z[-d:, u]) == Z[ref, ref] - 2*Z[ref, u]
            ]

        # equal central chord dot products -> equal subtended angles
        if k > 1:
            def central_dot(a, b):
                return Z[a, b] - Z[a, u] - Z[b, u] + Z[u, u]

            pairs = [(i, i+1) for i in range(self.num_points - 1)]
            ref_a, ref_b = pairs[0]
            ref_val = central_dot(ref_a, ref_b)
            for (a, b) in pairs[1:]:
                constraints.append(central_dot(a, b) == ref_val)

        # if self.ee_spec >= 1:
            constraints += [
                Z[-d:, qL] == self.w_goal.reshape(-1) +
                Z[self.omega_e_start, -d] *
                (self.w_goal.reshape(-1) - self.wprime_goal.reshape(-1))
            ]

        # if self.ee_spec == 2:
        #     goal = self.w_goal.reshape(-1)
        #     wpprime = self.wpprime_goal.reshape(-1)
        #     constraints += [
        #         goal @ goal - goal @ Z[-d:, qL] - goal @ wpprime + wpprime @ Z[-d:, qL] == 0
        #     ]

        # obstacle avoidance
        if self.obstacles:
            for obs in self.obstacles:
                for i in range(k):
                    qi = self.q_idx(i)
                    constraints.append(
                        obs.center @ obs.center
                        - 2 * (obs.center @ Z[-d:, qi])
                        + Z[qi, qi] >= (obs.radius + self.width)**2
                    )
                for i in range(k - 1):
                    pi = self.p_idx(i)
                    constraints.append(
                        obs.center @ obs.center
                        - 2 * (obs.center @ Z[-d:, pi])
                        + Z[pi, pi] >= (obs.radius + self.width)**2
                    )

        return constraints

    # ---------- solver ----------
    def solve(self, kmax=100, eigen_tol=1e-9):
        constraints = self.get_constraints()
        C_param = cp.Parameter((self.m, self.m), value=np.eye(self.m))
        objective = cp.Minimize(cp.trace(C_param @ self.Z))
        prob = cp.Problem(objective, constraints)
        eigvals, eigvecs = np.linalg.eigh(self.Z.value)
        U = np.flip(eigvecs, 1)[:, self.d:]
        C_param.value = U @ U.T

        times = []
        for k in range(kmax):
            start = time.time()
            prob.solve(solver='MOSEK')
            eigvals, eigvecs = np.linalg.eigh(self.Z.value)
            eigvals_sorted = np.flip(eigvals)
            eigvecs_sorted = np.flip(eigvecs, 1)
            if eigvals_sorted[self.d] < eigen_tol:
                end = time.time()
                times.append(end - start)
                break
            U = eigvecs_sorted[:, self.d:]
            C_param.value = U @ U.T

        self.Z_result = self.Z.value
        print(f"Solved in {k+1} iterations | Total time: {np.sum(times):.4f}s")
        print(
            f"Top eigenvalues: {', '.join([f'{e:.6f}' for e in eigvals_sorted[:self.d+3]])}")
        return self.Z.value, times
