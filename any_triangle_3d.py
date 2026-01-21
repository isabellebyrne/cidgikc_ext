
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from cidgikc.utils import forward_kinematics
import time


class Obstacle:
    def __init__(self, center: np.ndarray, radius: float):
        self.center = center
        self.radius = radius


class SingleSeg:
    def __init__(self, k, d, L, goal_theta, obstacles=None):
        self.n = 1
        self.d = d
        self.k = k
        self.L = L
        self.width = 0.05
        self.obstacles: list[Obstacle] = obstacles if obstacles is not None else []

        # Layout: [ points (2k-1) | Ωc | Ωb | Ωe | center u (1) | I_d ]
        self.num_points  = 2*k - 1
        self.omega_cols  = 3 * d          # three omega blocks (c, b, e)
        self.center_cols = 1
        self.tail_cols   = d
        self.m = self.num_points + self.omega_cols + self.center_cols + self.tail_cols

        # Indices
        self.points_start    = 0
        self.omega_c_start   = self.num_points
        self.omega_b_start   = self.num_points + d
        self.omega_e_start   = self.num_points + 2*d
        self.center_idx      = self.num_points + self.omega_cols

        self.base      = np.zeros(self.d)                
        self.baseprime = np.zeros(self.d); self.baseprime[2] = -1.0  # negative y-axis
        self.goal_theta = goal_theta

        self.w_goal, self.wprime_goal, self.wpprime_goal, _, _ = forward_kinematics(
            [goal_theta], [0], [L], 1, d, 1.0
        )

        self.Z = self.get_Z_guess()
        self.Z_result = None

    # helpers for indices
    def q_idx(self, i):  # 0 .. k-1
        return 2*i

    def p_idx(self, i):  # 0 .. k-2
        return 2*i + 1

    def add_obstacle(self, obstacle: Obstacle):
        self.obstacles.append(obstacle)

    def remove_obstacle(self, obstacle: Obstacle):
        self.obstacles.remove(obstacle)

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
        
        pts  = self._get_init_points()
        Om_c = self._omega_eye()
        Om_b = self._omega_eye()
        Om_e = self._omega_eye()
        u0   = np.zeros((self.d, 1))
        X    = np.hstack((pts, Om_c, Om_b, Om_e, u0, np.eye(self.d)))
        Z_guess = X.T @ X

        Z = cp.Variable((self.m, self.m), PSD=True)
        Z.value = np.eye(self.m)#Z_guess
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
                    constraints.append(Z[block_start + r, block_start + c] == 0)

        # omegas in a block are equal
        ref_omega = Z[block_start, block_start]
        constraints.append(ref_omega >= 0)
        for j in range(1, d):
            constraints.append(ref_omega == Z[block_start + j, block_start + j])


        for j in range(d):
            constraints.append(Z[block_start + j, -d + j] == Z[block_start, -d])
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
            Z[q0, -d:] == self.base + Z[self.omega_b_start, -d] * (self.base - self.baseprime)
        ]
        constraints += [
            Z[qL, -d:] == self.w_goal + Z[self.omega_e_start, -d] * (self.w_goal - self.wprime_goal)
        ]
        

        #triangle isosceles relations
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
                constraints += [Z[pL, pL] - 2 * Z[pL, qi] == Z[pR, pR] - 2 * Z[pR, qi]]

            qL  = self.q_idx(k - 1)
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
                Z[qi_next, -d:] == Z[pi, -d:] + (Z[pi, om:om + d] - Z[qi, om:om + d])
            ]

        # constant curvature
        u = self.center_idx

        # q's
        q0 = self.q_idx(0)
        ref = q0
        for i in range(1, k):
            qi = self.q_idx(i)
            constraints += [Z[ref, ref] - 2 * Z[ref, u] == Z[qi, qi] - 2 * Z[qi, u]]

        # p's
        if k > 1:
            ref = self.p_idx(0)
            for i in range(1, k - 1):
                pi = self.p_idx(i)
                constraints += [Z[ref, ref] - 2 * Z[ref, u] == Z[pi, pi] - 2 * Z[pi, u]]

            # put base and ee on same sphere as ref
            constraints += [
                (self.base @ self.base) - 2*(self.base @ Z[-d:, u]) == Z[ref, ref] - 2*Z[ref, u]
            ]
            constraints += [
                (self.w_goal @ self.w_goal) - 2*(self.w_goal @ Z[-d:, u]) == Z[ref, ref] - 2*Z[ref, u]
            ]

        # equal central chord dot products → equal subtended angles
        if k > 1:
            def central_dot(a, b):
                return Z[a, b] - Z[a, u] - Z[b, u] + Z[u, u]

            pairs = [(i, i+1) for i in range(self.num_points - 1)]
            ref_a, ref_b = pairs[0]
            ref_val = central_dot(ref_a, ref_b)
            for (a, b) in pairs[1:]:
                constraints.append(central_dot(a, b) == ref_val)
                
        
        # if self.ee_spec >= 1:
        #     constraints += [
        #         Z[-d:, qL] == self.w_goal.reshape(-1) + 
        #         Z[om_e, -d] * (self.w_goal.reshape(-1) - self.wprime_goal.reshape(-1))
        #     ]
        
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
        print(f"Top eigenvalues: {', '.join([f'{e:.6f}' for e in eigvals_sorted[:self.d+3]])}")
        return self.Z.value, times

    # ---------- visualization / recovery ----------

    def _extract_points_from_Z(self):
        if self.Z_result is None:
            raise ValueError("Z_result is None. Please run solve() first.")
        d, k = self.d, self.k
        Z = self.Z_result
        cols = [Z[-d:, i].copy() for i in range(self.num_points)]
        q_list = [cols[self.q_idx(i)].reshape(-1) for i in range(k)]
        p_list = [cols[self.p_idx(i)].reshape(-1) for i in range(k-1)] if k >= 2 else []
        return p_list, q_list

    def _recover_center_radius(self, p_list, q_list):
        d = self.d
        Z = self.Z_result
        u = Z[-d:, self.center_idx].reshape(-1)

        # average radius using base + p's + ee
        pts = [self.base] + p_list + [self.w_goal.reshape(-1)]
        pts = [p.reshape(-1) for p in pts]
        Rs = [np.linalg.norm(p - u) for p in pts]
        R = float(np.mean(Rs))
        return u, R

    def _plane_basis_from_points(self, u, ordered_pts):
        """
        For d==3: build an orthonormal basis (e1, e2) spanning the motion plane
        from the centered point set (ordered_pts - u). For d==2: return standard basis.
        """
        if self.d == 2:
            return np.array([1.0, 0.0]), np.array([0.0, 1.0])
        V = np.asarray(ordered_pts) - u
        # if nearly colinear (k=1), craft a basis from first non-zero vector
        if V.shape[0] == 0 or np.linalg.norm(V, axis=1).max() < 1e-12:
            e1 = np.array([1.0, 0.0, 0.0])
            e2 = np.array([0.0, 1.0, 0.0])
            return e1, e2
        # PCA / SVD: two dominant directions span the plane
        _, _, VT = np.linalg.svd(V, full_matrices=False)
        e1 = VT[0] / np.linalg.norm(VT[0])
        e2 = VT[1] / np.linalg.norm(VT[1])
        return e1, e2

    def _ordered_arc_angles(self, u, ordered_pts):
        """
        Angles of points around center u.
        2D: standard arctan2.
        3D: project onto best-fit plane (e1,e2) through u, then arctan2 in that plane.
        Returns (phi_unwrapped, theta_signed).
        """
        rel = np.asarray(ordered_pts) - u
        if self.d == 2:
            phi = np.arctan2(rel[:, 1], rel[:, 0])
        else:
            e1, e2 = self._plane_basis_from_points(u, ordered_pts)
            x = rel @ e1
            y = rel @ e2
            phi = np.arctan2(y, x)
        phi_unwrapped = np.unwrap(phi)
        theta_signed = float(phi_unwrapped[-1] - phi_unwrapped[0])
        return phi_unwrapped, theta_signed

    def recover_arc_params(self):
        p_list, q_list = self._extract_points_from_Z()
        u, R = self._recover_center_radius(p_list, q_list)

        seq = [self.base.reshape(-1), q_list[0]]
        for i in range(self.k - 1):
            seq.append(p_list[i])
            if i + 1 < self.k:
                seq.append(q_list[i + 1])
        seq.append(self.w_goal.reshape(-1))

        phi_unwrapped, theta_signed = self._ordered_arc_angles(u, seq)
        L_total = abs(theta_signed) * R
        return theta_signed, L_total, p_list, q_list

    def _sample_arc_by_center(self, u, R, phi0, phi1, n=300, basis=None):
        """
        Sample the circular arc.
        2D: returns x, y
        3D: returns x, y, z using the provided (or auto) basis (e1,e2) spanning the arc plane.
        """
        ts = np.linspace(phi0, phi1, n)
        if self.d == 2:
            x = u[0] + R * np.cos(ts)
            y = u[1] + R * np.sin(ts)
            return x, y
        else:
            if basis is None:
                # if no basis provided, infer from three or more points later in plotting
                # here we default to world X-Y plane basis to keep signature stable
                e1 = np.array([1.0, 0.0, 0.0])
                e2 = np.array([0.0, 1.0, 0.0])
            else:
                e1, e2 = basis
            P = np.outer(np.cos(ts), e1) + np.outer(np.sin(ts), e2)   # (n,3)
            P = u + R * P
            return P[:, 0], P[:, 1], P[:, 2]

    def plot_final_arc(self, init_L=2.0, init_theta=0.0, show_triangles=True):
        theta, L, P_list, Q_list = self.recover_arc_params()
        u, R = self._recover_center_radius(P_list, Q_list)

        # Order for plotting
        seq = [self.base.reshape(-1), Q_list[0]]
        for i in range(self.k - 1):
            seq.append(P_list[i])
            if i + 1 < self.k:
                seq.append(Q_list[i + 1])
        seq.append(self.w_goal.reshape(-1))
        phi_unwrapped, _ = self._ordered_arc_angles(u, seq)

        if self.d == 2:
            # Initial straight “arc”

            xi, yi, end_i = arc_samples(init_L, init_theta)
            plt.figure(figsize=(6, 6))
            plt.plot(xi, yi, linewidth=3, color='blue',
                     label=f'Init L={init_L:.2f}, θ={np.degrees(init_theta):.1f}°')
            plt.plot(end_i[0], end_i[1], 'bo', markersize=8, label='Initial Tip')

            # Visualize the circle itself (dashed)
            circle = plt.Circle(u, R, color='orange', fill=False, linestyle='--', linewidth=2)
            plt.gca().add_artist(circle)

            # Anchors
            plt.plot(self.w_goal[0], self.w_goal[1], 'ro', markersize=9, label='Goal')
            plt.plot(self.base[0], self.base[1], 'ko', markersize=7, label='Base p0')

            # Obstacles (2D discs)
            if self.obstacles:
                ax = plt.gca()
                for obs in self.obstacles:
                    ax.add_artist(plt.Circle(obs.center, obs.radius, color='r', alpha=0.35))

            # Triangles
            if show_triangles:
                if self.k == 1:
                    a = self.base
                    b = Q_list[0]
                    c = self.w_goal.reshape(-1)
                    plt.plot([a[0], b[0]], [a[1], b[1]], 'b-')
                    plt.plot([b[0], c[0]], [b[1], c[1]], 'm-')
                    plt.plot(b[0], b[1], 'co', markersize=7)
                else:
                    for i in range(self.k - 1):
                        a = self.base if i == 0 else P_list[i - 1]
                        b = Q_list[i]
                        c = P_list[i]
                        plt.plot([a[0], b[0]], [a[1], b[1]], 'b-')
                        plt.plot([b[0], c[0]], [b[1], c[1]], 'g-')
                        plt.plot(c[0], c[1], 'go', markersize=7)
                        plt.plot(b[0], b[1], 'co', markersize=7)
                    a = P_list[-1]
                    b = Q_list[-1]
                    c = self.w_goal.reshape(-1)
                    plt.plot([a[0], b[0]], [a[1], b[1]], 'r-')
                    plt.plot([b[0], c[0]], [b[1], c[1]], 'm-')
                    plt.plot(b[0], b[1], 'mo', markersize=7)

            ax = plt.gca()
            ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
            ax.axvline(0, color='gray', linestyle='--', linewidth=0.8)
            plt.axis('equal'); plt.grid(True)
            plt.xlabel('x'); plt.ylabel('y')
            plt.title(f"Single Segment with {self.k} subsegments (2D)")
            plt.legend(); plt.show()

        else:
            # 3D plotting
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
            fig = plt.figure(figsize=(7, 7))
            ax = fig.add_subplot(111, projection='3d')

            # Initial straight “arc”: along +y, z=0
            pts = self._get_init_points()
            pts = np.hstack((self.base.reshape(-1, 1), pts, self.w_goal.reshape(-1, 1)))
            ax.plot(pts[0], pts[1], pts[2], linewidth=2, label='Init (straight)')

            # Sample the recovered arc in its plane
            e1, e2 = self._plane_basis_from_points(u, seq)
            xs, ys, zs = self._sample_arc_by_center(u, R, phi_unwrapped[0], phi_unwrapped[-1], n=400, basis=(e1, e2))
            ax.plot(xs, ys, zs, linewidth=3, label='Recovered Arc')

            # Anchors
            ax.scatter(*self.base, s=40, c='k', label='Base p0')
            ax.scatter(*self.w_goal.reshape(-1), s=50, c='r', label='Goal')

            # Triangles (as polylines in 3D)
            if show_triangles:
                if self.k == 1:
                    a = self.base
                    b = Q_list[0]
                    c = self.w_goal.reshape(-1)
                    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'b-')
                    ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], 'm-')
                    ax.scatter(*b, s=35, c='c')
                else:
                    for i in range(self.k - 1):
                        a = self.base if i == 0 else P_list[i - 1]
                        b = Q_list[i]
                        c = P_list[i]
                        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'b-')
                        ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], 'g-')
                        ax.scatter(*c, s=35, c='g')
                        ax.scatter(*b, s=35, c='c')
                    a = P_list[-1]
                    b = Q_list[-1]
                    c = self.w_goal.reshape(-1)
                    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], 'r-')
                    ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], 'm-')
                    ax.scatter(*b, s=35, c='m')

            # Obstacles: skip sphere meshes to keep structure; you can add later if desired
            for obs in self.obstacles:
                u_obs = obs.center
                R_obs = obs.radius
                # plot as wireframe sphere if desired (commented out for clarity)
                u_sphere, v_sphere = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
                x_sphere = u_obs[0] + R_obs * np.cos(u_sphere) * np.sin(v_sphere)
                y_sphere = u_obs[1] + R_obs * np.sin(u_sphere) * np.sin(v_sphere)
                z_sphere = u_obs[2] + R_obs * np.cos(v_sphere)
                ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='r', alpha=0.3)
                # ax.scatter(*u_obs, s=100, c='r', alpha=0.5, label='Obstacle Center')

            ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
            ax.set_title(f"Single Segment with {self.k} subsegments (3D)")
            ax.legend(); ax.grid(True)
            # equal aspect
            all_pts = np.vstack([np.array([xs, ys, zs]).T,
                                 np.array([self.base]),
                                 np.array([self.w_goal.reshape(-1)])])
            mins = all_pts.min(axis=0); maxs = all_pts.max(axis=0)
            centers = (mins + maxs) / 2.0; spans = (maxs - mins).max()
            ax.set_xlim(centers[0]-spans/2, centers[0]+spans/2)
            ax.set_ylim(centers[1]-spans/2, centers[1]+spans/2)
            ax.set_zlim(centers[2]-spans/2, centers[2]+spans/2)
            plt.show()

SS = SingleSeg(k=3, d=3, L=2.0, goal_theta=np.pi/4)
SS.add_obstacle(Obstacle(center=np.array([0.2370241, 0.34759582, 0.57222639]), radius=0.2))
SS.add_obstacle(Obstacle(center=np.array([0.17436055, -0.30585755,  0.60415103]), radius=0.2))
SS.add_obstacle(Obstacle(center=np.array([0.78881314, -0.07880522,  1.10672038]), radius=0.2))
SS.add_obstacle(Obstacle(center=np.array([0.2232254, 0.0707275, 1.34094671]), radius=0.2))

SS.solve(kmax=1000, eigen_tol=1e-6)
theta, L, P, Q = SS.recover_arc_params()
SS.plot_final_arc(init_L=2.0, init_theta=0.0, show_triangles=True)

# SS = SingleSeg(k=3, d=3, L=2.0, goal_theta=np.pi/6)
# # SS.add_obstacle(Obstacle(center=np.array([0.45508553, 0.37850975, 1.09872459]), radius=0.2))
# SS.solve(kmax=1000, eigen_tol=1e-7)
# theta, L, P, Q = SS.recover_arc_params()
# SS.plot_final_arc(init_L=2.0, init_theta=0.0, show_triangles=True)

for i, p in enumerate(P):
    print(f"point p[{i}]: {p}")


#try random init
#starting with a high cost (everything 0) does it converge to better results 