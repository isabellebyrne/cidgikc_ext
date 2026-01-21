import cvxpy as cp
import numpy as np
import time
from better.obstacle import Obstacle
import matplotlib.pyplot as plt
from cidgikc.utils import forward_kinematics
from utils import sub_theta_and_length, arc_samples

class Recovery:
    def __init__(self, model):
        self.model = model
        self.d = model.d
        self.k = model.k
        self.num_points = model.num_points
        self.center_idx = model.center_idx
        self.base = model.base
        self.w_goal = model.w_goal
        self.obstacles = model.obstacles
        self.Z_result = model.Z_result
    

    def _extract_points_from_Z(self):
        if self.Z_result is None:
            raise ValueError("Z_result is None. Please run solve() first.")
        d, k = self.d, self.k
        Z = self.Z_result
        cols = [Z[-d:, i].copy() for i in range(self.num_points)]
        q_list = [cols[self.model.q_idx(i)].reshape(-1) for i in range(k)]
        p_list = [cols[self.model.p_idx(i)].reshape(-1) for i in range(k-1)] if k >= 2 else []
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
        """
        Return (theta_total_signed, L_total, p_list, q_list) in 2D or 3D.
        In 3D, “constant curvature” means a circular arc in some plane; we
        detect that plane automatically and compute sweep in that plane.
        """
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
            # pts = self._get_init_points()
            # pts = np.hstack((self.base.reshape(-1, 1), pts, self.w_goal.reshape(-1, 1)))
            # ax.plot(pts[0], pts[1], pts[2], linewidth=2, label='Init (straight)')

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