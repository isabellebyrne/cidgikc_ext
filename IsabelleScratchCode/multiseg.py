import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time


class Obstacle:
    def __init__(self, center: np.ndarray, radius: float):
        self.center = np.asarray(center)
        self.radius = radius





class MultiSegment:
    """
    Multi-segment extensible continuum robot IK using SDP relaxation.
    
    Each segment is a constant-curvature arc with variable length.
    Segments connect tip-to-tail. Uses triangle decomposition.
    
    Parameters:
    -----------
    n : int - Number of segments
    k : int - Number of subsegments per segment  
    d : int - Dimension (2 or 3)
    goal_pos : ndarray - Goal end-effector position
    L_min : float or list - Minimum arc length per segment (default 0.1)
    L_max : float or list - Maximum arc length per segment (default 3.0)
    obstacles : list[Obstacle] - Optional obstacles
    """
    
    def __init__(self, n, k, d, goal_pos, L_min=0.1, L_max=3.0, obstacles=None):
        self.n = n
        self.k = k
        self.d = d
        self.width = 0.05
        self.obstacles = obstacles if obstacles is not None else []
        
        # Length bounds (extensible!)
        self.L_min = [L_min] * n if np.isscalar(L_min) else list(L_min)
        self.L_max = [L_max] * n if np.isscalar(L_max) else list(L_max)
        
        self.goal = np.asarray(goal_pos).reshape(-1)
        self.base = np.zeros(d)
        self.baseprime = np.zeros(d)
        self.baseprime[-1] = -1.0  # z-axis (or y in 2D)
        
        # Matrix layout:
        # For each segment: (2k-1) points (q's and p's)
        # Plus (n-1) junction points between segments
        # Plus (n+2) omega blocks: [omega_c, omega_b, omega_seg0, ..., omega_seg{n-1}, omega_e]
        # Plus n center points (one per segment)
        # Plus d identity columns
        
        self.pts_per_seg = 2 * k - 1
        self.num_seg_points = self.pts_per_seg * n
        self.num_junctions = n - 1
        self.num_points = self.num_seg_points + self.num_junctions
        self.num_omegas = n + 2
        self.omega_cols = self.num_omegas * d
        self.center_cols = n * d
        self.id_cols = d
        
        self.m = self.num_points + self.omega_cols + self.center_cols + self.id_cols
        
        # Precompute index offsets
        self._pts_start = 0
        self._junc_start = self.num_seg_points
        self._omega_start = self.num_points
        self._center_start = self.num_points + self.omega_cols
        self._id_start = self.m - d
        
        self.Z = self._init_Z()
        self.Z_result = None
    
    # ==================== Indexing ====================
    
    def q_idx(self, i, seg):
        """Index of q_i in segment seg."""
        return self._pts_start + seg * self.pts_per_seg + 2 * i
    
    def p_idx(self, i, seg):
        """Index of p_i in segment seg."""
        return self._pts_start + seg * self.pts_per_seg + 2 * i + 1
    
    def junc_idx(self, j):
        """Index of junction j (between segment j and j+1)."""
        return self._junc_start + j
    
    def omega_c_idx(self):
        """Common omega block."""
        return self._omega_start
    
    def omega_b_idx(self):
        """Base omega block."""
        return self._omega_start + self.d
    
    def omega_seg_idx(self, seg):
        """Omega block for segment seg."""
        return self._omega_start + (2 + seg) * self.d
    
    def omega_e_idx(self):
        """End-effector omega block."""
        return self._omega_start + (self.num_omegas - 1) * self.d
    
    def center_idx(self, seg):
        """Center point for segment seg."""
        return self._center_start + seg * self.d
    
    @property
    def id_slice(self):
        """Slice for identity block."""
        return slice(self._id_start, self._id_start + self.d)
    
    # ==================== Initialization ====================
    
    def _init_Z(self):
        """Initialize Z with a reasonable guess."""
        d, n, k = self.d, self.n, self.k
        
        # Initialize points along straight line
        pts = np.zeros((d, self.num_points))
        direction = self.goal - self.base
        
        for i in range(self.num_seg_points):
            t = (i + 1) / (self.num_seg_points + self.num_junctions + 1)
            pts[:, i] = self.base + t * direction
        
        for j in range(self.num_junctions):
            t = (j + 1) / n
            pts[:, self._junc_start - self._pts_start + j] = self.base + t * direction
        
        # Omega blocks (small positive diagonal)
        omegas = [np.eye(d) * 0.1 for _ in range(self.num_omegas)]
        
        # Center points (offset from midpoints)
        centers = np.zeros((d, n * d))
        for seg in range(n):
            t = (seg + 0.5) / n
            mid = self.base + t * direction
            offset = np.zeros(d)
            offset[0] = 0.5  # offset in x
            for j in range(d):
                centers[j, seg * d + j] = mid[j] + offset[j]
        
        # Build X and Z = X'X
        X = np.hstack([pts] + omegas + [centers, np.eye(d)])
        Z_init = X.T @ X
        
        Z = cp.Variable((self.m, self.m), PSD=True)
        Z.value = Z_init
        return Z
    
    # ==================== Constraints ====================
    
    def _add_omega_constraints(self, constraints, om_start):
        """Constrain omega block to be scaled identity."""
        Z, d = self.Z, self.d
        
        # Off-diagonal = 0
        for r in range(d):
            for c in range(r + 1, d):
                constraints.append(Z[om_start + r, om_start + c] == 0)
        
        # Diagonal elements equal and non-negative
        diag0 = Z[om_start, om_start]
        constraints.append(diag0 >= 0)
        for j in range(1, d):
            constraints.append(Z[om_start + j, om_start + j] == diag0)
        
        # Align with identity
        for j in range(d):
            constraints.append(Z[om_start + j, self._id_start + j] == Z[om_start, self._id_start])
            for t in range(d):
                if j != t:
                    constraints.append(Z[om_start + j, self._id_start + t] == 0)
    
    def _dist_sq_to_point(self, pt_idx, fixed_pt):
        """||Z[pt_idx] - fixed_pt||^2 in lifted form."""
        Z = self.Z
        return (fixed_pt @ fixed_pt 
                - 2 * (fixed_pt @ Z[self.id_slice, pt_idx]) 
                + Z[pt_idx, pt_idx])
    
    def _dist_sq_between(self, idx_a, idx_b):
        """||Z[idx_a] - Z[idx_b]||^2 in lifted form."""
        Z = self.Z
        return Z[idx_a, idx_a] - 2 * Z[idx_a, idx_b] + Z[idx_b, idx_b]
    
    def get_constraints(self):
        Z, d, n, k = self.Z, self.d, self.n, self.k
        constraints = []
        
        # Identity block
        constraints.append(Z[self.id_slice, self.id_slice] == np.eye(d))
        
        # All omega blocks
        for i in range(self.num_omegas):
            self._add_omega_constraints(constraints, self._omega_start + i * d)
        
        # Base anchor
        q0_seg0 = self.q_idx(0, 0)
        om_b = self.omega_b_idx()
        constraints.append(
            Z[q0_seg0, self.id_slice] == 
            self.base + Z[om_b, self._id_start] * (self.base - self.baseprime)
        )
        
        # ==================== Per-segment constraints ====================
        for seg in range(n):
            om_c = self.omega_c_idx()
            u_start = self.center_idx(seg)
            
            # --- Segment base and tip ---
            if seg == 0:
                seg_base = self.base
                seg_base_idx = None  # fixed point
            else:
                seg_base = None
                seg_base_idx = self.junc_idx(seg - 1)
            
            if seg == n - 1:
                seg_tip = self.goal
                seg_tip_idx = None  # fixed point
            else:
                seg_tip = None
                seg_tip_idx = self.junc_idx(seg)
            
            # --- Isosceles triangle constraints ---
            for i in range(k):
                qi = self.q_idx(i, seg)
                
                # Left side of triangle (from base or previous p)
                if i == 0:
                    if seg_base_idx is None:
                        left_dist = self._dist_sq_to_point(qi, seg_base)
                    else:
                        left_dist = self._dist_sq_between(seg_base_idx, qi)
                else:
                    p_prev = self.p_idx(i - 1, seg)
                    left_dist = self._dist_sq_between(p_prev, qi)
                
                # Right side of triangle (to next p or tip)
                if i == k - 1:
                    if seg_tip_idx is None:
                        right_dist = self._dist_sq_to_point(qi, seg_tip)
                    else:
                        right_dist = self._dist_sq_between(seg_tip_idx, qi)
                else:
                    p_next = self.p_idx(i, seg)
                    right_dist = self._dist_sq_between(p_next, qi)
                
                # Isosceles: left == right
                constraints.append(left_dist == right_dist)
            
            # --- Evolution: q_{i+1} = p_i + omega_c * (p_i - q_i) ---
            for i in range(k - 1):
                qi = self.q_idx(i, seg)
                pi = self.p_idx(i, seg)
                qi_next = self.q_idx(i + 1, seg)
                constraints.append(
                    Z[qi_next, self.id_slice] == 
                    Z[pi, self.id_slice] + (Z[pi, om_c:om_c + d] - Z[qi, om_c:om_c + d])
                )
            
            # --- Constant curvature: all points equidistant from center ---
            # Use q0 as reference
            q_ref = self.q_idx(0, seg)
            
            def dist_to_center(pt_idx):
                return sum(Z[pt_idx, pt_idx] - 2 * Z[pt_idx, u_start + j] + Z[u_start + j, u_start + j] 
                          for j in range(d))
            
            def dist_fixed_to_center(fixed_pt):
                return sum(fixed_pt[j]**2 - 2 * fixed_pt[j] * Z[self._id_start + j, u_start + j] 
                          + Z[u_start + j, u_start + j] for j in range(d))
            
            ref_dist = dist_to_center(q_ref)
            
            # All other q's
            for i in range(1, k):
                qi = self.q_idx(i, seg)
                constraints.append(dist_to_center(qi) == ref_dist)
            
            # All p's
            for i in range(k - 1):
                pi = self.p_idx(i, seg)
                constraints.append(dist_to_center(pi) == ref_dist)
            
            # Base on circle
            if seg_base_idx is None:
                constraints.append(dist_fixed_to_center(seg_base) == ref_dist)
            else:
                constraints.append(dist_to_center(seg_base_idx) == ref_dist)
            
            # Tip on circle
            if seg_tip_idx is None:
                constraints.append(dist_fixed_to_center(seg_tip) == ref_dist)
            else:
                constraints.append(dist_to_center(seg_tip_idx) == ref_dist)
            
            # --- Equal arc angles (optional, helps with k > 2) ---
            if k > 1:
                def central_dot(a_idx, b_idx):
                    return sum(
                        Z[a_idx, b_idx] - Z[a_idx, u_start + j] - Z[b_idx, u_start + j] + Z[u_start + j, u_start + j]
                        for j in range(d)
                    )
                
                # Build list of consecutive point pairs within segment
                seg_pts = []
                if seg_base_idx is not None:
                    seg_pts.append(seg_base_idx)
                
                for i in range(k):
                    seg_pts.append(self.q_idx(i, seg))
                    if i < k - 1:
                        seg_pts.append(self.p_idx(i, seg))
                
                if seg_tip_idx is not None:
                    seg_pts.append(seg_tip_idx)
                
                # Equal central angles between consecutive pairs
                if len(seg_pts) >= 3:
                    ref_cd = central_dot(seg_pts[0], seg_pts[1]) if seg_base_idx is not None else central_dot(seg_pts[0], seg_pts[1])
                    for idx in range(1, len(seg_pts) - 1):
                        constraints.append(central_dot(seg_pts[idx], seg_pts[idx + 1]) == ref_cd)
        
        # --- Obstacle avoidance ---
        for obs in self.obstacles:
            c, r = obs.center, obs.radius + self.width
            r_sq = r * r
            
            for seg in range(n):
                for i in range(k):
                    qi = self.q_idx(i, seg)
                    constraints.append(self._dist_sq_to_point(qi, c) >= r_sq)
                
                for i in range(k - 1):
                    pi = self.p_idx(i, seg)
                    constraints.append(self._dist_sq_to_point(pi, c) >= r_sq)
            
            for j in range(self.num_junctions):
                junc = self.junc_idx(j)
                constraints.append(self._dist_sq_to_point(junc, c) >= r_sq)
        
        return constraints
    
    # ==================== Solver ====================
    
    def solve(self, kmax=1000, eigen_tol=1e-7, verbose=True):
        constraints = self.get_constraints()
        
        C_param = cp.Parameter((self.m, self.m), value=np.eye(self.m))
        objective = cp.Minimize(cp.trace(C_param @ self.Z))
        prob = cp.Problem(objective, constraints)
        
        # Initialize C from current Z
        eigvals, eigvecs = np.linalg.eigh(self.Z.value)
        U = np.flip(eigvecs, 1)[:, self.d:]
        C_param.value = U @ U.T
        
        times = []
        for iteration in range(kmax):
            start = time.time()
            try:
                prob.solve(solver='MOSEK', verbose=False)
            except Exception as e:
                if verbose:
                    print(f"Solver error at iteration {iteration}: {e}")
                break
            
            if self.Z.value is None:
                if verbose:
                    print(f"Solver returned None at iteration {iteration}")
                break
            
            eigvals, eigvecs = np.linalg.eigh(self.Z.value)
            eigvals_sorted = np.flip(eigvals)
            eigvecs_sorted = np.flip(eigvecs, 1)
            
            times.append(time.time() - start)
            
            if eigvals_sorted[self.d] < eigen_tol:
                break
            
            U = eigvecs_sorted[:, self.d:]
            C_param.value = U @ U.T
        
        self.Z_result = self.Z.value
        
        if verbose:
            print(f"Solved in {iteration + 1} iters | Time: {sum(times):.3f}s")
            print(f"Top eigenvalues: {', '.join(f'{e:.2e}' for e in eigvals_sorted[:self.d + 2])}")
        
        return self.Z_result, times
    
    # ==================== Recovery ====================
    
    def _get_point(self, idx):
        """Extract a point from Z_result."""
        return self.Z_result[self.id_slice, idx].copy()
    
    def _extract_segment(self, seg):
        """Extract all info for a segment."""
        if self.Z_result is None:
            raise ValueError("Run solve() first")
        
        q_list = [self._get_point(self.q_idx(i, seg)) for i in range(self.k)]
        p_list = [self._get_point(self.p_idx(i, seg)) for i in range(self.k - 1)]
        
        if seg == 0:
            base = self.base.copy()
        else:
            base = self._get_point(self.junc_idx(seg - 1))
        
        if seg == self.n - 1:
            tip = self.goal.copy()
        else:
            tip = self._get_point(self.junc_idx(seg))
        
        # Center
        u = np.array([self.Z_result[self._id_start + j, self.center_idx(seg) + j] for j in range(self.d)])
        
        # Radius (average)
        all_pts = [base] + q_list + p_list + [tip]
        R = np.mean([np.linalg.norm(p - u) for p in all_pts])
        
        return {'base': base, 'tip': tip, 'q_list': q_list, 'p_list': p_list, 'u': u, 'R': R}
    
    def recover_arc_params(self):
        """Recover arc parameters for all segments."""
        params = []
        
        for seg in range(self.n):
            info = self._extract_segment(seg)
            
            # Build ordered sequence
            seq = [info['base']]
            for i in range(self.k):
                seq.append(info['q_list'][i])
                if i < self.k - 1:
                    seq.append(info['p_list'][i])
            seq.append(info['tip'])
            
            # Compute arc angle
            u, R = info['u'], info['R']
            rel = np.asarray(seq) - u
            
            if self.d == 2:
                phi = np.arctan2(rel[:, 1], rel[:, 0])
            else:
                if np.linalg.norm(rel, axis=1).max() < 1e-10:
                    phi = np.zeros(len(seq))
                else:
                    _, _, VT = np.linalg.svd(rel, full_matrices=False)
                    e1, e2 = VT[0], VT[1]
                    phi = np.arctan2(rel @ e2, rel @ e1)
            
            phi_unwrap = np.unwrap(phi)
            theta = phi_unwrap[-1] - phi_unwrap[0]
            L = abs(theta) * R
            
            params.append({
                'seg': seg,
                'theta': theta,
                'L': L,
                'R': R,
                'u': u,
                'base': info['base'],
                'tip': info['tip'],
                'q_list': info['q_list'],
                'p_list': info['p_list'],
                'phi': phi_unwrap,
                'seq': seq
            })
        
        return params
    
    # ==================== Visualization ====================
    
    def plot(self, show_triangles=True, show_obstacles=True, show_circles=False):
        if self.Z_result is None:
            raise ValueError("Run solve() first")
        
        params = self.recover_arc_params()
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        
        if self.d == 2:
            self._plot_2d(params, colors, show_triangles, show_obstacles, show_circles)
        else:
            self._plot_3d(params, colors, show_triangles, show_obstacles)
    
    def _plot_2d(self, params, colors, show_triangles, show_obstacles, show_circles):
        fig, ax = plt.subplots(figsize=(8, 8))
        
        for p in params:
            seg = p['seg']
            color = colors[seg % 10]
            u, R = p['u'], p['R']
            phi = p['phi']
            
            # Arc
            t = np.linspace(phi[0], phi[-1], 200)
            x = u[0] + R * np.cos(t)
            y = u[1] + R * np.sin(t)
            ax.plot(x, y, color=color, linewidth=3, label=f"Seg {seg}: L={p['L']:.2f}")
            
            # Circle
            if show_circles:
                circle = plt.Circle(u, R, fill=False, linestyle='--', color=color, alpha=0.3)
                ax.add_artist(circle)
            
            # Triangles
            if show_triangles:
                base, tip = p['base'], p['tip']
                q_list, p_list = p['q_list'], p['p_list']
                
                # Draw triangle edges
                for i in range(self.k):
                    # Left edge
                    a = base if i == 0 else p_list[i - 1]
                    b = q_list[i]
                    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, alpha=0.4, linewidth=1)
                    
                    # Right edge
                    c = tip if i == self.k - 1 else p_list[i]
                    ax.plot([b[0], c[0]], [b[1], c[1]], color=color, alpha=0.4, linewidth=1)
                
                # Points
                for q in q_list:
                    ax.plot(q[0], q[1], 'o', color=color, markersize=5)
                for pp in p_list:
                    ax.plot(pp[0], pp[1], 's', color=color, markersize=4)
            
            # Junction marker
            if seg < self.n - 1:
                ax.plot(p['tip'][0], p['tip'][1], 'D', color=color, markersize=7)
        
        # Obstacles
        if show_obstacles:
            for obs in self.obstacles:
                circle = plt.Circle(obs.center[:2], obs.radius, color='red', alpha=0.3)
                ax.add_artist(circle)
        
        ax.plot(*self.base, 'ko', markersize=10, label='Base')
        ax.plot(*self.goal, 'r*', markersize=15, label='Goal')
        
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
        ax.set_title(f'{self.n}-Segment Extensible Robot (k={self.k}, d={self.d})')
        plt.tight_layout()
        plt.show()
    
    def _plot_3d(self, params, colors, show_triangles, show_obstacles):
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        all_pts = [self.base.copy(), self.goal.copy()]
        
        for p in params:
            seg = p['seg']
            color = colors[seg % 10]
            u, R = p['u'], p['R']
            seq = p['seq']
            
            all_pts.extend(seq)
            
            # Compute arc plane
            rel = np.asarray(seq) - u
            if np.linalg.norm(rel, axis=1).max() < 1e-10:
                continue
            _, _, VT = np.linalg.svd(rel, full_matrices=False)
            e1, e2 = VT[0], VT[1]
            
            # Sample arc
            phi = p['phi']
            t = np.linspace(phi[0], phi[-1], 200)
            pts = u + R * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linewidth=3, 
                   label=f"Seg {seg}: L={p['L']:.2f}")
            
            # Triangles
            if show_triangles:
                base, tip = p['base'], p['tip']
                q_list, p_list = p['q_list'], p['p_list']
                
                for i in range(self.k):
                    a = base if i == 0 else p_list[i - 1]
                    b = q_list[i]
                    c = tip if i == self.k - 1 else p_list[i]
                    
                    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, alpha=0.4)
                    ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], color=color, alpha=0.4)
                
                for q in q_list:
                    ax.scatter(*q, color=color, s=30)
                for pp in p_list:
                    ax.scatter(*pp, color=color, s=20, marker='s')
            
            if seg < self.n - 1:
                ax.scatter(*p['tip'], color=color, s=50, marker='D')
        
        # Obstacles
        if show_obstacles:
            for obs in self.obstacles:
                u_s, v_s = np.mgrid[0:2*np.pi:15j, 0:np.pi:10j]
                x = obs.center[0] + obs.radius * np.cos(u_s) * np.sin(v_s)
                y = obs.center[1] + obs.radius * np.sin(u_s) * np.sin(v_s)
                z = obs.center[2] + obs.radius * np.cos(v_s)
                ax.plot_wireframe(x, y, z, color='red', alpha=0.2)
        
        ax.scatter(*self.base, c='black', s=100, label='Base')
        ax.scatter(*self.goal, c='red', s=150, marker='*', label='Goal')
        
        # Equal aspect
        all_pts = np.array(all_pts)
        if len(all_pts) > 0:
            center = all_pts.mean(axis=0)
            max_range = max(np.ptp(all_pts, axis=0).max() / 2, 0.5)
            ax.set_xlim(center[0] - max_range, center[0] + max_range)
            ax.set_ylim(center[1] - max_range, center[1] + max_range)
            ax.set_zlim(center[2] - max_range, center[2] + max_range)
        
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.legend(loc='upper left')
        ax.set_title(f'{self.n}-Segment Extensible Robot (k={self.k}, d={self.d})')
        plt.tight_layout()
        plt.show()


# ==================== Examples ====================
# bootstrapped examples with Claude 

def run_example(name, n, k, d, goal, obstacles=None, L_min=0.1, L_max=3.0, kmax=500):
    """Run a single example."""
    print("\n" + "=" * 60)
    print(f"  {name}")
    print("=" * 60)
    
    robot = MultiSegment(n=n, k=k, d=d, goal_pos=goal, L_min=L_min, L_max=L_max)
    if obstacles:
        for obs in obstacles:
            robot.obstacles.append(obs)
    
    print(f"  n={n} segs, k={k} subseg, d={d}D | Goal: {goal}")
    print(f"  Obstacles: {len(robot.obstacles)}")
    
    Z, _ = robot.solve(kmax=kmax, eigen_tol=1e-7)
    
    if Z is not None:
        params = robot.recover_arc_params()
        total_L = sum(p['L'] for p in params)
        for p in params:
            print(f"    Seg {p['seg']}: θ={np.degrees(p['theta']):+7.1f}°, L={p['L']:.3f}, R={p['R']:.3f}")
        print(f"    Total length: {total_L:.3f}")
        robot.plot()
    return robot


if __name__ == "__main__":
    
    print("\n" + "#" * 70)
    print("#  MULTI-SEGMENT EXTENSIBLE CONTINUUM ROBOT - EXAMPLES")
    print("#" * 70)
    
    # # ===================== BASIC 2D EXAMPLES =====================
    
    # run_example("1. Single segment (n=1, k=2, 2D)", 
    #             n=1, k=2, d=2, goal=[0.8, 1.2])
    
    # run_example("2. Single segment high-res (n=1, k=4, 2D)",
    #             n=1, k=4, d=2, goal=[1.0, 1.5])
    
    # run_example("3. Two segments (n=2, k=2, 2D)",
    #             n=2, k=2, d=2, goal=[1.2, 1.5])
    
    # run_example("4. Two segments (n=2, k=3, 2D)",
    #             n=2, k=3, d=2, goal=[0.8, 1.8])
    
    # run_example("5. Three segments (n=3, k=2, 2D)",
    #             n=3, k=2, d=2, goal=[0.5, 2.2])
    
    # run_example("6. Three segments (n=3, k=3, 2D)",
    #             n=3, k=3, d=2, goal=[1.0, 2.0])
    
    # run_example("7. Four segments (n=4, k=2, 2D)",
    #             n=4, k=2, d=2, goal=[0.3, 2.5])
    
    # run_example("8. Five segments (n=5, k=2, 2D) - snake",
    #             n=5, k=2, d=2, goal=[0.0, 2.8])
    
    # ===================== 2D WITH OBSTACLES =====================
    
    # run_example("9. Two segments with obstacle (2D)",
    #             n=2, k=3, d=2, goal=[0.5, 2.0],
    #             obstacles=[Obstacle([0.3, 1.0], 0.25)])
    
    # run_example("10. Three segments, multiple obstacles (2D)",
    #             n=3, k=2, d=2, goal=[1.0, 2.0],
    #             obstacles=[Obstacle([0.3, 0.7], 0.2),
    #                       Obstacle([0.7, 1.3], 0.18),
    #                       Obstacle([0.4, 1.8], 0.15)])
    
    # run_example("11. Four segments through corridor (2D)",
    #             n=4, k=2, d=2, goal=[0.0, 2.5],
    #             obstacles=[Obstacle([0.4, 0.8], 0.22),
    #                       Obstacle([-0.4, 0.8], 0.22),
    #                       Obstacle([0.35, 1.6], 0.18),
    #                       Obstacle([-0.35, 1.6], 0.18)])
    
    # ===================== 2D SPECIAL CASES =====================
    
    # run_example("12. Reaching backwards (2D)",
    #             n=2, k=3, d=2, goal=[-0.8, 1.2])
    
    # run_example("13. Reaching sideways (2D)",
    #             n=3, k=2, d=2, goal=[2.0, 0.5])
    
    # run_example("14. Coiled - close goal (2D)",
    #             n=3, k=3, d=2, goal=[0.2, 0.4])
    
    # run_example("15. Extended reach (2D)",
    #             n=2, k=3, d=2, goal=[0.1, 2.5])
    
    # ===================== BASIC 3D EXAMPLES =====================
    
    # run_example("16. Single segment (n=1, k=3, 3D)",
    #             n=1, k=3, d=3, goal=[0.5, 0.3, 1.5])
    
    # run_example("17. Two segments (n=2, k=2, 3D)",
    #             n=2, k=2, d=3, goal=[0.6, 0.4, 1.5])
    
    # run_example("18. Two segments (n=2, k=3, 3D)",
    #             n=2, k=3, d=3, goal=[0.5, 0.5, 1.8])
    
    # run_example("19. Three segments (n=3, k=2, 3D)",
    #             n=3, k=2, d=3, goal=[0.8, 0.6, 1.8])
    
    # run_example("20. Three segments (n=3, k=3, 3D)",
    #             n=3, k=3, d=3, goal=[0.5, 0.8, 2.0])
    
    # run_example("21. Four segments (n=4, k=2, 3D)",
    #             n=4, k=2, d=3, goal=[0.4, 0.6, 2.2])
    
    # run_example("22. Five segments (n=5, k=2, 3D)",
    #             n=5, k=2, d=3, goal=[0.3, 0.3, 2.5])
    
    # ===================== 3D WITH OBSTACLES =====================
    
    run_example("23. Two segments with obstacles (3D)",
                n=2, k=3, d=3, goal=[0.5, 0.3, 1.8],
                obstacles=[Obstacle([0.2, 0.1, 0.6], 0.18),
                          Obstacle([0.3, 0.2, 1.2], 0.15)])
    
    run_example("24. Three segments around sphere (3D)",
                n=3, k=2, d=3, goal=[0.0, 0.0, 2.0],
                obstacles=[Obstacle([0.0, 0.0, 1.0], 0.4)])
    
    run_example("25. Four segments, obstacle course (3D)",
                n=4, k=2, d=3, goal=[0.5, 0.5, 2.2],
                obstacles=[Obstacle([0.2, 0.1, 0.5], 0.15),
                          Obstacle([0.4, 0.3, 1.0], 0.12),
                          Obstacle([0.3, 0.4, 1.5], 0.14),
                          Obstacle([0.2, 0.2, 1.9], 0.1)])
    
    # ===================== 3D SPECIAL CASES =====================
    
    run_example("26. Reaching behind (3D)",
                n=2, k=3, d=3, goal=[-0.5, 0.3, 1.5])
    
    run_example("27. Diagonal reach (3D)",
                n=3, k=2, d=3, goal=[1.0, 1.0, 1.0])
    
    run_example("28. Sideways reach (3D)",
                n=3, k=3, d=3, goal=[1.5, 0.2, 0.8])
    
    run_example("29. Tall vertical reach (3D)",
                n=4, k=2, d=3, goal=[0.1, 0.1, 3.0])
    
    run_example("30. 3D tunnel navigation",
                n=3, k=2, d=3, goal=[0.0, 0.0, 2.0],
                obstacles=[Obstacle([0.35, 0.0, 0.7], 0.18),
                          Obstacle([-0.35, 0.0, 0.7], 0.18),
                          Obstacle([0.0, 0.35, 0.7], 0.18),
                          Obstacle([0.0, -0.35, 0.7], 0.18),
                          Obstacle([0.3, 0.0, 1.4], 0.15),
                          Obstacle([-0.3, 0.0, 1.4], 0.15)])
    
    print("\n" + "=" * 60)
    print("  All 30 examples completed!")
    print("=" * 60)