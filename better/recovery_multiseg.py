import numpy as np
import matplotlib.pyplot as plt


def plot_multiseg_recovery(solver_instance, show_triangles=True):
    """
    Plot recovered arc(s) for multiple segments with triangle decomposition.
    Works for both 2D and 3D, handles arbitrary n and k.
    
    Parameters:
    -----------
    solver_instance : SingleSeg (or similar)
        Solver object after solve() has been called
    show_triangles : bool
        Whether to show triangle decomposition
    """
    # Get recovered parameters
    segment_params = solver_instance.recover_arc_params()
    n = solver_instance.n
    k = solver_instance.k
    d = solver_instance.d
    
    # Color schemes for different segments
    seg_colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple', 'tab:brown', 'tab:pink']
    
    if d == 2:
        # ========== 2D PLOTTING ==========
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot each segment
        for seg_idx, seg_data in enumerate(segment_params):
            color = seg_colors[seg_idx % len(seg_colors)]
            u, R = seg_data['u'], seg_data['R']
            phi = seg_data['phi_unwrapped']
            Q_list, P_list = seg_data['q_list'], seg_data['p_list']
            
            # Draw arc
            ts = np.linspace(phi[0], phi[-1], 300)
            xs = u[0] + R * np.cos(ts)
            ys = u[1] + R * np.sin(ts)
            ax.plot(xs, ys, linewidth=3, color=color, 
                   label=f'Seg {seg_idx+1}: θ={seg_data["theta"]:.3f}, L={seg_data["L"]:.3f}')
            
            # Draw center circle (dashed)
            circle = plt.Circle(u, R, color=color, fill=False, linestyle='--', linewidth=1, alpha=0.5)
            ax.add_artist(circle)
            
            # Mark segment boundaries
            ax.plot(seg_data['base'][0], seg_data['base'][1], 'o', color=color, markersize=8)
            ax.plot(seg_data['tip'][0], seg_data['tip'][1], 's', color=color, markersize=8)
            
            # Triangles for this segment
            if show_triangles:
                if k == 1:
                    # Single subsegment: base -> q0 -> tip
                    a, b, c = seg_data['base'], Q_list[0], seg_data['tip']
                    ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=color, alpha=0.6)
                    ax.plot([b[0], c[0]], [b[1], c[1]], '-', color=color, alpha=0.6)
                    ax.plot(b[0], b[1], 'o', color=color, markersize=5)
                else:
                    # Multiple subsegments
                    for i in range(k - 1):
                        a = seg_data['base'] if i == 0 else P_list[i - 1]
                        b = Q_list[i]
                        c = P_list[i]
                        ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=color, alpha=0.6)
                        ax.plot([b[0], c[0]], [b[1], c[1]], '-', color=color, alpha=0.6)
                        ax.plot(c[0], c[1], 'o', color=color, markersize=4)
                        ax.plot(b[0], b[1], 'x', color=color, markersize=4)
                    
                    # Last subsegment
                    a = P_list[-1]
                    b = Q_list[-1]
                    c = seg_data['tip']
                    ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=color, alpha=0.6)
                    ax.plot([b[0], c[0]], [b[1], c[1]], '-', color=color, alpha=0.6)
                    ax.plot(b[0], b[1], 'x', color=color, markersize=4)
        
        # Mark overall base and goal
        ax.plot(solver_instance.base[0], solver_instance.base[1], 'ko', markersize=10, label='Base', zorder=10)
        ax.plot(solver_instance.w_goal[0], solver_instance.w_goal[1], 'r*', markersize=15, label='Goal', zorder=10)
        
        # Obstacles
        if solver_instance.obstacles:
            for obs in solver_instance.obstacles:
                circle_obs = plt.Circle(obs.center[:2], obs.radius, color='red', alpha=0.3)
                ax.add_artist(circle_obs)
        
        # Formatting
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.set_title(f"{n} Segment(s) with k={k} subsegment(s) each (2D)")
        ax.legend(loc='best')
        plt.show()
    
    else:
        # ========== 3D PLOTTING ==========
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        all_arc_points = []
        
        # Plot each segment
        for seg_idx, seg_data in enumerate(segment_params):
            color = seg_colors[seg_idx % len(seg_colors)]
            u, R = seg_data['u'], seg_data['R']
            phi = seg_data['phi_unwrapped']
            Q_list, P_list = seg_data['q_list'], seg_data['p_list']
            
            # Build ordered sequence for plane basis
            seq = [seg_data['base'], Q_list[0]]
            for i in range(k - 1):
                seq.append(P_list[i])
                if i + 1 < k:
                    seq.append(Q_list[i + 1])
            seq.append(seg_data['tip'])
            
            # Get plane basis
            V = np.asarray(seq) - u
            if V.shape[0] == 0 or np.linalg.norm(V, axis=1).max() < 1e-12:
                e1 = np.array([1.0, 0.0, 0.0])
                e2 = np.array([0.0, 1.0, 0.0])
            else:
                _, _, VT = np.linalg.svd(V, full_matrices=False)
                e1 = VT[0] / np.linalg.norm(VT[0])
                e2 = VT[1] / np.linalg.norm(VT[1])
            
            # Sample the arc in its plane
            ts = np.linspace(phi[0], phi[-1], 400)
            P = np.outer(np.cos(ts), e1) + np.outer(np.sin(ts), e2)
            P = u + R * P
            xs, ys, zs = P[:, 0], P[:, 1], P[:, 2]
            
            ax.plot(xs, ys, zs, linewidth=3, color=color,
                   label=f'Seg {seg_idx+1}: θ={seg_data["theta"]:.3f}, L={seg_data["L"]:.3f}')
            all_arc_points.append(P)
            
            # Mark segment boundaries
            ax.scatter(*seg_data['base'], s=50, color=color, marker='o')
            ax.scatter(*seg_data['tip'], s=50, color=color, marker='s')
            
            # Triangles for this segment
            if show_triangles:
                if k == 1:
                    a = seg_data['base']
                    b = Q_list[0]
                    c = seg_data['tip']
                    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], '-', color=color, alpha=0.6)
                    ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], '-', color=color, alpha=0.6)
                    ax.scatter(*b, s=30, color=color, marker='x')
                else:
                    for i in range(k - 1):
                        a = seg_data['base'] if i == 0 else P_list[i - 1]
                        b = Q_list[i]
                        c = P_list[i]
                        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], '-', color=color, alpha=0.6)
                        ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], '-', color=color, alpha=0.6)
                        ax.scatter(*c, s=25, color=color, marker='o')
                        ax.scatter(*b, s=25, color=color, marker='x')
                    
                    # Last subsegment
                    a = P_list[-1]
                    b = Q_list[-1]
                    c = seg_data['tip']
                    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], '-', color=color, alpha=0.6)
                    ax.plot([b[0], c[0]], [b[1], c[1]], [b[2], c[2]], '-', color=color, alpha=0.6)
                    ax.scatter(*b, s=25, color=color, marker='x')
        
        # Mark overall base and goal
        ax.scatter(*solver_instance.base, s=100, c='black', marker='o', label='Base', zorder=10)
        ax.scatter(*solver_instance.w_goal.reshape(-1), s=150, c='red', marker='*', label='Goal', zorder=10)
        
        # Obstacles as wireframe spheres
        for obs in solver_instance.obstacles:
            u_obs, R_obs = obs.center, obs.radius
            u_sphere, v_sphere = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
            x_sphere = u_obs[0] + R_obs * np.cos(u_sphere) * np.sin(v_sphere)
            y_sphere = u_obs[1] + R_obs * np.sin(u_sphere) * np.sin(v_sphere)
            z_sphere = u_obs[2] + R_obs * np.cos(v_sphere)
            ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='red', alpha=0.3)
        
        # Formatting
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        ax.set_title(f"{n} Segment(s) with k={k} subsegment(s) each (3D)")
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        # Equal aspect ratio
        all_pts = [solver_instance.base, solver_instance.w_goal.reshape(-1)]
        for arc_pts in all_arc_points:
            all_pts.extend(arc_pts)
        all_pts = np.vstack(all_pts)
        mins, maxs = all_pts.min(axis=0), all_pts.max(axis=0)
        centers = (mins + maxs) / 2.0
        spans = (maxs - mins).max()
        ax.set_xlim(centers[0]-spans/2, centers[0]+spans/2)
        ax.set_ylim(centers[1]-spans/2, centers[1]+spans/2)
        ax.set_zlim(centers[2]-spans/2, centers[2]+spans/2)
        plt.show()


def print_segment_summary(solver_instance):
    """Print summary of recovered segment parameters"""
    segment_params = solver_instance.recover_arc_params()
    
    print(f"\n{'='*60}")
    print(f"Recovery Summary: {solver_instance.n} segment(s), k={solver_instance.k}, d={solver_instance.d}")
    print(f"{'='*60}")
    
    for seg_idx, seg_data in enumerate(segment_params):
        print(f"\nSegment {seg_idx + 1}:")
        print(f"  θ (angle):      {seg_data['theta']:.6f} rad  ({np.degrees(seg_data['theta']):.2f}°)")
        print(f"  L (arc length): {seg_data['L']:.6f}")
        print(f"  R (radius):     {seg_data['R']:.6f}")
        print(f"  Center u:       {seg_data['u']}")
        print(f"  Base:           {seg_data['base']}")
        print(f"  Tip:            {seg_data['tip']}")
    
    print(f"\n{'='*60}\n")
