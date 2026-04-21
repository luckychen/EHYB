#!/usr/bin/env python3
"""
Fast 3D visualization for Phase 5 MFEM output.
Shows 3 time steps (start, middle, end) with temperature-colored 3D shapes.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os


def load_mfem_mesh(mesh_file):
    """Load MFEM mesh file and extract vertices and tetrahedral elements."""
    vertices = []
    elements = []

    with open(mesh_file, 'r') as f:
        lines = f.readlines()

    section = None
    skip_next = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if stripped == 'dimension':
            section = 'dimension'
            skip_next = True
            continue
        elif stripped == 'elements':
            section = 'elements'
            skip_next = True
            continue
        elif stripped == 'boundary':
            section = 'boundary'
            skip_next = True
            continue
        elif stripped == 'vertices':
            section = 'vertices'
            skip_next = True
            continue

        if skip_next:
            skip_next = False
            continue

        if section == 'elements':
            parts = stripped.split()
            if len(parts) == 6:  # attr geom v0 v1 v2 v3
                try:
                    elements.append([int(x) for x in parts[2:]])
                except ValueError:
                    pass
        elif section == 'vertices':
            parts = stripped.split()
            if len(parts) == 3:  # x y z
                try:
                    vertices.append([float(x) for x in parts])
                except ValueError:
                    pass

    return np.array(vertices), np.array(elements)


def load_gf_solution(gf_file, n_vertices):
    """Load MFEM GridFunction file and extract solution values."""
    values = []

    with open(gf_file, 'r') as f:
        lines = f.readlines()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Skip header lines
        if stripped.startswith('FiniteElement') or stripped.startswith('VDim') or stripped.startswith('Ordering'):
            continue

        try:
            values.append(float(stripped))
        except ValueError:
            parts = stripped.split()
            for p in parts:
                try:
                    values.append(float(p))
                except ValueError:
                    continue

    values = np.array(values)
    # For P1 or P2 elements, take only vertex values
    if len(values) > n_vertices:
        return values[:n_vertices]
    return values


def extract_boundary_faces_fast(tets, nodes):
    """Extract boundary faces using vectorized approach (fast!)."""
    print("Extracting boundary faces (vectorized)...")

    # Each tet has 4 triangular faces
    face_indices = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    all_faces = tets[:, face_indices].reshape(-1, 3)
    all_faces_sorted = np.sort(all_faces, axis=1)

    # Pack into single int64 for fast unique
    n = nodes.shape[0]
    keys = (all_faces_sorted[:, 0].astype(np.int64) * n * n +
            all_faces_sorted[:, 1].astype(np.int64) * n +
            all_faces_sorted[:, 2].astype(np.int64))

    _, idx, counts = np.unique(keys, return_index=True, return_counts=True)
    boundary_mask = idx[counts == 1]
    boundary_faces = all_faces[boundary_mask]

    print(f"  Found {len(boundary_faces):,} boundary faces")
    print(f"  Using all boundary faces (no downsampling)")

    return boundary_faces


def visualize_3_steps(vertices, boundary_faces, solutions, steps, dt=5.0, output_file='phase5_fast.png'):
    """Create fast 3D visualization showing 3 time steps with one shared colorbar."""

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    spans = maxs - mins
    max_span = spans.max()
    center = (mins + maxs) / 2

    print(f"\nBounding box:")
    print(f"  X: [{mins[0]:.4f}, {maxs[0]:.4f}]  span={spans[0]:.4f}")
    print(f"  Y: [{mins[1]:.4f}, {maxs[1]:.4f}]  span={spans[1]:.4f}")
    print(f"  Z: [{mins[2]:.4f}, {maxs[2]:.4f}]  span={spans[2]:.4f}")

    # Global temperature range across all steps for shared colorbar
    all_temps = np.concatenate([solutions[s] for s in steps])
    T_min_global = all_temps.min() - 0.5
    T_max_global = all_temps.max() + 0.5
    cmap = plt.cm.coolwarm
    norm = plt.Normalize(vmin=T_min_global, vmax=T_max_global)

    fig = plt.figure(figsize=(26, 9))
    fig.suptitle('Heat Transfer: Complex Differential Casing (P1, θ=0.57, dt=5s)\n'
                 'Heat in: Neumann 8000/9000 W/m²,  Cool: Robin h=20',
                 fontsize=28, y=0.99)

    for idx, step in enumerate(steps):
        u = solutions[step]
        time_seconds = step * dt

        print(f"\nPlotting step {step} (t={time_seconds}s)...")
        print(f"  Temperature range: [{u.min():.2f}, {u.max():.2f}]°C")

        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

        face_verts = vertices[boundary_faces]
        face_temps = u[boundary_faces].mean(axis=1)
        colors = cmap(norm(face_temps))

        pc = Poly3DCollection(face_verts, linewidths=0, edgecolors='none', alpha=0.65)
        pc.set_facecolor(colors)
        ax.add_collection3d(pc)

        ax.set_xlim(center[0] - max_span/2, center[0] + max_span/2)
        ax.set_ylim(center[1] - max_span/2, center[1] + max_span/2)
        ax.set_zlim(center[2] - max_span/2, center[2] + max_span/2)

        ax.view_init(elev=25, azim=-60)

        ax.set_xlabel('X', fontsize=18)
        ax.set_ylabel('Y', fontsize=18)
        ax.set_zlabel('Z', fontsize=18)
        ax.set_title(f't = {time_seconds}s\n'
                     f'T: [{u.min():.1f}, {u.max():.1f}]°C',
                     fontsize=24, pad=12)
        ax.tick_params(labelsize=14)

    # Single shared colorbar on the right
    fig.subplots_adjust(left=0.02, right=0.88, top=0.82, bottom=0.05, wspace=0.05)
    cbar_ax = fig.add_axes([0.90, 0.12, 0.02, 0.65])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Temperature (°C)', fontsize=22)
    cbar.ax.tick_params(labelsize=18)

    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nSaved visualization to {output_file}")


def main():
    # Configuration
    mesh_file = '../simScaleData/complicate/dataset/mesh/region1.mesh'
    output_dir = '../phase6_1/output'
    dt = 5.0  # seconds

    # Find available steps
    import glob
    gf_files = sorted(glob.glob(os.path.join(output_dir, 'step_*.gf')))
    if not gf_files:
        print(f"Error: No .gf files found in {output_dir}")
        return

    available_steps = []
    for gf_file in gf_files:
        basename = os.path.basename(gf_file)
        step = int(basename.replace('step_', '').replace('.gf', ''))
        available_steps.append(step)
    available_steps.sort()

    print(f"Found {len(available_steps)} time steps")
    print(f"Available steps: {available_steps}")

    # Select steps for t=25s, t=50s, t=75s (steps 5, 10, 15 with dt=5)
    steps_to_plot = [5, 10, 15]
    for s in steps_to_plot:
        if s not in available_steps:
            print(f"Error: Step {s} not available. Available: {available_steps}")
            return
    print(f"\nSelected steps to plot: {steps_to_plot}")

    # Load mesh
    print(f"\nLoading mesh from {mesh_file}...")
    vertices, elements = load_mfem_mesh(mesh_file)
    print(f"  Vertices: {len(vertices):,}, Elements: {len(elements):,}")

    if len(elements) == 0:
        print("Error: No elements loaded from mesh")
        return

    # Extract boundary faces (fast vectorized approach)
    boundary_faces = extract_boundary_faces_fast(elements, vertices)

    # Load solutions for the 3 selected steps
    print(f"\nLoading solutions...")
    solutions = {}
    for step in steps_to_plot:
        gf_file = os.path.join(output_dir, f'step_{step:04d}.gf')
        if not os.path.exists(gf_file):
            print(f"Error: {gf_file} not found")
            return
        solutions[step] = load_gf_solution(gf_file, len(vertices))
        print(f"  Loaded step {step}: {len(solutions[step])} values")

    # Create visualization
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(script_dir, 'heat_transfer_3d.png')
    visualize_3_steps(vertices, boundary_faces, solutions, steps_to_plot, dt, output_file)

    # Print summary
    print("\n=== Summary ===")
    for step in steps_to_plot:
        u = solutions[step]
        time_s = step * dt
        print(f"  Step {step:2d} (t={time_s:6.1f}s): "
              f"T_mean={u.mean():6.2f}°C, T_range=[{u.min():6.2f}, {u.max():6.2f}]°C")


if __name__ == '__main__':
    main()
