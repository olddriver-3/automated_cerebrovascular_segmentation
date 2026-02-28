"""
Complete example: Load NRRD volume, segment vessels, and visualize results with 3D projection.

This script demonstrates:
1. Loading volumetric data from NRRD file
2. Running cerebrovascular segmentation algorithms
3. 3D visualization of segmentation results
"""

import numpy as np
import os

try:
    import nrrd
    HAS_NRRD = True
except ImportError:
    HAS_NRRD = False
    print("Warning: pynrrd not installed. Install with: pip install pynrrd")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

from cerebrovascular_segmentation import (
    algorithm1_cerebrovascular_segmentation,
    algorithm2_non_vascular_segmentation,
    compute_bbc,
    compute_cnr,
    compute_snr,
    compute_vessel_diameter,
    compute_vessel_length,
    compute_branches_number
)


def load_nrrd_volume(nrrd_path):
    """
    Load volumetric data from NRRD file.
    
    Parameters:
    -----------
    nrrd_path : str
        Path to NRRD file
        
    Returns:
    --------
    volume : ndarray
        3D volumetric data
    header : dict
        NRRD header containing metadata
    """
    if not HAS_NRRD:
        raise ImportError("pynrrd is required. Install with: pip install pynrrd")
    
    volume, header = nrrd.read(nrrd_path)
    print(f"Loaded NRRD file: {nrrd_path}")
    print(f"  Volume shape: {volume.shape}")
    print(f"  Volume dtype: {volume.dtype}")
    print(f"  Volume range: [{volume.min()}, {volume.max()}]")
    
    if 'space directions' in header:
        spacing = np.abs(np.diag(header['space directions']))
        print(f"  Voxel spacing: {spacing}")
    else:
        spacing = (1.0, 1.0, 1.0)
        print(f"  Voxel spacing: not found in header, using default (1.0, 1.0, 1.0)")
    
    return volume, header, spacing


def create_synthetic_mra_volume(shape=(64, 64, 64)):
    """
    Create synthetic MRA-like volume for testing when no NRRD file is available.
    
    Parameters:
    -----------
    shape : tuple
        Shape of the synthetic volume
        
    Returns:
    --------
    volume : ndarray
        Synthetic MRA volume
    spacing : tuple
        Voxel spacing in mm
    """
    print(f"Creating synthetic MRA volume with shape {shape}...")
    
    volume = np.random.rand(*shape) * 0.1
    
    center = np.array(shape) // 2
    
    main_radius = 3
    for z in range(shape[2]):
        cx = center[0] + int(np.sin(z * 0.15) * 4)
        cy = center[1] + int(np.cos(z * 0.15) * 4)
        
        for dx in range(-main_radius-1, main_radius+2):
            for dy in range(-main_radius-1, main_radius+2):
                for dz in range(-1, 2):
                    nx, ny, nz = cx + dx, cy + dy, z + dz
                    if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                        dist = np.sqrt(dx**2 + dy**2)
                        if dist <= main_radius:
                            intensity = 0.85 - dist * 0.12
                            volume[nx, ny, nz] = max(volume[nx, ny, nz], intensity)
    
    num_branches = 4
    for b in range(num_branches):
        angle = 2 * np.pi * b / num_branches
        start_z = shape[2] // 3
        
        for t in np.linspace(0, 1, 40):
            r = t * min(shape) * 0.3
            x = int(center[0] + r * np.cos(angle) + np.sin(t * 3) * 2)
            y = int(center[1] + r * np.sin(angle) + np.cos(t * 3) * 2)
            z = int(start_z + t * shape[2] * 0.4)
            
            branch_radius = 2
            for dx in range(-branch_radius, branch_radius+1):
                for dy in range(-branch_radius, branch_radius+1):
                    for dz in range(-1, 2):
                        nx, ny, nz = x + dx, y + dy, z + dz
                        if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                            dist = np.sqrt(dx**2 + dy**2)
                            if dist <= branch_radius:
                                intensity = 0.75 - dist * 0.15
                                volume[nx, ny, nz] = max(volume[nx, ny, nz], intensity)
    
    for i in range(shape[0]//4, 3*shape[0]//4):
        for j in range(shape[1]//4, 3*shape[1]//4):
            for k in range(shape[2]//4, 3*shape[2]//4):
                dist = np.sqrt((i - center[0])**2 + (j - center[1])**2 + (k - center[2])**2)
                if dist < min(shape) * 0.4:
                    volume[i, j, k] += 0.15
    
    volume = np.clip(volume, 0, 1)
    spacing = (0.5, 0.5, 0.5)
    
    print(f"  Created synthetic volume with shape {volume.shape}")
    print(f"  Volume range: [{volume.min():.3f}, {volume.max():.3f}]")
    
    return volume, spacing


def visualize_3d_projection(volume, segmentation=None, title="3D Projection", 
                           figsize=(14, 6), threshold=0.3):
    """
    Create 3D projection visualization of volume and segmentation.
    
    Parameters:
    -----------
    volume : ndarray
        Original MRA volume
    segmentation : ndarray, optional
        Binary segmentation mask
    title : str
        Title for the figure
    figsize : tuple
        Figure size
    threshold : float
        Threshold for displaying voxels
    """
    if segmentation is not None:
        fig = plt.figure(figsize=figsize)
        
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.set_title('Original Volume (MIP-like)')
        
        mip_xy = np.max(volume, axis=2)
        mip_xz = np.max(volume, axis=1)
        mip_yz = np.max(volume, axis=0)
        
        z, y, x = np.where(volume > threshold)
        colors = volume[volume > threshold]
        
        if len(x) > 5000:
            indices = np.random.choice(len(x), 5000, replace=False)
            x, y, z, colors = x[indices], y[indices], z[indices], colors[indices]
        
        scatter1 = ax1.scatter(x, y, z, c=colors, cmap='gray', alpha=0.3, s=1)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.set_title('Vessel Segmentation')
        
        z_seg, y_seg, x_seg = np.where(segmentation > 0)
        
        if len(x_seg) > 0:
            seg_colors = volume[segmentation > 0]
            
            if len(x_seg) > 10000:
                indices = np.random.choice(len(x_seg), 10000, replace=False)
                x_seg, y_seg, z_seg = x_seg[indices], y_seg[indices], z_seg[indices]
                seg_colors = seg_colors[indices]
            
            scatter2 = ax2.scatter(x_seg, y_seg, z_seg, c=seg_colors, 
                                   cmap='hot', alpha=0.6, s=2)
        else:
            ax2.text2D(0.5, 0.5, 'No vessels detected', 
                      transform=ax2.transAxes, ha='center', fontsize=12)
        
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        plt.tight_layout()
        
    else:
        fig = plt.figure(figsize=(figsize[0]//2, figsize[1]))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title(title)
        
        z, y, x = np.where(volume > threshold)
        colors = volume[volume > threshold]
        
        if len(x) > 5000:
            indices = np.random.choice(len(x), 5000, replace=False)
            x, y, z, colors = x[indices], y[indices], z[indices], colors[indices]
        
        scatter = ax.scatter(x, y, z, c=colors, cmap='gray', alpha=0.3, s=1)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
    
    return fig


def visualize_slices(volume, segmentation=None, slice_indices=None, figsize=(15, 10)):
    """
    Visualize orthogonal slices of volume and segmentation.
    
    Parameters:
    -----------
    volume : ndarray
        Original MRA volume
    segmentation : ndarray, optional
        Binary segmentation mask
    slice_indices : tuple, optional
        (z, y, x) indices for slices
    figsize : tuple
        Figure size
    """
    if slice_indices is None:
        slice_indices = (
            volume.shape[0] // 2,
            volume.shape[1] // 2,
            volume.shape[2] // 2
        )
    
    if segmentation is not None:
        fig, axes = plt.subplots(3, 3, figsize=figsize)
        
        titles = [
            ['Axial Slice (Original)', 'Coronal Slice (Original)', 'Sagittal Slice (Original)'],
            ['Axial Slice (Segmentation)', 'Coronal Slice (Segmentation)', 'Sagittal Slice (Segmentation)'],
            ['Axial Slice (Overlay)', 'Coronal Slice (Overlay)', 'Sagittal Slice (Overlay)']
        ]
        
        slices_orig = [
            volume[slice_indices[0], :, :],
            volume[:, slice_indices[1], :],
            volume[:, :, slice_indices[2]]
        ]
        
        slices_seg = [
            segmentation[slice_indices[0], :, :],
            segmentation[:, slice_indices[1], :],
            segmentation[:, :, slice_indices[2]]
        ]
        
        for row in range(3):
            for col in range(3):
                ax = axes[row, col]
                ax.set_title(titles[row][col])
                
                if row == 0:
                    ax.imshow(slices_orig[col].T, cmap='gray', origin='lower')
                elif row == 1:
                    ax.imshow(slices_seg[col].T, cmap='hot', origin='lower')
                else:
                    ax.imshow(slices_orig[col].T, cmap='gray', origin='lower')
                    overlay = np.ma.masked_where(slices_seg[col].T == 0, slices_seg[col].T)
                    ax.imshow(overlay, cmap='Reds', alpha=0.5, origin='lower')
                
                ax.axis('off')
    
    else:
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        titles = ['Axial Slice', 'Coronal Slice', 'Sagittal Slice']
        
        slices = [
            volume[slice_indices[0], :, :],
            volume[:, slice_indices[1], :],
            volume[:, :, slice_indices[2]]
        ]
        
        for i, (ax, slc, title) in enumerate(zip(axes, slices, titles)):
            ax.set_title(title)
            ax.imshow(slc.T, cmap='gray', origin='lower')
            ax.axis('off')
    
    plt.tight_layout()
    return fig


def visualize_mip(volume, segmentation=None, figsize=(12, 8)):
    """
    Visualize Maximum Intensity Projection (MIP) of volume and segmentation.
    
    Parameters:
    -----------
    volume : ndarray
        Original MRA volume
    segmentation : ndarray, optional
        Binary segmentation mask
    figsize : tuple
        Figure size
    """
    mip_xy = np.max(volume, axis=2)
    mip_xz = np.max(volume, axis=1)
    mip_yz = np.max(volume, axis=0)
    
    if segmentation is not None:
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        mip_seg_xy = np.max(segmentation * volume, axis=2)
        mip_seg_xz = np.max(segmentation * volume, axis=1)
        mip_seg_yz = np.max(segmentation * volume, axis=0)
        
        images = [
            [mip_xy, mip_xz, mip_yz],
            [mip_seg_xy, mip_seg_xz, mip_seg_yz]
        ]
        
        titles = [
            ['MIP Axial (Original)', 'MIP Coronal (Original)', 'MIP Sagittal (Original)'],
            ['MIP Axial (Vessels)', 'MIP Coronal (Vessels)', 'MIP Sagittal (Vessels)']
        ]
        
        for row in range(2):
            for col in range(3):
                ax = axes[row, col]
                ax.set_title(titles[row][col])
                cmap = 'gray' if row == 0 else 'hot'
                ax.imshow(images[row][col].T, cmap=cmap, origin='lower')
                ax.axis('off')
    
    else:
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        titles = ['MIP Axial', 'MIP Coronal', 'MIP Sagittal']
        images = [mip_xy, mip_xz, mip_yz]
        
        for ax, img, title in zip(axes, images, titles):
            ax.set_title(title)
            ax.imshow(img.T, cmap='gray', origin='lower')
            ax.axis('off')
    
    plt.tight_layout()
    return fig


def visualize_pipeline_intermediates(volume, results, slice_indices=None, figsize=(18, 12)):
    """
    Visualize intermediate variables from the segmentation pipeline.
    
    Parameters:
    -----------
    volume : ndarray
        Original MRA volume
    results : dict
        Results from run_segmentation_pipeline
    slice_indices : tuple, optional
        (z, y, x) indices for slices
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig : matplotlib Figure
    """
    if slice_indices is None:
        slice_indices = (
            volume.shape[0] // 2,
            volume.shape[1] // 2,
            volume.shape[2] // 2
        )
    
    seg_results = results['segmentation']
    enhanced = np.asarray(seg_results['enhanced'], dtype=np.float32)
    skeleton = np.asarray(seg_results['skeleton'], dtype=np.float32)
    segmentation = np.asarray(seg_results['segmentation'], dtype=np.float32)
    seed_points = seg_results['seed_points']
    
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    
    slice_axial = slice_indices[0]
    slice_coronal = slice_indices[1]
    slice_sagittal = slice_indices[2]
    
    ax = axes[0, 0]
    ax.set_title('Original Volume\n(Axial Slice)')
    ax.imshow(volume[slice_axial, :, :].T, cmap='gray', origin='lower')
    ax.axis('off')
    
    ax = axes[0, 1]
    ax.set_title('Enhanced Vessels\n(Axial Slice)')
    im = ax.imshow(enhanced[slice_axial, :, :].T, cmap='hot', origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')
    
    ax = axes[0, 2]
    ax.set_title('Binary Threshold\n(Axial Slice)')
    binary = (enhanced > 0.1).astype(np.float32)
    ax.imshow(binary[slice_axial, :, :].T, cmap='gray', origin='lower')
    ax.axis('off')
    
    ax = axes[0, 3]
    ax.set_title('Skeleton\n(Axial Slice)')
    ax.imshow(skeleton[slice_axial, :, :].T, cmap='hot', origin='lower')
    ax.axis('off')
    
    ax = axes[1, 0]
    ax.set_title('Segmentation\n(Axial Slice)')
    ax.imshow(segmentation[slice_axial, :, :].T, cmap='hot', origin='lower')
    ax.axis('off')
    
    ax = axes[1, 1]
    ax.set_title('Overlay\n(Axial Slice)')
    ax.imshow(volume[slice_axial, :, :].T, cmap='gray', origin='lower')
    overlay = np.ma.masked_where(segmentation[slice_axial, :, :].T == 0, 
                                  segmentation[slice_axial, :, :].T)
    ax.imshow(overlay, cmap='Reds', alpha=0.5, origin='lower')
    ax.axis('off')
    
    ax = axes[1, 2]
    ax.set_title('MIP - Original')
    mip_original = np.max(volume, axis=0)
    ax.imshow(mip_original.T, cmap='gray', origin='lower')
    ax.axis('off')
    
    ax = axes[1, 3]
    ax.set_title('MIP - Enhanced')
    mip_enhanced = np.max(enhanced, axis=0)
    im = ax.imshow(mip_enhanced.T, cmap='hot', origin='lower')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')
    
    plt.suptitle(f'Pipeline Intermediate Variables\n'
                f'Seed points: {len(seed_points)} | '
                f'Vessel voxels: {np.sum(segmentation)}', fontsize=12)
    plt.tight_layout()
    
    return fig


def visualize_3d_intermediate_steps(volume, results, threshold=0.1, figsize=(16, 5)):
    """
    Visualize 3D scatter plots of intermediate pipeline steps.
    
    Parameters:
    -----------
    volume : ndarray
        Original MRA volume
    results : dict
        Results from run_segmentation_pipeline
    threshold : float
        Threshold for displaying voxels
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig : matplotlib Figure
    """
    seg_results = results['segmentation']
    enhanced = np.asarray(seg_results['enhanced'], dtype=np.float32)
    segmentation = np.asarray(seg_results['segmentation'], dtype=np.float32)
    volume = np.asarray(volume, dtype=np.float32)
    
    fig = plt.figure(figsize=figsize)
    
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.set_title('Original Volume\n(3D Scatter)')
    
    z, y, x = np.where(volume > threshold)
    colors = volume[volume > threshold]
    
    if len(x) > 3000:
        indices = np.random.choice(len(x), 3000, replace=False)
        x, y, z, colors = x[indices], y[indices], z[indices], colors[indices]
    
    ax1.scatter(x, y, z, c=colors, cmap='gray', alpha=0.2, s=1)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.set_title('Enhanced Vessels\n(3D Scatter)')
    
    z_e, y_e, x_e = np.where(enhanced > 0.05)
    colors_e = enhanced[enhanced > 0.05]
    
    if len(x_e) > 3000:
        indices = np.random.choice(len(x_e), 3000, replace=False)
        x_e, y_e, z_e, colors_e = x_e[indices], y_e[indices], z_e[indices], colors_e[indices]
    
    if len(x_e) > 0:
        ax2.scatter(x_e, y_e, z_e, c=colors_e, cmap='hot', alpha=0.3, s=2)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.set_title('Final Segmentation\n(3D Scatter)')
    
    z_s, y_s, x_s = np.where(segmentation > 0)
    colors_s = volume[segmentation > 0]
    
    if len(x_s) > 3000:
        indices = np.random.choice(len(x_s), 3000, replace=False)
        x_s, y_s, z_s, colors_s = x_s[indices], y_s[indices], z_s[indices], colors_s[indices]
    
    if len(x_s) > 0:
        ax3.scatter(x_s, y_s, z_s, c=colors_s, cmap='hot', alpha=0.5, s=3)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    
    plt.tight_layout()
    
    return fig


def run_segmentation_pipeline(volume, spacing=(0.5, 0.5, 0.5), params=None, verbose=True):
    """
    Run complete segmentation pipeline on volume.
    
    Parameters:
    -----------
    volume : ndarray
        Input MRA volume
    spacing : tuple
        Voxel spacing in mm
    params : dict, optional
        参数字典，可包含:
        - 'algorithm1': dict, Algorithm 1的参数
        - 'algorithm2': dict, Algorithm 2的参数
    verbose : bool
        Print progress information
        
    Returns:
    --------
    results : dict
        Dictionary containing all results
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Running Cerebrovascular Segmentation Pipeline")
        print("=" * 60)
    
    algo1_params = None
    
    algo2_params = None
    
    if params is not None:
        if 'algorithm1' in params:
            algo1_params = params['algorithm1']
        if 'algorithm2' in params:
            algo2_params = params['algorithm2']
    
    result1 = algorithm1_cerebrovascular_segmentation(volume, params=algo1_params)
    
    result2 = algorithm2_non_vascular_segmentation(
        volume,
        result1['segmentation'],
        params=algo2_params
    )
    
    vessel_region = result1['segmentation']
    non_vessel_tissue = result2['non_vessel_brain_tissue']
    noise_region = result2['noise_region']
    skeleton = result1['skeleton']
    
    signal_vessel = volume[vessel_region == 1]
    signal_non_vessel = volume[non_vessel_tissue == 1]
    noise = volume[noise_region == 1]
    
    metrics = {}
    
    if len(signal_vessel) > 0 and len(signal_non_vessel) > 0 and len(noise) > 0:
        metrics['bbc'] = compute_bbc(signal_vessel, signal_non_vessel)
        metrics['cnr'] = compute_cnr(signal_vessel, signal_non_vessel, noise)
        metrics['snr'] = compute_snr(signal_vessel, noise)
    
    metrics['diameter'] = compute_vessel_diameter(vessel_region, skeleton, spacing)
    metrics['length'] = compute_vessel_length(skeleton, spacing)
    metrics['branches'] = compute_branches_number(skeleton)
    
    if verbose:
        print("\n" + "=" * 60)
        print("Segmentation Results Summary")
        print("=" * 60)
        print(f"  Vessel voxels: {np.sum(vessel_region)}")
        print(f"  Non-vascular tissue voxels: {np.sum(non_vessel_tissue)}")
        print(f"  Noise region voxels: {np.sum(noise_region)}")
        print(f"  Seed points detected: {len(result1['seed_points'])}")
        
        if metrics:
            print("\n  Image Quality Metrics:")
            print(f"    BBC: {metrics.get('bbc', 0):.4f}")
            print(f"    CNR: {metrics.get('cnr', 0):.4f}")
            print(f"    SNR: {metrics.get('snr', 0):.4f}")
            
            print("\n  Vessel Characteristics:")
            print(f"    Average Diameter: {metrics.get('diameter', 0):.4f} mm")
            print(f"    Total Length: {metrics.get('length', 0):.4f} mm")
            print(f"    Number of Branches: {metrics.get('branches', 0)}")
    
    return {
        'segmentation': result1,
        'regions': result2,
        'metrics': metrics
    }


def main(nrrd_path=None, use_synthetic=True, save_figures=True, output_dir='./output'):
    """
    Main function to run the complete pipeline.
    
    Parameters:
    -----------
    nrrd_path : str, optional
        Path to NRRD file. If None and use_synthetic=True, creates synthetic data.
    use_synthetic : bool
        Whether to use synthetic data if NRRD file not found
    save_figures : bool
        Whether to save figures to files
    output_dir : str
        Directory to save output figures
    """
    print("=" * 70)
    print("CEREBROVASCULAR SEGMENTATION - NRRD LOADING AND 3D VISUALIZATION")
    print("=" * 70)
    
    if save_figures:
        os.makedirs(output_dir, exist_ok=True)
        print(f"\nOutput directory: {output_dir}")
    
    print("\n[Step 1] Loading volume data...")
    
    if nrrd_path and os.path.exists(nrrd_path):
        try:
            volume, header, spacing = load_nrrd_volume(nrrd_path)
        except Exception as e:
            print(f"Error loading NRRD file: {e}")
            if use_synthetic:
                print("Falling back to synthetic data...")
                volume, spacing = create_synthetic_mra_volume(shape=(64, 64, 64))
            else:
                return None
    elif use_synthetic:
        print("No NRRD file provided. Creating synthetic MRA volume...")
        volume, spacing = create_synthetic_mra_volume(shape=(64, 64, 64))
    else:
        print("No NRRD file provided and synthetic data disabled.")
        return None
    
    print("\n[Step 2] Running segmentation pipeline...")
    results = run_segmentation_pipeline(volume, spacing)
    
    print("\n[Step 3] Creating visualizations...")
    
    print("  Creating pipeline intermediate variables visualization...")
    fig_intermediates = visualize_pipeline_intermediates(volume, results)
    if save_figures:
        fig_intermediates.savefig(os.path.join(output_dir, 'pipeline_intermediates.png'), 
                                  dpi=150, bbox_inches='tight')
        print(f"    Saved: {output_dir}/pipeline_intermediates.png")
    
    print("  Creating 3D intermediate steps visualization...")
    fig_3d_steps = visualize_3d_intermediate_steps(volume, results)
    if save_figures:
        fig_3d_steps.savefig(os.path.join(output_dir, '3d_intermediate_steps.png'), 
                            dpi=150, bbox_inches='tight')
        print(f"    Saved: {output_dir}/3d_intermediate_steps.png")
    
    print("  Creating 3D projection...")
    fig_3d = visualize_3d_projection(volume, results['segmentation']['segmentation'])
    if save_figures:
        fig_3d.savefig(os.path.join(output_dir, '3d_projection.png'), dpi=150, bbox_inches='tight')
        print(f"    Saved: {output_dir}/3d_projection.png")
    
    print("  Creating slice views...")
    fig_slices = visualize_slices(volume, results['segmentation']['segmentation'])
    if save_figures:
        fig_slices.savefig(os.path.join(output_dir, 'slice_views.png'), dpi=150, bbox_inches='tight')
        print(f"    Saved: {output_dir}/slice_views.png")
    
    print("  Creating MIP views...")
    fig_mip = visualize_mip(volume, results['segmentation']['segmentation'])
    if save_figures:
        fig_mip.savefig(os.path.join(output_dir, 'mip_views.png'), dpi=150, bbox_inches='tight')
        print(f"    Saved: {output_dir}/mip_views.png")
    
    print("\n[Step 4] Displaying results...")
    # plt.show()
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Cerebrovascular Segmentation from NRRD')
    parser.add_argument('--nrrd', type=str, default=None, 
                       help='Path to NRRD file (optional, will use synthetic data if not provided)')
    parser.add_argument('--no-synthetic', action='store_true',
                       help='Do not use synthetic data if NRRD file not found')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save figures to files')
    parser.add_argument('--output', type=str, default='./output',
                       help='Output directory for figures')
    
    args = parser.parse_args()
    args.nrrd=r"D:\cache\data\3T_only_n4_brain_extracted\2\cenglingge_7T.nrrd"
    import time
    time_start=time.time()
    results = main(
        nrrd_path=args.nrrd,
        use_synthetic=not args.no_synthetic,
        save_figures=not args.no_save,
        output_dir=args.output
    )
    time_end=time.time()
    print(f"Time cost: {time_end-time_start}")
