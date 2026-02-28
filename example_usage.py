"""
Example script demonstrating the use of cerebrovascular segmentation algorithms.

This script shows how to:
1. Load TOF-MRA data
2. Run Algorithm 1 for cerebrovascular segmentation
3. Run Algorithm 2 for non-vascular brain tissue and noise segmentation
4. Compute image quality metrics

Reference:
    J. Liu, F. Chen, X. Wang, X. Zhang, K. Sun, R. Xue, et al.,
    "A comparative analysis framework of 3T and 7T TOF-MRA based on automated 
    cerebrovascular segmentation," Computerized Medical Imaging and Graphics, 
    vol. 89, p. 101830, 2021.
    DOI: https://doi.org/10.1016/j.compmedimag.2020.101830
"""

import numpy as np

from cerebrovascular_segmentation import (
    algorithm1_cerebrovascular_segmentation,
    algorithm2_non_vascular_segmentation,
    run_complete_pipeline,
    compute_bbc,
    compute_cnr,
    compute_snr,
    compute_vessel_diameter,
    compute_vessel_length,
    compute_branches_number
)


def create_synthetic_mra_data(shape=(64, 64, 64)):
    """
    Create synthetic MRA-like data for testing purposes.
    
    Parameters
    ----------
    shape : tuple
        Shape of the synthetic volume
        
    Returns
    -------
    mra_data : ndarray
        Synthetic MRA-like volume with vessel-like structures
    """
    mra_data = np.random.rand(*shape) * 0.2
    
    center = np.array(shape) // 2
    
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                dist_from_center = np.sqrt((i - center[0])**2 + 
                                          (j - center[1])**2 + 
                                          (k - center[2])**2)
                
                if dist_from_center < min(shape) // 3:
                    mra_data[i, j, k] += 0.3
    
    for t in np.linspace(0, 2*np.pi, 20):
        for r in np.linspace(0, min(shape)//4, 30):
            x = int(center[2] + r * np.cos(t))
            y = int(center[1] + r * np.sin(t))
            z = int(center[0])
            
            if 0 <= x < shape[2] and 0 <= y < shape[1]:
                mra_data[z, y, x] += 0.5 + np.random.rand() * 0.2
    
    for i in range(shape[0]//4, 3*shape[0]//4, 2):
        for j in range(shape[1]//4, 3*shape[1]//4, 2):
            mra_data[i, j, shape[2]//2] += 0.4
    
    mra_data = np.clip(mra_data, 0, 1)
    
    return mra_data


def example_basic_usage():
    """
    Basic usage example demonstrating Algorithm 1 and Algorithm 2.
    """
    print("\n" + "=" * 70)
    print("Example 1: Basic Usage")
    print("=" * 70)
    
    print("\nCreating synthetic MRA data...")
    mra_data = create_synthetic_mra_data(shape=(64, 64, 64))
    print(f"Data shape: {mra_data.shape}")
    print(f"Data range: [{mra_data.min():.3f}, {mra_data.max():.3f}]")
    
    print("\nRunning Algorithm 1: Cerebrovascular Segmentation...")
    result1 = algorithm1_cerebrovascular_segmentation(
        mra_data,
        denoise=True,
        sigmas=[1.0, 2.0],
        tau=0.5,
        threshold=0.3,
        min_skeleton_area=10,
        region_threshold_low=0.1,
        enhancement_method='improved',
        verbose=True
    )
    
    print("\nRunning Algorithm 2: Non-vascular Brain Tissue and Noise Segmentation...")
    result2 = algorithm2_non_vascular_segmentation(
        mra_data,
        result1['segmentation'],
        brain_threshold_low=0.1,
        brain_threshold_high=0.9,
        verbose=True
    )
    
    return result1, result2


def example_complete_pipeline():
    """
    Complete pipeline example with automatic metric computation.
    """
    print("\n" + "=" * 70)
    print("Example 2: Complete Pipeline")
    print("=" * 70)
    
    print("\nCreating synthetic MRA data...")
    mra_data = create_synthetic_mra_data(shape=(64, 64, 64))
    
    voxel_size = (0.5, 0.5, 0.5)
    
    results = run_complete_pipeline(mra_data, voxel_size=voxel_size, verbose=True)
    
    return results


def example_custom_parameters():
    """
    Custom parameters example showing different enhancement methods.
    """
    print("\n" + "=" * 70)
    print("Example 3: Custom Parameters")
    print("=" * 70)
    
    mra_data = create_synthetic_mra_data(shape=(64, 64, 64))
    
    print("\nRunning with custom parameters...")
    print("  - Using Frangi enhancement method")
    print("  - Custom scale parameters: [0.5, 1.0, 1.5, 2.0]")
    print("  - Custom tau: 0.3")
    
    result = algorithm1_cerebrovascular_segmentation(
        mra_data,
        denoise=False,
        sigmas=[0.5, 1.0, 1.5, 2.0],
        tau=0.3,
        threshold=0.4,
        min_skeleton_area=15,
        region_threshold_low=0.15,
        enhancement_method='frangi',
        verbose=True
    )
    
    return result


def example_compute_metrics():
    """
    Image quality metrics computation example.
    """
    print("\n" + "=" * 70)
    print("Example 4: Computing Image Quality Metrics")
    print("=" * 70)
    
    mra_data = create_synthetic_mra_data(shape=(64, 64, 64))
    
    result1 = algorithm1_cerebrovascular_segmentation(
        mra_data, verbose=False
    )
    
    result2 = algorithm2_non_vascular_segmentation(
        mra_data, result1['segmentation'], verbose=False
    )
    
    vessel_region = result1['segmentation']
    non_vessel_tissue = result2['non_vessel_brain_tissue']
    noise_region = result2['noise_region']
    skeleton = result1['skeleton']
    
    signal_vessel = mra_data[vessel_region == 1]
    signal_non_vessel = mra_data[non_vessel_tissue == 1]
    noise = mra_data[noise_region == 1]
    
    print("\nComputing metrics...")
    
    if len(signal_vessel) > 0 and len(signal_non_vessel) > 0 and len(noise) > 0:
        bbc = compute_bbc(signal_vessel, signal_non_vessel)
        cnr = compute_cnr(signal_vessel, signal_non_vessel, noise)
        snr = compute_snr(signal_vessel, noise)
        
        print(f"\nImage Quality Metrics:")
        print(f"  BBC (Blood-to-Background Contrast): {bbc:.4f}")
        print(f"  CNR (Contrast-to-Noise Ratio): {cnr:.4f}")
        print(f"  SNR (Signal-to-Noise Ratio): {snr:.4f}")
    else:
        print("  Warning: Not enough voxels in one or more regions")
    
    voxel_size = (0.5, 0.5, 0.5)
    diameter = compute_vessel_diameter(vessel_region, skeleton, voxel_size)
    length = compute_vessel_length(skeleton, voxel_size)
    branches = compute_branches_number(skeleton)
    
    print(f"\nVessel Characteristics:")
    print(f"  Average Diameter: {diameter:.4f} mm")
    print(f"  Total Length: {length:.4f} mm")
    print(f"  Number of Branches: {branches}")


def example_load_nifti_file():
    """
    Example showing how to load and process NIfTI files.
    """
    print("\n" + "=" * 70)
    print("Example 5: Loading NIfTI File")
    print("=" * 70)
    
    print("""
To load a NIfTI file and run the segmentation, use the following code:

    import nibabel as nib
    import numpy as np
    
    from cerebrovascular_segmentation import run_complete_pipeline
    
    nifti_path = 'path/to/your/mra_data.nii.gz'
    nii = nib.load(nifti_path)
    mra_data = nii.get_fdata()
    
    voxel_size = nii.header.get_zooms()[:3]
    
    results = run_complete_pipeline(mra_data, voxel_size=voxel_size)
    
    segmentation_nii = nib.Nifti1Image(
        results['segmentation']['segmentation'].astype(np.float32),
        nii.affine
    )
    nib.save(segmentation_nii, 'segmentation_output.nii.gz')

Install nibabel with: pip install nibabel
""")


def example_load_nrrd_file():
    """
    Example showing how to load and process NRRD files.
    """
    print("\n" + "=" * 70)
    print("Example 6: Loading NRRD File")
    print("=" * 70)
    
    print("""
To load a NRRD file and run the segmentation, use the following code:

    import nrrd
    import numpy as np
    
    from cerebrovascular_segmentation import run_complete_pipeline
    
    nrrd_path = 'path/to/your/mra_data.nrrd'
    mra_data, header = nrrd.read(nrrd_path)
    
    voxel_size = header.get('space directions', None)
    if voxel_size is not None:
        voxel_size = tuple(np.abs(np.diag(voxel_size)))
    else:
        voxel_size = (1.0, 1.0, 1.0)
    
    results = run_complete_pipeline(mra_data, voxel_size=voxel_size)
    
    segmentation = results['segmentation']['segmentation']
    nrrd.write('segmentation_output.nrrd', segmentation.astype(np.uint8))

Install pynrrd with: pip install pynrrd
""")


def main():
    """
    Main function - run all examples.
    """
    print("\n" + "=" * 70)
    print("CEREBROVASCULAR SEGMENTATION ALGORITHMS - EXAMPLES")
    print("=" * 70)
    print("\nReference:")
    print("  J. Liu, F. Chen, X. Wang, et al.")
    print("  Computerized Medical Imaging and Graphics 89 (2021) 101830")
    print("  DOI: https://doi.org/10.1016/j.compmedimag.2020.101830")
    print("=" * 70)
    
    example_basic_usage()
    
    example_complete_pipeline()
    
    example_custom_parameters()
    
    example_compute_metrics()
    
    example_load_nifti_file()
    
    example_load_nrrd_file()
    
    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
