"""
Cerebrovascular Segmentation Pipeline

This pipeline processes TOF-MRA images (nii.gz files) and outputs:
- Segmentation mask
- Vessel skeleton
- Skeleton graph with weighted edges
- Quality metrics (BBC, CNR, SNR)
"""

import os
import json
import numpy as np
from pathlib import Path


def load_nifti(file_path):
    """
    加载NIfTI格式文件
    
    Parameters:
    -----------
    file_path : str
        Path to .nii or .nii.gz file
        
    Returns:
    --------
    data : ndarray
        Image data array
    affine : ndarray
        Affine transformation matrix
    voxel_size : tuple
        Voxel size in mm
    """
    try:
        import nibabel as nib
    except ImportError:
        raise ImportError("nibabel is required. Install with: pip install nibabel")
    
    img = nib.load(file_path)
    data = img.get_fdata()
    affine = img.affine
    voxel_size = img.header.get_zooms()[:3]
    
    return data, affine, voxel_size


def save_nifti(data, affine, output_path):
    """
    保存NIfTI格式文件
    
    Parameters:
    -----------
    data : ndarray
        Image data array
    affine : ndarray
        Affine transformation matrix
    output_path : str
        Output file path
    """
    try:
        import nibabel as nib
    except ImportError:
        raise ImportError("nibabel is required. Install with: pip install nibabel")
    
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    nib.save(img, output_path)


def save_graph_json(graph, output_path):
    """
    将图结构保存为JSON格式（节点信息 + 稀疏矩阵边）
    
    Parameters:
    -----------
    graph : dict
        Graph structure from skeleton_to_graph
    output_path : str
        Output file path
    """
    nodes = graph['nodes']
    edges = graph['edges']
    
    node_list = list(nodes.keys())
    node_index_map = {coord: idx for idx, coord in enumerate(node_list)}
    
    num_nodes = len(node_list)
    
    node_coords = [[int(c) for c in coord] for coord in node_list]
    node_types = [nodes[coord] for coord in node_list]
    
    sparse_edges = []
    for edge in edges:
        node1, node2, weight, path = edge
        idx1 = node_index_map[node1]
        idx2 = node_index_map[node2]
        sparse_edges.append({
            'source': int(idx1),
            'target': int(idx2),
            'weight': float(weight)
        })
    
    graph_json = {
        'nodes': {
            'num_nodes': num_nodes,
            'coordinates': node_coords,
            'types': node_types
        },
        'edges': {
            'format': 'COO',
            'num_edges': len(edges),
            'sparse_matrix': sparse_edges
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_json, f, indent=2, ensure_ascii=False)


def process_single_file(input_path, output_dir, verbose=True):
    """
    处理单个NIfTI文件
    
    Parameters:
    -----------
    input_path : str
        Path to input .nii.gz file
    output_dir : str
        Output directory path
    verbose : bool
        Print progress information
        
    Returns:
    --------
    results : dict
        Processing results including metrics and output paths
    """
    from cerebrovascular_segmentation import (
        algorithm1_cerebrovascular_segmentation,
        algorithm2_non_vascular_segmentation,
        compute_bbc, compute_cnr, compute_snr
    )
    from skeleton_to_graph import skeleton_to_graph, compute_graph_statistics
    
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = input_path.stem
    if base_name.endswith('.nii'):
        base_name = base_name[:-4]
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Processing: {input_path.name}")
        print(f"{'='*60}")
    
    if verbose:
        print("Loading NIfTI file...")
    mra_image, affine, voxel_size = load_nifti(str(input_path))
    
    if verbose:
        print(f"  Image shape: {mra_image.shape}")
        print(f"  Voxel size: {voxel_size} mm")
    
    if verbose:
        print("\nRunning Algorithm 1: Cerebrovascular Segmentation...")
    algo1_results = algorithm1_cerebrovascular_segmentation(
        mra_image
    )
    
    if verbose:
        print("\nRunning Algorithm 2: Non-vascular Segmentation...")
    algo2_results = algorithm2_non_vascular_segmentation(
        mra_image, algo1_results['segmentation']
    )
    
    vessel_region = algo1_results['segmentation']
    non_vessel_tissue = algo2_results['non_vessel_brain_tissue']
    noise_region = algo2_results['noise_region']
    skeleton = algo1_results['skeleton']
    
    image_normalized = mra_image.astype(np.float32)
    if np.max(image_normalized) > 1:
        image_normalized = (image_normalized - np.min(image_normalized)) / \
                          (np.max(image_normalized) - np.min(image_normalized))
    
    signal_vessel = image_normalized[vessel_region == 1]
    signal_non_vessel = image_normalized[non_vessel_tissue == 1]
    noise = image_normalized[noise_region == 1]
    
    if len(signal_vessel) > 0 and len(signal_non_vessel) > 0 and len(noise) > 0:
        bbc = compute_bbc(signal_vessel, signal_non_vessel)
        cnr = compute_cnr(signal_vessel, signal_non_vessel, noise)
        snr = compute_snr(signal_vessel, noise)
    else:
        bbc, cnr, snr = 0.0, 0.0, 0.0
        if verbose:
            print("Warning: Empty regions detected, metrics set to 0")
    
    if verbose:
        print("\nConverting skeleton to graph...")
    graph = skeleton_to_graph(skeleton, voxel_size)
    graph_stats = compute_graph_statistics(skeleton, voxel_size)
    
    if verbose:
        print("\nSaving outputs...")
    
    mask_path = output_dir / f"{base_name}_segmentation_mask.nii.gz"
    save_nifti(vessel_region.astype(np.float32), affine, str(mask_path))
    if verbose:
        print(f"  Saved segmentation mask: {mask_path}")
    
    skeleton_path = output_dir / f"{base_name}_skeleton.nii.gz"
    save_nifti(skeleton.astype(np.float32), affine, str(skeleton_path))
    if verbose:
        print(f"  Saved skeleton: {skeleton_path}")
    
    graph_path = output_dir / f"{base_name}_graph.json"
    save_graph_json(graph, str(graph_path))
    if verbose:
        print(f"  Saved graph: {graph_path}")
    
    metrics = {
        'file_name': input_path.name,
        'image_shape': [int(s) for s in mra_image.shape],
        'voxel_size_mm': [float(v) for v in voxel_size],
        'quality_metrics': {
            'bbc': float(bbc),
            'cnr': float(cnr),
            'snr': float(snr)
        },
        'vessel_metrics': {
            'vessel_voxels': int(np.sum(vessel_region)),
            'skeleton_voxels': int(np.sum(skeleton))
        },
        'graph_metrics': {
            'num_nodes': int(graph_stats['num_nodes']),
            'num_endpoints': int(graph_stats['num_endpoints']),
            'num_branch_points': int(graph_stats['num_branch_points']),
            'num_edges': int(graph_stats['num_edges']),
            'total_edge_length_mm': float(graph_stats['total_edge_length']),
            'avg_edge_length_mm': float(graph_stats['avg_edge_length']),
            'avg_degree': float(graph_stats['avg_degree'])
        }
    }
    
    metrics_path = output_dir / f"{base_name}_metrics.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    if verbose:
        print(f"  Saved metrics: {metrics_path}")
    
    if verbose:
        print(f"\n{'='*60}")
        print("Results Summary:")
        print(f"{'='*60}")
        print(f"Quality Metrics:")
        print(f"  BBC: {bbc:.4f}")
        print(f"  CNR: {cnr:.4f}")
        print(f"  SNR: {snr:.4f}")
        print(f"\nGraph Statistics:")
        print(f"  Nodes: {graph_stats['num_nodes']}")
        print(f"  Edges: {graph_stats['num_edges']}")
        print(f"  Total edge length: {graph_stats['total_edge_length']:.2f} mm")
        print(f"{'='*60}\n")
    
    return {
        'input_path': str(input_path),
        'output_dir': str(output_dir),
        'mask_path': str(mask_path),
        'skeleton_path': str(skeleton_path),
        'graph_path': str(graph_path),
        'metrics_path': str(metrics_path),
        'metrics': metrics
    }


def run_pipeline(input_path, output_dir, verbose=True):
    """
    运行脑血管分割pipeline
    
    Parameters:
    -----------
    input_path : str
        Path to input .nii.gz file or folder containing .nii.gz files
    output_dir : str
        Output directory path
    verbose : bool
        Print progress information
        
    Returns:
    --------
    results : list
        List of processing results for each file
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    
    if input_path.is_file():
        if not str(input_path).endswith(('.nii', '.nii.gz', '.nrrd')):
            raise ValueError(f"Unsupported file format: {input_path}")
        
        return [process_single_file(input_path, output_dir, verbose)]
    
    elif input_path.is_dir():
        nii_files = list(input_path.glob("*.nii.gz")) + \
                   list(input_path.glob("*.nii")) + \
                   list(input_path.glob("*.nrrd"))
        
        if len(nii_files) == 0:
            raise ValueError(f"No NIfTI files found in: {input_path}")
        
        if verbose:
            print(f"\nFound {len(nii_files)} files to process")
        
        results = []
        for i, nii_file in enumerate(nii_files):
            if verbose:
                print(f"\n[{i+1}/{len(nii_files)}] Processing: {nii_file.name}")
            
            file_output_dir = output_dir / nii_file.stem
            if file_output_dir.suffix == '.nii':
                file_output_dir = output_dir / file_output_dir.stem
            
            result = process_single_file(nii_file, file_output_dir, verbose)
            results.append(result)
        
        summary_path = output_dir / "pipeline_summary.json"
        summary = {
            'total_files': int(len(results)),
            'files_processed': [r['input_path'] for r in results],
            'aggregate_metrics': {
                'mean_bbc': float(np.mean([r['metrics']['quality_metrics']['bbc'] for r in results])),
                'mean_cnr': float(np.mean([r['metrics']['quality_metrics']['cnr'] for r in results])),
                'mean_snr': float(np.mean([r['metrics']['quality_metrics']['snr'] for r in results])),
                'total_edges': int(sum(r['metrics']['graph_metrics']['num_edges'] for r in results)),
                'total_edge_length_mm': float(sum(r['metrics']['graph_metrics']['total_edge_length_mm'] for r in results))
            }
        }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        if verbose:
            print(f"\n{'='*60}")
            print("Pipeline Complete!")
            print(f"{'='*60}")
            print(f"Total files processed: {len(results)}")
            print(f"Summary saved to: {summary_path}")
            print(f"\nAggregate Metrics:")
            print(f"  Mean BBC: {summary['aggregate_metrics']['mean_bbc']:.4f}")
            print(f"  Mean CNR: {summary['aggregate_metrics']['mean_cnr']:.4f}")
            print(f"  Mean SNR: {summary['aggregate_metrics']['mean_snr']:.4f}")
            print(f"{'='*60}\n")
        
        return results
    
    else:
        raise ValueError(f"Input path does not exist: {input_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Cerebrovascular Segmentation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py input.nii.gz output/
  python pipeline.py test_data test_output
        """
    )
    
    parser.add_argument('input', type=str, default="test_data", help='Input NIfTI file or folder')
    parser.add_argument('output', type=str, default="test_output", help='Output directory')
    parser.add_argument('--quiet', action='store_true', default=True, help='Suppress verbose output')
    
    args = parser.parse_args()


    run_pipeline(args.input, args.output, verbose=not args.quiet)
