"""
3D Vessel Skeleton to Graph Conversion Algorithm

This module converts a 3D vessel skeleton to a graph structure where:
- Nodes represent endpoints and branch points
- Edges represent vessel segments connecting nodes

Input: 3D skeleton binary array
Output: Graph structure with nodes and edges
"""

import numpy as np
from collections import defaultdict
from scipy.ndimage import convolve, binary_dilation, label


def identify_nodes(skeleton):
    """
    识别骨架中的节点（端点和分支点）
    
    使用6-连通性分析26邻域的连通域数量：
    - 连通域数量 = 1：端点（路径终点，只有一个方向有血管）
    - 连通域数量 = 2：路径点（直线或曲线上的点，不记录）
    - 连通域数量 >= 3：分支点
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
        
    Returns:
    --------
    nodes : dict
        Dictionary with node coordinates as keys and node types as values
        Node types: 'endpoint', 'branch_point'
    """
    structure_6 = np.zeros((3, 3, 3), dtype=np.int8)
    structure_6[1, 1, 0] = 1
    structure_6[1, 1, 2] = 1
    structure_6[1, 0, 1] = 1
    structure_6[1, 2, 1] = 1
    structure_6[0, 1, 1] = 1
    structure_6[2, 1, 1] = 1
    
    skeleton_points = np.argwhere(skeleton == 1)
    
    nodes = {}
    
    for point in skeleton_points:
        z, y, x = point
        
        z_min, z_max = max(0, z - 1), min(skeleton.shape[0], z + 2)
        y_min, y_max = max(0, y - 1), min(skeleton.shape[1], y + 2)
        x_min, x_max = max(0, x - 1), min(skeleton.shape[2], x + 2)
        
        neighborhood = skeleton[z_min:z_max, y_min:y_max, x_min:x_max].copy()
        
        local_z = z - z_min
        local_y = y - y_min
        local_x = x - x_min
        
        if neighborhood[local_z, local_y, local_x] == 1:
            neighborhood[local_z, local_y, local_x] = 0
        
        if np.sum(neighborhood) == 0:
            nodes[tuple(point)] = 'endpoint'
            continue
        
        labeled_array, num_components = label(neighborhood, structure=structure_6)
        
        if num_components == 1:
            nodes[tuple(point)] = 'endpoint'
        elif num_components == 2:
            pass
        elif num_components >= 3:
            nodes[tuple(point)] = 'branch_point'
    
    return nodes


def get_neighbors(coord, shape):
    """
    获取3D坐标的所有26邻域坐标
    
    Parameters:
    -----------
    coord : tuple
        3D coordinate (z, y, x)
    shape : tuple
        Shape of the 3D array
        
    Returns:
    --------
    neighbors : list
        List of valid neighbor coordinates
    """
    z, y, x = coord
    neighbors = []
    
    for dz in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                nz, ny, nx = z + dz, y + dy, x + dx
                if 0 <= nz < shape[0] and 0 <= ny < shape[1] and 0 <= nx < shape[2]:
                    neighbors.append((nz, ny, nx))
    
    return neighbors


def compute_path_length(path, voxel_size=(1.0, 1.0, 1.0)):
    """
    计算路径的物理长度
    
    Parameters:
    -----------
    path : list
        List of 3D coordinates
    voxel_size : tuple
        Voxel size in mm (z, y, x)
        
    Returns:
    --------
    length : float
        Path length in mm
    """
    if len(path) < 2:
        return 0.0
    
    length = 0.0
    for i in range(1, len(path)):
        dz = (path[i][0] - path[i-1][0]) * voxel_size[0]
        dy = (path[i][1] - path[i-1][1]) * voxel_size[1]
        dx = (path[i][2] - path[i-1][2]) * voxel_size[2]
        length += np.sqrt(dz**2 + dy**2 + dx**2)
    
    return length


def compute_dice(mask1, mask2):
    """
    计算两个二值掩码的Dice系数
    
    Parameters:
    -----------
    mask1, mask2 : ndarray
        Binary masks
        
    Returns:
    --------
    dice : float
        Dice coefficient
    """
    intersection = np.sum(mask1 & mask2)
    total = np.sum(mask1) + np.sum(mask2)
    if total == 0:
        return 0.0
    return 2.0 * intersection / total


def compute_edge_radius(segmentation, path, voxel_size=(1.0, 1.0, 1.0), max_iterations=50, padding=5):
    """
    计算边的平均半径
    
    使用形态学膨胀方法：对骨骼路径不断膨胀，每次膨胀后计算与血管分割的Dice系数，
    取Dice系数首次达到峰值时的膨胀体作为此血管段的路径体积，进而计算半径。
    
    优化：先裁剪出包含血管段的patch，在patch上进行计算以减少时间消耗。
    
    Parameters:
    -----------
    segmentation : ndarray
        Binary vessel segmentation
    path : list
        List of 3D coordinates representing the edge path
    voxel_size : tuple
        Voxel size in mm (z, y, x)
    max_iterations : int
        Maximum number of dilation iterations
    padding : int
        Padding size around the bounding box (default: 5)
        
    Returns:
    --------
    radius : float
        Average radius of the edge in mm
    """
    if len(path) < 2:
        return 0.0
    
    path_length = compute_path_length(path, voxel_size)
    if path_length == 0:
        return 0.0
    
    path_coords = np.array(path)
    z_min, z_max = int(path_coords[:, 0].min()), int(path_coords[:, 0].max())
    y_min, y_max = int(path_coords[:, 1].min()), int(path_coords[:, 1].max())
    x_min, x_max = int(path_coords[:, 2].min()), int(path_coords[:, 2].max())
    
    z_min = max(0, z_min - padding)
    z_max = min(segmentation.shape[0] - 1, z_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(segmentation.shape[1] - 1, y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(segmentation.shape[2] - 1, x_max + padding)
    
    patch_segmentation = segmentation[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    
    path_mask = np.zeros_like(patch_segmentation, dtype=np.uint8)
    for coord in path:
        local_z = coord[0] - z_min
        local_y = coord[1] - y_min
        local_x = coord[2] - x_min
        if 0 <= local_z < patch_segmentation.shape[0] and \
           0 <= local_y < patch_segmentation.shape[1] and \
           0 <= local_x < patch_segmentation.shape[2]:
            path_mask[local_z, local_y, local_x] = 1
    
    if np.sum(path_mask) == 0:
        return 0.0
    
    structure = np.ones((3, 3, 3), dtype=np.int8)
    
    best_dice = 0.0
    best_volume = np.sum(path_mask)
    prev_dice = 0.0
    
    current_mask = path_mask.copy()
    
    for iteration in range(max_iterations):
        dilated_mask = binary_dilation(current_mask, structure=structure, iterations=1)
        
        dice = compute_dice(dilated_mask.astype(np.uint8), patch_segmentation)
        
        dilated_volume = np.sum(dilated_mask)
        
        if dice > best_dice:
            best_dice = dice
            best_volume = dilated_volume
        
        if dice < prev_dice and prev_dice >= best_dice:
            break
        
        prev_dice = dice
        current_mask = dilated_mask.astype(np.uint8)
        
        if np.sum(current_mask & patch_segmentation) == np.sum(patch_segmentation):
            break
    
    voxel_volume = voxel_size[0] * voxel_size[1] * voxel_size[2]
    path_volume_mm3 = best_volume * voxel_volume
    
    radius = np.sqrt(path_volume_mm3 / (np.pi * path_length))
    
    return radius


def trace_edge(skeleton, start, nodes, visited_edges):
    """
    从起始节点追踪边直到到达另一个节点
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
    start : tuple
        Starting node coordinate
    nodes : dict
        Dictionary of all nodes
    visited_edges : set
        Set of visited edge starting points
        
    Returns:
    --------
    edge : tuple or None
        (start_node, end_node, path) or None if no valid edge found
    """
    shape = skeleton.shape
    
    start_neighbors = get_neighbors(start, shape)
    skeleton_neighbors = [n for n in start_neighbors if skeleton[n] == 1]
    
    for first_point in skeleton_neighbors:
        if first_point in visited_edges:
            continue
        
        path = [start, first_point]
        current = first_point
        
        while True:
            if current in nodes and current != start:
                visited_edges.add(first_point)
                return (start, current, path)
            
            neighbors = get_neighbors(current, shape)
            skeleton_neighbors_current = [n for n in neighbors if skeleton[n] == 1]
            
            next_points = [n for n in skeleton_neighbors_current if n not in path]
            
            if len(next_points) == 0:
                break
            
            next_point = next_points[0]
            path.append(next_point)
            current = next_point
    
    return None


def skeleton_to_graph(skeleton, voxel_size=(1.0, 1.0, 1.0), segmentation=None):
    """
    将3D血管骨骼转换为带权图结构
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
    voxel_size : tuple
        Voxel size in mm (z, y, x)
    segmentation : ndarray, optional
        Binary vessel segmentation for computing edge radii
        
    Returns:
    --------
    graph : dict
        Graph structure containing:
        - 'nodes': dict of node coordinates and types
        - 'edges': list of weighted edges, each edge is (node1, node2, weight, path, radius)
        - 'adjacency': adjacency list with weights {node: [(neighbor, weight), ...]}
    """
    nodes = identify_nodes(skeleton)
    
    edges = []
    visited_edges = set()
    
    for node_coord in nodes:
        edge = trace_edge(skeleton, node_coord, nodes, visited_edges)
        while edge is not None:
            edges.append(edge)
            edge = trace_edge(skeleton, node_coord, nodes, visited_edges)
    
    unique_edges = []
    edge_set = set()
    print(f"found {len(edges)} edges")
    for edge in edges:
        node1, node2, path = edge
        edge_key = tuple(sorted([node1, node2]))
        if edge_key not in edge_set:
            edge_set.add(edge_key)
            weight = compute_path_length(path, voxel_size)
            if segmentation is not None:
                radius = compute_edge_radius(segmentation, path, voxel_size)
            else:
                radius = 0.0
            unique_edges.append((node1, node2, weight, path, radius))
    
    adjacency = defaultdict(list)
    for node1, node2, weight, path, radius in unique_edges:
        adjacency[node1].append((node2, weight))
        adjacency[node2].append((node1, weight))
    
    return {
        'nodes': nodes,
        'edges': unique_edges,
        'adjacency': dict(adjacency)
    }


def compute_edges_number(skeleton):
    """
    计算血管骨骼对应图的边的数量
    
    这是 compute_branches_number 的改进版本，
    通过构建图结构来准确计算边的数量
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
        
    Returns:
    --------
    num_edges : int
        Number of edges in the skeleton graph
    """
    graph = skeleton_to_graph(skeleton)
    return len(graph['edges'])


def compute_graph_statistics(skeleton, voxel_size=(1.0, 1.0, 1.0), segmentation=None):
    """
    计算骨骼图的统计信息
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
    voxel_size : tuple
        Voxel size in mm (z, y, x)
    segmentation : ndarray, optional
        Binary vessel segmentation for computing edge radii
        
    Returns:
    --------
    stats : dict
        Statistics including:
        - num_nodes: total number of nodes
        - num_endpoints: number of endpoints
        - num_branch_points: number of branch points
        - num_edges: number of edges
        - total_edge_length: total length of all edges in mm
        - avg_edge_length: average edge length in mm
        - avg_degree: average node degree
        - edge_radii: list of edge radii in mm
        - avg_radius: average edge radius in mm
    """
    graph = skeleton_to_graph(skeleton, voxel_size, segmentation)
    nodes = graph['nodes']
    edges = graph['edges']
    
    num_endpoints = sum(1 for t in nodes.values() if t == 'endpoint')
    num_branch_points = sum(1 for t in nodes.values() if t == 'branch_point')
    
    adjacency = graph['adjacency']
    degrees = [len(adjacency.get(node, [])) for node in nodes]
    avg_degree = np.mean(degrees) if degrees else 0
    
    edge_lengths = [edge[2] for edge in edges]
    total_edge_length = float(sum(edge_lengths))
    avg_edge_length = float(np.mean(edge_lengths)) if edge_lengths else 0.0
    
    edge_radii = [edge[4] for edge in edges]
    avg_radius = float(np.mean(edge_radii)) if edge_radii else 0.0
    
    if edge_radii:
        sorted_radii = np.sort(edge_radii)
        n = len(sorted_radii)
        n_10pct = max(1, int(np.ceil(n * 0.1)))
        
        min_10pct_radii = sorted_radii[:n_10pct]
        max_10pct_radii = sorted_radii[-n_10pct:]
        
        min_10pct_avg_radius = float(np.mean(min_10pct_radii))
        max_10pct_avg_radius = float(np.mean(max_10pct_radii))
    else:
        min_10pct_avg_radius = 0.0
        max_10pct_avg_radius = 0.0
    
    return {
        'num_nodes': int(len(nodes)),
        'num_endpoints': int(num_endpoints),
        'num_branch_points': int(num_branch_points),
        'num_edges': int(len(edges)),
        'total_edge_length': total_edge_length,
        'avg_edge_length': avg_edge_length,
        'avg_degree': float(avg_degree),
        'edge_radii': edge_radii,
        'avg_radius': avg_radius,
        'min_10pct_avg_radius_mm': min_10pct_avg_radius,
        'max_10pct_avg_radius_mm': max_10pct_avg_radius
    }


def compute_small_vessel_metrics(graph, voxel_size=(1.0, 1.0, 1.0), radius_threshold=0.64):
    """
    计算平均半径小于指定阈值的血管的总体积和表面积
    
    Parameters:
    -----------
    graph : dict
        Graph structure from skeleton_to_graph
    voxel_size : tuple
        Voxel size in mm (z, y, x)
    radius_threshold : float
        Radius threshold in mm (default: 0.64 mm)
        
    Returns:
    --------
    metrics : dict
        Dictionary containing:
        - small_vessel_volume_mm3: total volume of small vessels in mm³
        - small_vessel_surface_mm2: total surface area of small vessels in mm²
        - small_vessel_length_mm: total length of small vessels in mm
        - num_small_vessel_edges: number of small vessel edges
    """
    edges = graph['edges']
    
    small_vessel_length = 0.0
    small_vessel_volume = 0.0
    small_vessel_surface = 0.0
    num_small_edges = 0
    
    for edge in edges:
        node1, node2, weight, path, radius = edge
        if radius < radius_threshold and radius > 0:
            small_vessel_length += weight
            small_vessel_volume += np.pi * (radius ** 2) * weight
            small_vessel_surface += 2 * np.pi * radius * weight
            num_small_edges += 1
    
    return {
        'small_vessel_volume_mm3': float(small_vessel_volume),
        'small_vessel_surface_mm2': float(small_vessel_surface),
        'small_vessel_length_mm': float(small_vessel_length),
        'num_small_vessel_edges': int(num_small_edges)
    }


def compute_radius_distribution(graph, voxel_size=(1.0, 1.0, 1.0), num_bins=50):
    """
    计算血管平均半径的分布情况
    
    Parameters:
    -----------
    graph : dict
        Graph structure from skeleton_to_graph
    voxel_size : tuple
        Voxel size in mm (z, y, x)
    num_bins : int
        Number of bins for histogram
        
    Returns:
    --------
    distribution : dict
        Dictionary containing:
        - radii: list of all edge radii in mm
        - bin_edges: bin edges for histogram
        - bin_centers: bin centers for histogram
        - counts: count of edges in each bin
        - probabilities: probability density (normalized counts)
    """
    edges = graph['edges']
    radii = np.array([edge[4] for edge in edges if edge[4] > 0])
    
    if len(radii) == 0:
        return {
            'radii': [],
            'bin_edges': [],
            'bin_centers': [],
            'counts': [],
            'probabilities': []
        }
    
    counts, bin_edges = np.histogram(radii, bins=num_bins, density=False)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    total = len(radii)
    probabilities = counts / total
    
    return {
        'radii': radii.tolist(),
        'bin_edges': bin_edges.tolist(),
        'bin_centers': bin_centers.tolist(),
        'counts': counts.tolist(),
        'probabilities': probabilities.tolist()
    }


if __name__ == "__main__":
    print("3D Skeleton to Graph Conversion Module")
    print("=" * 60)
    print("\nThis module provides:")
    print("  - skeleton_to_graph(): Convert 3D skeleton to graph structure")
    print("  - compute_edges_number(): Count number of edges in skeleton graph")
    print("  - compute_graph_statistics(): Get comprehensive graph statistics")
    print("\nUsage:")
    print("  from skeleton_to_graph import skeleton_to_graph, compute_edges_number")
    print("  graph = skeleton_to_graph(skeleton)")
    print("  num_edges = compute_edges_number(skeleton)")
