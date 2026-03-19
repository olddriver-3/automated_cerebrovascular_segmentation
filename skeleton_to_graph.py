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
from scipy.ndimage import convolve


def identify_nodes(skeleton):
    """
    识别骨架中的节点（端点和分支点）
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
        
    Returns:
    --------
    nodes : dict
        Dictionary with node coordinates as keys and node types as values
        Node types: 'endpoint' (neighbor_count == 1), 'branch_point' (neighbor_count >= 3)
    """
    kernel = np.ones((3, 3, 3))
    kernel[1, 1, 1] = 0
    
    neighbor_count = convolve(skeleton.astype(np.int32), kernel, mode='constant')
    
    endpoints = (skeleton == 1) & (neighbor_count == 1)
    branch_points = (skeleton == 1) & (neighbor_count >= 3)
    
    nodes = {}
    
    endpoint_coords = np.argwhere(endpoints)
    for coord in endpoint_coords:
        nodes[tuple(coord)] = 'endpoint'
    
    branch_coords = np.argwhere(branch_points)
    for coord in branch_coords:
        nodes[tuple(coord)] = 'branch_point'
    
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


def skeleton_to_graph(skeleton, voxel_size=(1.0, 1.0, 1.0)):
    """
    将3D血管骨骼转换为带权图结构
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
    voxel_size : tuple
        Voxel size in mm (z, y, x)
        
    Returns:
    --------
    graph : dict
        Graph structure containing:
        - 'nodes': dict of node coordinates and types
        - 'edges': list of weighted edges, each edge is (node1, node2, weight, path)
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
    for edge in edges:
        node1, node2, path = edge
        edge_key = tuple(sorted([node1, node2]))
        if edge_key not in edge_set:
            edge_set.add(edge_key)
            weight = compute_path_length(path, voxel_size)
            unique_edges.append((node1, node2, weight, path))
    
    adjacency = defaultdict(list)
    for node1, node2, weight, path in unique_edges:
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


def compute_graph_statistics(skeleton, voxel_size=(1.0, 1.0, 1.0)):
    """
    计算骨骼图的统计信息
    
    Parameters:
    -----------
    skeleton : ndarray
        3D binary skeleton array
    voxel_size : tuple
        Voxel size in mm (z, y, x)
        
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
    """
    graph = skeleton_to_graph(skeleton, voxel_size)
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
    
    return {
        'num_nodes': int(len(nodes)),
        'num_endpoints': int(num_endpoints),
        'num_branch_points': int(num_branch_points),
        'num_edges': int(len(edges)),
        'total_edge_length': total_edge_length,
        'avg_edge_length': avg_edge_length,
        'avg_degree': float(avg_degree)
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
