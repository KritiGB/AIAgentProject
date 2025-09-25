import heapq
from collections import deque
import time

def load_grid(filename):
    print(f"--- Loading Map: {filename} ---")
    grid = []
    start_pos, goal_pos = None, None
    with open(filename, "r") as f:
        for r, line in enumerate(f.readlines()):
            row = list(line.strip())
            if "S" in row:
                start_pos = (r, row.index("S"))
            if "G" in row:
                goal_pos = (r, row.index("G"))
            grid.append(row)
    if start_pos is None or goal_pos is None:
        raise ValueError("Map must contain a 'S'tart and 'G'oal position.")
    print("Map loaded successfully.")
    return grid, start_pos, goal_pos

def get_movement_cost(grid_char):
    if grid_char in [".", "S", "G", "M"]:
        return 1
    elif grid_char.isdigit():
        return int(grid_char)
    else:
        return float("inf")

def manhattan_distance(pos1, pos2):
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

def bfs(grid, start, goal):
    print("\n--- Running BFS (Uninformed Search) ---")
    nodes_expanded = 0
    queue = deque([(start, [start])])
    visited = {start}
    
    while queue:
        nodes_expanded += 1
        current_pos, path = queue.popleft()
        
        if current_pos == goal:
            return path, nodes_expanded
        
        for move in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            next_pos = (current_pos[0] + move[0], current_pos[1] + move[1])
            height, width = len(grid), len(grid[0])
            
            if (0 <= next_pos[0] < height and 0 <= next_pos[1] < width and
                    grid[next_pos[0]][next_pos[1]] != '#' and next_pos not in visited):
                visited.add(next_pos)
                queue.append((next_pos, path + [next_pos]))
                
    return None, nodes_expanded

def a_star(grid, start, goal):
    print("\n--- Running Standard A* (Informed Search) ---")
    nodes_expanded = 0
    pq = [(manhattan_distance(start, goal), 0, [start], start)]
    g_costs = {start: 0}

    while pq:
        nodes_expanded += 1
        _, g_cost, path, current_pos = heapq.heappop(pq)
        
        if g_cost > g_costs.get(current_pos, float('inf')):
            continue
            
        if current_pos == goal:
            return path, g_cost, nodes_expanded
            
        for move in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            next_pos = (current_pos[0] + move[0], current_pos[1] + move[1])
            height, width = len(grid), len(grid[0])
            
            if 0 <= next_pos[0] < height and 0 <= next_pos[1] < width and grid[next_pos[0]][next_pos[1]] != '#':
                move_cost = get_movement_cost(grid[next_pos[0]][next_pos[1]])
                new_g_cost = g_cost + move_cost
                
                if new_g_cost < g_costs.get(next_pos, float('inf')):
                    g_costs[next_pos] = new_g_cost
                    f_cost = new_g_cost + manhattan_distance(next_pos, goal)
                    heapq.heappush(pq, (f_cost, new_g_cost, path + [next_pos], next_pos))

    return None, 0, nodes_expanded

def a_star_time_aware(grid, start, goal, schedule):
    print("\n--- Running Time-Aware A* (For Moving Obstacles) ---")
    nodes_expanded = 0
    pq = [(manhattan_distance(start, goal), 0, [(start, 0)], start, 0)]
    visited = {(start, 0)}

    while pq:
        nodes_expanded += 1
        _, g_cost, path, pos, time = heapq.heappop(pq)

        if pos == goal:
            return [p[0] for p in path], g_cost, nodes_expanded

        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
        for move in moves:
            next_pos = (pos[0] + move[0], pos[1] + move[1])
            next_time = time + 1
            
            height, width = len(grid), len(grid[0])
            if not (0 <= next_pos[0] < height and 0 <= next_pos[1] < width and grid[next_pos[0]][next_pos[1]] != '#'):
                continue
                
            if schedule and next_pos == schedule[next_time % len(schedule)]:
                continue

            if (next_pos, next_time) not in visited:
                visited.add((next_pos, next_time))
                new_g_cost = g_cost + get_movement_cost(grid[next_pos[0]][next_pos[1]])
                f_cost = new_g_cost + manhattan_distance(next_pos, goal)
                heapq.heappush(pq, (f_cost, new_g_cost, path + [(next_pos, next_time)], next_pos, next_time))
                
    return None, 0, nodes_expanded

def local_search_replan(grid, path_prefix, goal):
    print(f"\n--- Performing Local Search Replan from {path_prefix[-1]} ---")
    if not path_prefix:
        return None
    
    start_of_replan = path_prefix[-1]
    
    detour_path, _, _ = a_star(grid, start_of_replan, goal)
    
    if detour_path:
        return path_prefix + detour_path[1:]
    return None

if __name__ == "__main__":
    print("--- PART 1: Algorithm Comparison ---")
    grid_data, start_node, goal_node = load_grid("map_medium.txt")
    
    bfs_path, bfs_nodes = bfs(grid_data, start_node, goal_node)
    if bfs_path:
        print(f"BFS Results: Path Length={len(bfs_path)}, Nodes Expanded={bfs_nodes}")
    else:
        print("BFS Results: No path found.")
        
    astar_path, astar_cost, astar_nodes = a_star(grid_data, start_node, goal_node)
    if astar_path:
        print(f"A* Results: Path Cost={astar_cost}, Nodes Expanded={astar_nodes}")
    else:
        print("A* Results: No path found.")

    print("\n--- PART 2: Large Map Test ---")
    grid_data, start_node, goal_node = load_grid("large_map.txt")
    astar_path, astar_cost, astar_nodes = a_star(grid_data, start_node, goal_node)
    if astar_path:
        print(f"Path found on large map: Cost={astar_cost}, Nodes={astar_nodes}")
    else:
        print("No path found on large map.")

    print("\n--- PART 3: Dynamic Obstacle Test ---")
    grid_data, start_node, goal_node = load_grid("dynamic_map.txt")
    moving_obstacle_schedule = [(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (3, 4), (2, 4), (1, 4)]
    dynamic_path, dynamic_cost, dynamic_nodes = a_star_time_aware(grid_data, start_node, goal_node, moving_obstacle_schedule)
    if dynamic_path:
        print(f"Path found on dynamic map: Cost={dynamic_cost}, Nodes={dynamic_nodes}")
    else:
        print("No path found on dynamic map.")

    print("\n--- PART 4: Local Search Replanning Demo ---")
    grid_data, start_node, goal_node = load_grid("map_medium.txt")
    original_path, _, _ = a_star(grid_data, start_node, goal_node)
    
    if original_path and len(original_path) > 5:
        print(f"Original Path: {original_path}")
        
        agent_position_index = 4
        agent_path_prefix = original_path[:agent_position_index + 1]
        agent_current_pos = agent_path_prefix[-1]
        
        obstacle_position_index = 5
        blocked_pos = original_path[obstacle_position_index]
        print(f"Agent follows path to {agent_current_pos}. Obstacle appears at {blocked_pos}!")
        
        grid_data[blocked_pos[0]][blocked_pos[1]] = "#"
        
        new_path = local_search_replan(grid_data, agent_path_prefix, goal_node)
        
        if new_path:
            print(f"New Full Path: {new_path}")
        else:
            print("Local replan failed to find a detour.")

