import numpy as np
import matplotlib.pyplot as plt
from py_Utils import  CSpace
import heapq
import time
plt.ion()

class PRM(object):
    def __init__(self, env_map,  max_itr=1000,  dist=10):
        self.max_itr = max_itr
        self.map = env_map 
        self.env_rows, self.env_cols = env_map.shape #rows~y, cols~x
        self.max_dist=dist #[pixels]
        self.build_prm_graph()


    def build_prm_graph(self):
        # Step 1: Sample exactly self.max_itr random points, even if some are in collision
        self.vertices = []
        for _ in range(self.max_itr):
            x = np.random.randint(0, self.env_cols)
            y = np.random.randint(0, self.env_rows)
            vertex = (x, y)
            self.vertices.append(vertex)
        
        # Step 2: Build the graph by connecting neighbors
        self.graph = {}
        for v in self.vertices:
            if not self.is_in_collision(v):  # Only include collision-free vertices in the graph
                neighbors = self.find_neighbors_in_range(v)
                valid_neighbors = []
                for nei, dist in neighbors:
                    # Only connect if nei is collision-free and the path is collision-free
                    if not self.is_in_collision(nei) and self.local_planner(v, nei, dist):
                        valid_neighbors.append((nei, dist))
                self.graph[v] = valid_neighbors
        

    def find_neighbors_in_range(self, vertex1):
        distances = [] # list of (neighbor, distance)
        for v in self.vertices:
            if v == vertex1:
                continue
            dist = np.linalg.norm(np.array(vertex1) - np.array(v))
            if dist <= self.max_dist:
                distances.append((v, dist))
        return distances  # list of (neighbor, distance)
    
    def get_cost(self, vertex1, vertex2):
        # Return the Euclidean distance between two vertices
        return np.linalg.norm(np.array(vertex1) - np.array(vertex2))

    def sample(self):
        # Uniformly sample a random (x, y) point within map bounds
        for _ in range(100):  # Try up to 100 times to find a free sample
            x = np.random.randint(0, self.env_cols) # Random x coordinate
            y = np.random.randint(0, self.env_rows)
            if not self.is_in_collision((x, y)):
                return (x, y)
        return None  # If no free sample found after 100 tries
    

    def is_in_collision(self, config):
        # Map indices must be integers, so rounding ensures you access a valid cell in the map array.
        x, y = int(round(config[0])), int(round(config[1]))
        
        # Check if the configuration is inside the map bounds
        if x < 0 or x >= self.env_cols or y < 0 or y >= self.env_rows:
            return True  # Out of bounds is considered collision
        
        # Check if the map cell is an obstacle (nonzero value)
        return self.map[y, x] != 0

    
    def local_planner(self, config1, config2, dist):
        # Discretize the line between config1 and config2 and check for collision at each step
        steps = int(np.ceil(dist))
        for i in range(steps + 1):
            t = i / steps
            x = config1[0] + t * (config2[0] - config1[0])
            y = config1[1] + t * (config2[1] - config1[1])
            if self.is_in_collision((x, y)):
                return False  # Collision detected along the path
        return True  # No collision detected along the path

class A_Star():
    def __init__(self, prm: PRM):
        # Store reference to PRM graph
        self.prm = prm

    def h(self, current, goal):
        # Euclidean distance heuristic for A*
        return np.linalg.norm(np.array(current) - np.array(goal))

    def find_path(self, start, goal):
        start = (start[0], start[1])
        goal = (goal[0], goal[1])
        
        # Add start and goal to PRM vertices list
        self.prm.vertices += [start, goal]

        # Build start edges
        start_neighbors = []
        for nei, dist in self.prm.find_neighbors_in_range(start):
            if self.prm.local_planner(start, nei, dist):
                start_neighbors.append((nei, dist))
                # Create bidirectional connection
                self.prm.graph.setdefault(nei, []).append((start, dist))
        self.prm.graph[start] = start_neighbors

        # Build goal edges
        goal_neighbors = []
        for nei, dist in self.prm.find_neighbors_in_range(goal):
            if self.prm.local_planner(goal, nei, dist):
                goal_neighbors.append((nei, dist))
                # Create bidirectional connection
                self.prm.graph.setdefault(nei, []).append((goal, dist))
        self.prm.graph[goal] = goal_neighbors

        open_set = []
        # Push the start node into the priority queue with its heuristic value
            #heapq: Python module for heap queue algorithms
            #heappush: inserts the tuple (priority, cost, node) into open_set so smallest-priority item is at the front
        heapq.heappush(open_set, (self.h(start, goal), 0, start))

        # Initialize dictionaries to track the path and costs
        came_from = {}  # For path reconstruction
        cost_so_far = {start: 0}  # Cost from start to each node
            #set() is chosen for speed and uniqueness, not because of the type of elements
        visited = set()  # Track visited nodes


        # Main loop of A* algorithm
        # While there are nodes to explore in the open set
        # The open_set is a priority queue, so we pop the node with the lowest cost first
        while open_set:
            _, cost, current = heapq.heappop(open_set)

            # If the current node is the goal, reconstruct the path
            if current == goal:
                path = self.reconstruct_path(current, came_from, start)
                return path, cost_so_far[goal]
            
            if current in visited:
                continue
            visited.add(current)
            # Explore neighbors
            for neighbor, dist in self.prm.graph.get(current, []):
                new_cost = cost_so_far[current] + dist
                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    priority = new_cost + self.h(neighbor, goal)
                    heapq.heappush(open_set, (priority, new_cost, neighbor))
                    came_from[neighbor] = current
        # If no path found, return empty path and infinite cost
        return [], float('inf')

    # Reconstruct the path from goal (current) to start using the came_from dictionary
    def reconstruct_path(self, current, came_from, start):
        path = [current]
        while current != start:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

        

class Plotter():
    def __init__(self, inflated_map): 
        self.env_rows, self.env_cols = inflated_map.shape
        self.map = inflated_map
    
    def draw_graph(self, graph, start, goal,path=None):
        plt.gcf().canvas.mpl_connect(
            'key_release_event',
            lambda event: [exit(0) if event.key == 'escape' else None])
        
        plt.xlim([0, self.env_cols])
        plt.ylim([0, self.env_rows])
        for vertex in graph.keys():
            plt.scatter(vertex[0], vertex[1], s=20, c='g')
        for vertex in graph.keys():
            for nei, dist in graph[vertex]:
                plt.plot([vertex[0],nei[0]], [vertex[1], nei[1]], color='b', linewidth=1)
        if path is not None:
            for i in range(len(path)-1):
                plt.plot([path[i][0],path[i+1][0]], [path[i][1],path[i+1][1]], color='r', linewidth=3)
        plt.scatter(start[0], start[1], s=100, c='g')
        plt.scatter(goal[0],goal[1], s=100, c='r')
        plt.imshow(self.map, origin="lower")
        plt.pause(100)
    


def inflate(map_, inflation):#, resolution, distance):
    cells_as_obstacle = int(inflation) #int(distance/resolution)
    map_[95:130, 70] = 100
    original_map = map_.copy()
    inflated_map = map_.copy()
    # add berrier
    rows, cols = inflated_map.shape
    for j in range(cols):
        for i in range(rows):
            if original_map[i,j] != 0:
                i_min = max(0, i-cells_as_obstacle)
                i_max = min(rows, i+cells_as_obstacle)
                j_min = max(0, j-cells_as_obstacle)
                j_max = min(cols, j+cells_as_obstacle)
                inflated_map[i_min:i_max, j_min:j_max] = 100
    return inflated_map       



def main():
    start_time = time.time()
    map_original = np.array(np.load('maze_test.npy'), dtype=int)
    resolution=0.05000000074505806
    robot_raduis = 0.15
    converter = CSpace(resolution, origin_x=-4.73, origin_y=-5.66, map_shape=map_original.shape )
    map_original = np.array(np.load('maze_test.npy'), dtype=int)
    inflated_map = inflate(map_original, robot_raduis /resolution)

    # Increase samples and connection radius for better connectivity
    prm = PRM(env_map=inflated_map, max_itr=1000, dist=30)

    astar = A_Star(prm)
    start=converter.meter2pixel([0.0,0.0])
    goal = converter.meter2pixel([-2, 0])
    print("Start (pixel):", start)
    print("Goal (pixel):", goal)
    # Debug: Check if start/goal are in collision
    print("Start in collision?", prm.is_in_collision(start))
    print("Goal in collision?", prm.is_in_collision(goal))
    # Debug: Check number of neighbors for start and goal
    start_neighbors = prm.find_neighbors_in_range(tuple(start[:2]))
    goal_neighbors = prm.find_neighbors_in_range(tuple(goal[:2]))
    print("Number of neighbors for start:", len(start_neighbors))
    print("Number of neighbors for goal:", len(goal_neighbors))
    # Add debug info about graph connectivity
    print("Total vertices in PRM:", len(prm.vertices))
    avg_neighbors = sum(len(neighbors) for neighbors in prm.graph.values()) / len(prm.graph) if prm.graph else 0
    print("Average neighbors per vertex:", avg_neighbors)
    path, cost = astar.find_path(start, goal)
    print(f'path cost: {cost}, time: {time.time()-start_time}')
    plotter = Plotter(inflated_map)
    plotter.draw_graph(prm.graph, start, goal, path)


if __name__ == "__main__":
    main()


