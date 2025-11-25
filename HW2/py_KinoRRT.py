import numpy as np
import matplotlib.pyplot as plt
from py_Utils import Tree, CSpace, calc_configs_dist
import time
import random

plt.ion()

# --- Replicated angle_mod function ---
def angle_mod_local(x, zero_2_2pi=False, degree=False):
    if isinstance(x, float):
        is_float = True
    else:
        is_float = False
    x = np.asarray(x).flatten()
    if degree:
        x = np.deg2rad(x)
    if zero_2_2pi:
        mod_angle = x % (2 * np.pi)
    else:
        mod_angle = (x + np.pi) % (2 * np.pi) - np.pi
    if degree:
        mod_angle = np.rad2deg(mod_angle)
    if is_float:
        return mod_angle.item()
    else:
        return mod_angle
# --- End of replicated angle_mod function ---

class KINORRT(object):
    def __init__(self, env_map, max_step_size = 0.5, max_itr=5000, p_bias = 0.05, converter: CSpace =None ):
        self.max_step_size = max_step_size
        self.max_itr = max_itr
        self.p_bias = p_bias
        self.tree = Tree()
        self.map = env_map
        self.env_rows, self.env_cols = env_map.shape
        self.env_yaw_range = 2 * np.pi
        self.converter = converter
        self.ackerman = Odom(converter)
        self.goal_xy_threshold = 10  # pixels
        self.goal_yaw_threshold = np.deg2rad(15) # 15 degrees in radians
        self.iteration_goal_found = "Not Found" # Initialize
        
        

    def find_path(self, start, goal):
        itr = 0
        self.tree.AddVertex(start)

        while itr < self.max_itr:
            x_random = self.sample(goal)
            x_near_idx, x_near = self.tree.GetNearestVertex(x_random)
            delta_time, steering, velocity = self.ackerman.sample_control_command()
            x_new_pixel, edge_pixel, edge_cost_meters = self.ackerman.propagate(steering, velocity, delta_time, x_near)

            if self.local_planner(edge_pixel): # edge_pixel is a list of pixel coordinates
                # Ensure x_new_pixel is valid before adding (e.g., not None if propagate can fail)
                if x_new_pixel is None or not all(val is not None for val in x_new_pixel):
                    itr += 1
                    if itr % 1000 == 0: print(f'KINORRT Iteration (propagate failed): {itr}/{self.max_itr}')
                    continue

                x_new_idx = self.tree.AddVertex(x_new_pixel)
                self.tree.AddEdge(x_near_idx, x_new_idx, arc_cost=edge_cost_meters)
                self.tree.vertices[x_new_idx].set_waypoints(edge_pixel) # Store the pixel path segment

                dist_to_goal_xy = calc_configs_dist(x_new_pixel, goal)
                yaw_diff = abs(angle_mod_local(x_new_pixel[2] - goal[2]))

                if dist_to_goal_xy < self.goal_xy_threshold and yaw_diff < self.goal_yaw_threshold:
                    print(f"Goal reached at iteration {itr} with new_state_idx {x_new_idx}")
                    self.iteration_goal_found = itr
                    return self.get_shortest_path(x_new_idx)

            itr += 1
            if itr % 1000 == 0:
                print(f'KINORRT Iteration: {itr}/{self.max_itr}')
        
        self.iteration_goal_found = "Not Found"
        print("Failed to find a path to the goal within max_itr.")
        return None, None, None
    
    def sample(self, goal):
        if random.random() < self.p_bias:
            return goal
        x_rand = random.uniform(0, self.env_cols - 1)
        y_rand = random.uniform(0, self.env_rows - 1)
        yaw_rand = random.uniform(0, self.env_yaw_range)
        return [x_rand, y_rand, yaw_rand]

    
    def is_in_collision(self, x_new):
        if x_new is None or len(x_new) < 2: return True # Invalid input
        px = int(round(x_new[0]))
        py = int(round(x_new[1]))
        if not (0 <= px < self.env_cols and 0 <= py < self.env_rows):
            return True
        if self.map[py, px] != 0:
            return True
        return False
        

    
    def local_planner(self, edge):
        if not edge: return False # Empty edge
        for waypoint in edge: # Use the parameter name edge_pixel
            if self.is_in_collision(waypoint): # is_in_collision expects a single config
                return False
        return True
    
    def get_shortest_path(self, goal_idx):
        '''
        Returns the path and cost from some vertex to Tree's root
        @param dest - the id of some vertex
        return the shortest path and the cost
        '''
        path_waypoints_concat_pixel = [] # Store the dense path in PIXEL coordinates
        path_idx_list = []
        if goal_idx is None or goal_idx not in self.tree.vertices:
            return None, None, None

        curr_idx = goal_idx
        total_cost = self.tree.vertices[goal_idx].cost

        while curr_idx in self.tree.edges:
            path_idx_list.append(curr_idx)
            parent_idx = self.tree.edges[curr_idx]
            curr_idx = parent_idx
        path_idx_list.append(self.tree.GetRootID())
        path_idx_list.reverse()

        if not path_idx_list:
             return None, None, None

        # The first node's configuration (it's in pixel coordinates)
        first_node_conf_pixel = self.tree.vertices[path_idx_list[0]].conf
        path_waypoints_concat_pixel.append(list(first_node_conf_pixel))

        for i in range(len(path_idx_list) - 1):
            end_node_idx = path_idx_list[i+1]
            # Waypoints are stored as pixel coordinates from propagate
            segment_waypoints_pixel = self.tree.vertices[end_node_idx].waypoints
            if segment_waypoints_pixel is not None and len(segment_waypoints_pixel) > 0:
                start_index_for_segment = 0
                # Compare with the last *pixel* point added
                if list(segment_waypoints_pixel[0][:2]) == list(path_waypoints_concat_pixel[-1][:2]):
                    start_index_for_segment = 1
                for k in range(start_index_for_segment, len(segment_waypoints_pixel)):
                    path_waypoints_concat_pixel.append(list(segment_waypoints_pixel[k]))
            else: # Fallback, should ideally not happen if waypoints are stored
                path_waypoints_concat_pixel.append(list(self.tree.vertices[end_node_idx].conf))
        
        # Return dense path in PIXEL coords, node indices, and cost in METERS
        return path_waypoints_concat_pixel, path_idx_list, total_cost

    
    

class Plotter():
    def __init__(self, inflated_map): 
        self.env_rows, self.env_cols = inflated_map.shape
        self.map = inflated_map
    
    def draw_tree(self, tree:Tree, start, goal, path=None, path_idx = None):
        plt.clf()
        plt.gcf().canvas.mpl_connect(
            'key_release_event',
            lambda event: [exit(0) if event.key == 'escape' else None])
        plt.xlim([0, self.env_cols])
        plt.ylim([0, self.env_rows])

        for v_idx, parent_idx in tree.edges.items():
            if v_idx in tree.vertices and tree.vertices[v_idx].waypoints is not None:
                edge_wp_pixel = np.array(tree.vertices[v_idx].waypoints) # These are pixel waypoints
                plt.plot(edge_wp_pixel[:,0], edge_wp_pixel[:,1], color='gray', linewidth=0.5, alpha=0.7)

        for i in range(len(tree.vertices)):
            conf = tree.vertices[i].conf # Pixel conf
            plt.scatter(conf[0], conf[1], s=5, c='blue', alpha=0.3)

        if path is not None and len(path) > 0:
            path_wp_pixel_array = np.array(path) # Pixel waypoints
            plt.plot(path_wp_pixel_array[:,0], path_wp_pixel_array[:,1], color='magenta', linewidth=2.0, zorder=3)
            if path_idx is not None:
                 for idx in path_idx:
                    if idx in tree.vertices:
                        node_conf_pixel = tree.vertices[idx].conf # Pixel conf
                        plt.scatter(node_conf_pixel[0], node_conf_pixel[1], s=20, c='purple', zorder=5)

        plt.scatter(start[0], start[1], s=100, c='lime', marker='o', zorder=10, label='Start', edgecolors='black') # start is pixel
        plt.scatter(goal[0],goal[1], s=100, c='red', marker='x', zorder=10, label='Goal') # goal is pixel
        plt.imshow(self.map, origin="lower", cmap='gray_r', aspect='auto')
        plt.legend()
        plt.draw()
        plt.pause(0.01)
 



def inflate(map_, inflation):#, resolution, distance:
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
    

class Odom(object):
    def __init__(self, converter:CSpace):
        self.wheelbase = 0.35
        self.max_steering_angle = np.deg2rad(35)
        self.min_velocity, self.max_velocity = 0.5, 1
        self.min_time, self.max_time = 1, 2
        self.converter = converter
        self.dt_sim = 0.03
    
    def sample_control_command(self):
        delta_time = random.uniform(self.min_time, self.max_time)
        steering = random.uniform(-self.max_steering_angle, self.max_steering_angle)
        velocity = random.uniform(self.min_velocity, self.max_velocity)
        return delta_time, steering, velocity

    def propagate(self,  steering, velocity ,delta_time, initial_x):
        initial_x = self.converter.pixel2meter(initial_x)
        x = initial_x[0]
        y = initial_x[1]
        theta= initial_x[2]
        theta_dot = velocity * np.tan(steering) / self.wheelbase
        dt = 0.03
        edge = [[x,y,theta]]
        cost = 0
        for _ in range(int(delta_time/dt)):
            theta += theta_dot * dt
            x_dot = velocity * np.cos(theta)
            y_dot = velocity * np.sin(theta)
            x += x_dot * dt
            y += y_dot * dt
            cost += ((edge[-1][0] - x)**2 + (edge[-1][1] - y)**2)**0.5
            edge.append([x,y,theta])
        edge = self.converter.pathmeter2pathindex(edge)
        new_state = edge[-1]
        return new_state, edge, cost




def main():
    map_original_uninflated = np.array(np.load('maze_test.npy'), dtype=int)
    resolution = 0.05000000074505806
    robot_radius_for_inflation = 0.20
    
    inflated_map = inflate(map_original_uninflated.copy(), robot_radius_for_inflation / resolution)
    
    converter = CSpace(resolution, origin_x=-4.73, origin_y=-5.66, map_shape=map_original_uninflated.shape)
    
    start_meter_coords = [0.0, 0.0, 0.0] 
    goal_meter_coords = [6.22, -4.22, 0.0] 

    start_pixel_coords = converter.meter2pixel(start_meter_coords)
    goal_pixel_coords = converter.meter2pixel(goal_meter_coords)

    print(f"Start (pixels): {start_pixel_coords}")
    print(f"Goal (pixels): {goal_pixel_coords}")

    num_runs = 10
    max_iterations_per_run = 10000
    
    results_table = []
    all_paths_info_for_selection = []

    plotter = Plotter(inflated_map=inflated_map)

    for i in range(num_runs):
        print(f"\n--- Starting Run {i+1}/{num_runs} ---")
        start_time_run = time.time()
        
        kinorrt_planner = KINORRT(env_map=inflated_map, 
                                  max_itr=max_iterations_per_run, 
                                  p_bias=0.10, 
                                  converter=converter)
        
        # path_pixel_dense will be list of [px,py,pyaw]
        path_pixel_dense, path_node_indices, cost_meters = kinorrt_planner.find_path(start_pixel_coords, goal_pixel_coords)
        
        end_time_run = time.time()
        run_time_s = end_time_run - start_time_run
        iteration_details = kinorrt_planner.iteration_goal_found

        results_table.append({
            "run": i + 1,
            "iteration_path_found": iteration_details,
            "cost_meters": f"{cost_meters:.2f}" if cost_meters is not None else "-",
            "time_s": f"{run_time_s:.2f}"
        })

        if path_pixel_dense and cost_meters is not None:
            print(f"Run {i+1}: Path found at iteration {iteration_details} with cost {cost_meters:.2f} m, Time: {run_time_s:.2f}s")
            
            # The path_pixel_dense is ALREADY the dense path in pixel coordinates.
            # We need to convert THIS to meters for saving, AFTER filtering.
            # The path_pixel_dense contains [x,y,yaw] for each point.
            
            all_paths_info_for_selection.append({
                "cost": cost_meters, 
                "path_pixel_dense": path_pixel_dense, # Store the dense pixel path
                "node_indices": path_node_indices,
                "run_number": i + 1,
                "iteration": iteration_details,
                "tree": kinorrt_planner.tree
            })
            
            print(f"Plotting tree and path for successful run {i+1}...")
            plotter.draw_tree(kinorrt_planner.tree, start_pixel_coords, goal_pixel_coords, path_pixel_dense, path_node_indices)
            plt.title(f"KinoRRT - Run {i+1} (Iter: {iteration_details}, Cost: {cost_meters:.2f}m)")
            plt.savefig(f"kino_rrt_run_{i+1}_success.png")
        else:
            print(f"Run {i+1}: Path not found. Time: {run_time_s:.2f}s")

    print("\n--- KINORRT Experiment Results (max_itr = 10000) ---")
    header = "Run | Iteration Path Found | Cost (meters) | Time (s)"
    print(header)
    print("-" * len(header))
    for res in results_table:
        print(f"{res['run']:<3} | {str(res['iteration_path_found']):<20} | {res['cost_meters']:<13} | {res['time_s']}")

    print("\n--- Explanation of Results ---")
    print("Variability in KINORRT performance is expected due to its probabilistic nature...")


    if all_paths_info_for_selection:
        all_paths_info_for_selection.sort(key=lambda x: x["cost"])
        best_path_run_info = all_paths_info_for_selection[0]
        
        print(f"\nBest path was from Run {best_path_run_info['run_number']} at iteration {best_path_run_info['iteration']} with cost: {best_path_run_info['cost']:.2f} meters.")
        
        # The best path is currently in path_pixel_dense (list of [px,py,pyaw])
        # Convert this dense pixel path to a dense meter path
        dense_path_meter_raw = converter.pathindex2pathmeter(best_path_run_info["path_pixel_dense"])
        # dense_path_meter_raw is now a list of [mx, my, myaw]

        # --- Filter out consecutive duplicate (x, y) points from the DENSE METER path ---
        # This is the crucial step for compatibility with HW1's spline fitter
        filtered_path_for_saving = []
        if dense_path_meter_raw and len(dense_path_meter_raw) > 0:
            # Add the first point (which is [x_meter, y_meter, yaw_meter])
            filtered_path_for_saving.append(dense_path_meter_raw[0])
            for i in range(1, len(dense_path_meter_raw)):
                current_point_m = dense_path_meter_raw[i]
                last_added_point_m = filtered_path_for_saving[-1]
                # Compare current point's x,y with the last *added* point's x,y
                # Using a small tolerance for floating point comparison
                if not (np.isclose(current_point_m[0], last_added_point_m[0]) and \
                        np.isclose(current_point_m[1], last_added_point_m[1])):
                    filtered_path_for_saving.append(current_point_m)
        
        best_path_meter_filtered_np = np.array(filtered_path_for_saving)
        # --- End of filtering ---

        if len(best_path_meter_filtered_np) < 2:
            print(f"Warning: After filtering, the best path has {len(best_path_meter_filtered_np)} unique (x,y) points.")
            print("This might still cause issues with spline generation in HW1 if it needs more points.")
            print("Saving the filtered path anyway.")
            # If it's less than 2, HW1 will definitely fail. You might choose to save the unfiltered
            # version in this edge case or just accept HW1 will report an error.
            # For now, we save what we have post-filtering.

        print(f"Original dense meter path had {len(dense_path_meter_raw)} points.")
        print(f"Filtered meter path for saving has {len(best_path_meter_filtered_np)} points.")

        np.save("kino_rrt_best_path_meter.npy", best_path_meter_filtered_np) # Save the filtered METER path
        print("Filtered best path (in meters) saved to 'kino_rrt_best_path_meter.npy'")

        print("\nPlotting the overall best path (using its original dense pixel data for overlay)...")
        # For plotting, we use the original dense pixel path associated with the best run
        plotter.draw_tree(best_path_run_info['tree'], start_pixel_coords, goal_pixel_coords, 
                          best_path_run_info['path_pixel_dense'], best_path_run_info['node_indices'])
        plt.title(f"KINORRT - Overall Best Path (Run {best_path_run_info['run_number']}, Cost: {best_path_run_info['cost']:.2f}m)")
        plt.savefig("kino_rrt_overall_best_path.png")
        print("Plot of the overall best path saved to 'kino_rrt_overall_best_path.png'")
        plt.show(block=True)

if __name__ == "__main__":
    main()


