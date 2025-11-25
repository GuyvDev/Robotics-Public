import numpy as np
import math
from utils import Trajectory
import car_consts
import matplotlib.pyplot as plt
from car_simulator import State, States, Simulator



class PurePursuit_Controller(object):
    def __init__(self, cx, cy, k=0.1, Lfc=0.5, Kp =1.0, WB =0.335, MAX_ACCEL=1.0, MAX_SPEED=3, MIN_SPEED=-3, MAX_STEER=np.deg2rad(27.0), MAX_DSTEER=np.deg2rad(150.0) ):
        self.k = k  # look forward gain
        self.Lfc = Lfc   # [m] look-ahead distance
        self.Kp = Kp  # speed proportional gain
        self.WB = WB # wheelbase
        self.old_nearest_point_index = None
        self.cx = cx # trajectory x coords
        self.cy = cy # trajectory y coords
        self.MAX_ACCEL = MAX_ACCEL
        self.MAX_SPEED  = MAX_SPEED
        self.MIN_SPEED = MIN_SPEED
        self.MAX_STEER = MAX_STEER
        self.MAX_DSTEER = MAX_DSTEER

    def pure_pursuit_steer_control(self, state: State, trajectory: Trajectory,  dt):
        '''
        input: 
        current state,
        trajectory,
        dt
        Return the target index, look ahead distance, and closest index of path coords
        '''
        # Use the State object directly from the simulator which should have WB
        # If using utils.State, ensure WB is passed correctly
        current_WB = state.WB if hasattr(state, 'WB') else self.WB # Use state's WB if available

        ind, Lf, closest_index = self.search_target_index(state)

        # If target index is found
        if ind is not None and ind < len(self.cx):
            tx = self.cx[ind]
            ty = self.cy[ind]

            # Calculate alpha (angle difference between vehicle yaw and look-ahead vector)
            alpha = math.atan2(ty - state.rear_y, tx - state.rear_x) - state.yaw

            # Pure pursuit steering formula
            # Use dynamic Lf calculated in search_target_index
            # Prevent division by zero or instability with very small Lf
            safe_Lf = max(Lf, 0.1) # Ensure Lf is at least a small positive number
            delta_raw = math.atan2(2.0 * current_WB * math.sin(alpha), safe_Lf)

            # Apply steering rate limit
            # state.predelta should hold the *previous* commanded steering angle
            steer_diff = delta_raw - state.predelta # Difference from the previously commanded steer
            max_delta_diff = self.MAX_DSTEER * dt # Max allowed change in this timestep

            # Clamp the change in steering angle
            clamped_steer_diff = np.clip(steer_diff, -max_delta_diff, max_delta_diff)

            # Apply the limited change to the previous steering angle
            delta = state.predelta + clamped_steer_diff

            # Apply absolute steering limits
            delta = np.clip(delta, -self.MAX_STEER, self.MAX_STEER)

        else:
            # If no target index found (e.g., path finished or error)
            # Option 1: Maintain previous steering
            delta = state.predelta
            # Option 2: Go straight
            # delta = 0.0
            if ind is None: # If search failed completely
                ind = len(self.cx) - 1 # Target last index
            # If ind >= len(self.cx), it means we targeted the end, keep delta as calculated before loop exit.

        # Ensure closest_index is valid
        if closest_index is None:
            closest_index = self.old_nearest_point_index if self.old_nearest_point_index is not None else 0


        return delta, ind, closest_index
    
    def proportional_control_acceleration(self, target_speed, current_speed, dt=0.1):
        '''
        returns updated linear speed
        '''
        # Proportional control for speed error
        a = self.Kp * (target_speed - current_speed)

        # Clamp acceleration to limits
        a = np.clip(a, -self.MAX_ACCEL, self.MAX_ACCEL)

        # Update velocity based on calculated acceleration
        linear_velocity = current_speed + a * dt

        # Clamp final velocity to speed limits
        # Ensure MIN_SPEED is handled correctly (e.g., if it's > 0)
        linear_velocity = np.clip(linear_velocity, self.MIN_SPEED, self.MAX_SPEED)

        return linear_velocity
        

    def search_target_index(self, state: State):
        '''
        input: current state
        output:
        target index, 
        updated look-ahead distance,
        index of closest coords on trajectory 
        '''
        # Find the index of the closest point on the path to the vehicle's rear axle
        if self.old_nearest_point_index is None:
            # Initial search: Check all points
            dx = [state.rear_x - icx for icx in self.cx]
            dy = [state.rear_y - icy for icy in self.cy]
            d = np.hypot(dx, dy)
            closest_index = np.argmin(d)
            self.old_nearest_point_index = closest_index
        else:
            # Incremental search: Start from the previous closest point and search locally forwards
            search_start_index = self.old_nearest_point_index
            
            # Define a search window around the old index (e.g., +/- 10 points, or search forward until distance increases)
            search_end_index = min(search_start_index + 50, len(self.cx)) # Search forward reasonably

            dx = [state.rear_x - self.cx[i] for i in range(search_start_index, search_end_index)]
            dy = [state.rear_y - self.cy[i] for i in range(search_start_index, search_end_index)]
            d = np.hypot(dx, dy)

            if not d.size > 0: # Check if the slice was empty
                 closest_index_local = 0 # Default or handle error
            else:
                 closest_index_local = np.argmin(d)

            closest_index = search_start_index + closest_index_local
            self.old_nearest_point_index = closest_index # Update the stored index

        # Calculate the dynamic look-ahead distance Lf based on current speed
        # Lf = base Lfc + gain * speed
        Lf = self.k * state.v + self.Lfc

        # Search forward from the closest point to find the target point
        # The target point is the first point along the path that is *at least* Lf distance away
        # from the *vehicle's current rear axle position*.
        ind = closest_index
        while ind < len(self.cx) - 1:
            dist_to_ind = self.calc_distance(state.rear_x, state.rear_y, self.cx[ind], self.cy[ind])
            if dist_to_ind >= Lf:
                # Found a point that is far enough away
                break
            ind += 1 # Check next point

        # If the loop finished, 'ind' is either the target index or the last index of the path.
        
        # Ensure ind didn't go out of bounds if path is very short or Lf is large
        ind = min(ind, len(self.cx) - 1)

        return ind, Lf, closest_index
    
    def calc_distance(self, rear_x, rear_y, point_x, point_y):
        '''
        calculates the distance between two coords
        '''
        dx = rear_x - point_x
        dy = rear_y - point_y
        return math.hypot(dx, dy) # Efficient calculation of sqrt(dx**2 + dy**2)


def plot_error(closest_path_coords, states:States, trajectory:Trajectory):
    fig = plt.figure()
    ax = fig.add_subplot()
    total_tracking_error = 0
    for i in range(len(states.x)-1):
        tracking_error = ((closest_path_coords[i][0] -states.rear_x[i])**2 + (closest_path_coords[i][1] - states.rear_y[i])**2)**0.5
        total_tracking_error += tracking_error
        ax.scatter(i, tracking_error, c='b')
    print(f'average tracking error {total_tracking_error/(i+1)}')
    ax.set_xlabel('itr')
    ax.set_ylabel('Tracking Error')
    ax.grid()
    plt.show()

def main():
    #  hyper-parameters
    k = 0.1  # look forward gain
    Lfc = 1.0  # [m] look-ahead distance
    Kp = 1.0  # speed proportional gain
    dt = 0.1  # [s] time tick
    target_speed = 1.0  # [m/s]
    T = 100.0  # max simulation time
    WB = car_consts.wheelbase 
    MAX_STEER = car_consts.max_steering_angle_rad  # maximum steering angle [rad]
    MAX_DSTEER = car_consts.max_dt_steering_angle  # maximum steering speed [rad/s]
    MAX_SPEED = car_consts.max_linear_velocity  # maximum speed [m/s]
    MIN_SPEED = car_consts.min_linear_velocity  # minimum speed [m/s]
    MAX_ACCEL = 1.0  # maximum accel [m/ss]

    path = np.load('kino_rrt_best_path_meter.npy')
    trajectory = Trajectory(dl=0.1, path =path, TARGET_SPEED=target_speed)
    state = State(x=trajectory.cx[0], y=trajectory.cy[0], yaw=trajectory.cyaw[0], v=0.0)
    lastIndex = len(trajectory.cx) - 1
    clock = 0.0
    states = States()
    states.append(clock, state)
    pp = PurePursuit_Controller(trajectory.cx, trajectory.cy, k, Lfc, Kp, WB, MAX_ACCEL, MAX_SPEED, MIN_SPEED, MAX_STEER, MAX_DSTEER)
    target_ind, _, nearest_index = pp.search_target_index(state)
    simulator = Simulator(trajectory, dt)
    closest_path_coords = []
    while T >= clock and lastIndex > target_ind:
        state.v = pp.proportional_control_acceleration(target_speed, state.v, dt)
        delta, target_ind, closest_index = pp.pure_pursuit_steer_control(state, trajectory, dt)
        state.predelta = delta
        state = simulator.update_state(state, delta)  # Control vehicle
        clock += dt
        states.append(clock, state, delta)
        closest_path_coords.append([trajectory.cx[closest_index], trajectory.cy[closest_index]])
    simulator.show_simulation(states, closest_path_coords)
    plot_error(closest_path_coords, states, trajectory)


if __name__ == '__main__':
    main()
