import matplotlib.pyplot as plt
from car_simulator import State, States, Simulator
from utils import Trajectory
import car_consts
import numpy as np


class PID(object):
    def __init__(self, current_time, kp, ki, kd):
        # Store PID gains
        self.kp = kp
        self.ki = ki
        self.kd = kd

        # Initialize PID controller variables
        self.last_time = current_time
        self.last_error = 0.0
        self.integral_error = 0.0

        # Get steering limits from constants
        self.max_steer = car_consts.max_steering_angle_rad
        self.min_steer = -car_consts.max_steering_angle_rad
    
    def pid_step(self, ref, current, clock):
        # Calculate time difference (dt)
        dt = clock - self.last_time

        if dt <= 0:
            # If dt is 0 or negative, derivative is undefined and integral shouldn't accumulate
            # Let's calculate P only for safety, though dt should realistically be > 0 after first step.
             error = ref - current
             P = self.kp * error
             steering_command = P + self.ki * self.integral_error # Use existing integral
             steering_command = np.clip(steering_command, self.min_steer, self.max_steer)
             return steering_command


        self.last_time = clock

        # Calculate error
        error = ref - current
        P = self.kp * error

        # Integral term
        self.integral_error += error * dt
        I = self.ki * self.integral_error

        # Derivative term
        derivative_error = (error - self.last_error) / dt
        D = self.kd * derivative_error

        # Update last_error for the next iteration
        self.last_error = error

        # Calculate total PID output (steering command)
        steering_command = P + I + D

        # Clamp the steering command to physical limits
        steering_command = np.clip(steering_command, self.min_steer, self.max_steer)

        return steering_command


class WALL_FOLLOWING(object):
    def __init__(self,  localization_error):
        self.theta = 70
        self.theta_rad = self.theta * np.pi / 180
        self.L = 1.0
        self.localiztion_error = localization_error

    def get_predicted_dist2wall(self, state: State):
        x_err, y_err = np.random.rand(2) * self.localiztion_error 
        xr=0
        yr=-state.x/np.tan(state.yaw) + state.y
        right_beam = ((xr- (state.x + x_err))**2 + (yr-(state.y + y_err) )**2)**0.5
        xo=0
        yo= -state.x / np.tan(state.yaw+self.theta_rad) + state.y
        offset_beam = ((xo- (state.x + x_err))**2 + (yo-(state.y + y_err))**2)**0.5
        alpha = np.arctan((offset_beam*np.cos(self.theta_rad) - right_beam) / (offset_beam*np.sin(self.theta_rad)))
        dist2wall = right_beam * np.cos(alpha)
        predicted_dist2wall = dist2wall + self.L * np.sin(alpha)
        return predicted_dist2wall
        
def plot_error(errors, times):
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.plot(times, errors)
    ax.grid()
    ax.set_xlabel('Time (sec)')
    ax.set_ylabel('Error (m)')
    print(f'Average_error: {sum(abs(np.array(errors)))/len(errors)}')
    plt.show()      



def main():
    pid = PID(current_time=0, kp=1.0, kd=0.05, ki=0.5)
    STEERING_ERROR_PRECENTAGE = 0.3
    STEERING_ERROR_CONST = 0.0
    LOCALIZATION_ERROR_METER = 0.5

    # ----- Do not change the code below ----------------
    dt = 0.1  # [s] time tick
    SIMULATION_TIME = 15.0  # max simulation time
    MAX_STEER = car_consts.max_steering_angle_rad  # maximum steering angle [rad]
    keep_distance_from_wall = 1.0
    line_coords = []
    for i in range(15):
        line_coords.append([0, i])
    trajectory = Trajectory(dl=0.1, path =np.array(line_coords), TARGET_SPEED=1.0)
    wall_following = WALL_FOLLOWING( LOCALIZATION_ERROR_METER)
    state = State(x=-2.5 , y=0, yaw=np.pi/2-np.pi/4, v=1.0)
    clock = 0.0
    states = States()
    states.append(clock, state)
    simulator = Simulator(trajectory=trajectory, DT=dt)
    errors = []
    times = []
    while SIMULATION_TIME >= clock:
        clock += dt
        predicted_dist2wall = wall_following.get_predicted_dist2wall(state)
        delta = pid.pid_step(ref=keep_distance_from_wall , current=predicted_dist2wall, clock=clock)
        times.append(clock)
        errors.append(state.x + keep_distance_from_wall)
        state.predelta = delta
        state = simulator.update_state(state, delta + np.random.rand(1)*MAX_STEER*STEERING_ERROR_PRECENTAGE + STEERING_ERROR_CONST) 
        states.append(clock, state, delta)
    simulator.show_simulation(states)
    plot_error(errors, times)

if __name__ == '__main__':
    main()
