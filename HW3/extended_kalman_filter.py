
import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
import math
import matplotlib.pyplot as plt
import numpy as np
from utils import plot_covariance_ellipse
from scipy.spatial.transform import Rotation as Rot

'''
estimation for the sensors accuracy 
'''
# Covariance for EKF simulation
R = np.diag([
    0.1,  # variance of location on x-axis
    0.1,  # variance of location on y-axis
    np.deg2rad(1.0),  # variance of yaw angle
    1.0  # variance of velocity
]) ** 2  # predict state covariance
Q = np.diag([1.0, 1.0]) ** 2  # Observation x,y position covariance


#  Simulation parameter
INPUT_NOISE = np.diag([1.0, np.deg2rad(30.0)]) ** 2
GPS_NOISE = np.diag([0.5, 0.5]) ** 2



DT = 0.1  # time tick [s]
SIM_TIME = 80.0  # simulation time [s]

show_animation = True

def plot_covariance_ellipse(x, y, cov, chi2=3.0, color="-r", ax=None):

    eig_val, eig_vec = np.linalg.eig(cov)

    if eig_val[0] >= eig_val[1]:
        big_ind = 0
        small_ind = 1
    else:
        big_ind = 1
        small_ind = 0
    a = math.sqrt(chi2 * eig_val[big_ind])
    b = math.sqrt(chi2 * eig_val[small_ind])
    angle = math.atan2(eig_vec[1, big_ind], eig_vec[0, big_ind])
    plot_ellipse(x, y, a, b, angle, color=color, ax=ax)


def plot_ellipse(x, y, a, b, angle, color="-r", ax=None, **kwargs):


    t = np.arange(0, 2 * math.pi + 0.1, 0.1)
    px = [a * math.cos(it) for it in t]
    py = [b * math.sin(it) for it in t]
    fx = rot_mat_2d(angle) @ (np.array([px, py]))
    px = np.array(fx[0, :] + x).flatten()
    py = np.array(fx[1, :] + y).flatten()
    if ax is None:
        plt.plot(px, py, color, **kwargs)
    else:
        ax.plot(px, py, color, **kwargs)



def rot_mat_2d(angle):
    return Rot.from_euler('z', angle).as_matrix()[0:2, 0:2]


def calc_input():
    v = 1.0  # [m/s]
    yawrate = 0.1  # [rad/s]
    u = np.array([[v], [yawrate]])
    return u


def sim_step(xTrue, xd, u):
    xTrue = motion_model(xTrue, u)

    # add noise to gps x-y
    z = observation_model(xTrue) + GPS_NOISE @ np.random.randn(2, 1)

    # add noise to input
    u_noise = u + INPUT_NOISE @ np.random.randn(2, 1)
    xd = motion_model(xd, u_noise) 

    return xTrue, z, xd


def motion_model(x, u):
    """
    motion model
    x_{t+1} = x_t+v*dt*cos(yaw)
    y_{t+1} = y_t+v*dt*sin(yaw)
    yaw_{t+1} = yaw_t+omega*dt
    v_{t+1} = v{t}
    """
    A = np.array([[1.0, 0, 0, 0],
                  [0, 1.0, 0, 0],
                  [0, 0, 1.0, 0],
                  [0, 0, 0, 0]])

    B = np.array([[DT * math.cos(x[2, 0]), 0],
                  [DT * math.sin(x[2, 0]), 0],
                  [0.0, DT],
                  [1.0, 0.0]])
    x = A @ x + B @ u
    return x


def observation_model(x):
    '''
    observation model
    h = [x_t, y_t]
    '''
    C = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    return C @ x
    


def jacob_G(x, u):
    """
    Jacobian of Motion Model
    """
    yaw = x[2, 0]
    v = u[0, 0]
    G = np.array([
        [1.0, 0.0, -DT * v * math.sin(yaw), 0.0],
        [0.0, 1.0,  DT * v * math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
    ])
    return G


def jacob_H():
    # Jacobian of Observation Model
    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    return H


def ekf_estimation(mean, cov, z, u):
    #  Predict
    mean_pred = motion_model(mean, u)
    G = jacob_G(mean, u)
    cov_pred = G @ cov @ G.T + R

    #  Update
    H = jacob_H()
    z_pred = observation_model(mean_pred)
    y = z - z_pred  # innovation or residual
    S = H @ cov_pred @ H.T + Q
    K = cov_pred @ H.T @ np.linalg.inv(S)
    mean = mean_pred + K @ y
    cov = (np.eye(len(mean)) - K @ H) @ cov_pred

    return mean, cov


def main():
    print(__file__ + " start!!")

    time = 0.0

    # State Vector [x y yaw v]'
    mean = np.zeros((4, 1))
    xTrue = np.zeros((4, 1))
    cov = np.eye(4)

    xDR = np.zeros((4, 1))  # Dead reckoning

    # history
    hmean = mean
    hxTrue = xTrue
    hxDR = xTrue
    hz = np.zeros((2, 1))
    
    # To run the simulation without automatically closing the plot
    plt.ion() 
    fig, ax = plt.subplots(1, 1)


    while SIM_TIME >= time:
        time += DT
        u = calc_input()
        xTrue, z, xDR = sim_step(xTrue, xDR, u)
        mean, cov = ekf_estimation(mean, cov, z, u)
        
        # store data history
        hmean = np.hstack((hmean, mean))
        hxDR = np.hstack((hxDR, xDR))
        hxTrue = np.hstack((hxTrue, xTrue))
        hz = np.hstack((hz, z))

        if show_animation:
            
            plt.cla()
            # for stopping simulation with the esc key.
            plt.gcf().canvas.mpl_connect('key_release_event',
                    lambda event: [exit(0) if event.key == 'escape' else None])
            # plt.plot(hz[0, :], hz[1, :], ".g")
            plt.plot(hxTrue[0, :].flatten(),
                     hxTrue[1, :].flatten(), "-b")
            plt.plot(hxDR[0, :].flatten(),
                     hxDR[1, :].flatten(), "-k")
            plt.plot(hmean[0, :].flatten(),
                     hmean[1, :].flatten(), "-r")
            plot_covariance_ellipse(mean[0, 0], mean[1, 0], cov)
            plt.axis("equal")
            plt.grid(True)
            plt.pause(0.001)


    print("Simulation finished. Close the plot window to exit.")
    plt.ioff()
    plt.show()
    

if __name__ == '__main__':
    main()
