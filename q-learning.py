import gymnasium as gym
import math
import numpy as np
from datetime import datetime
from charts import plot_action_map
m = 20
n = 20
env = gym.make("MountainCar-v0", render_mode="rgb_array", goal_velocity=0.05)

def getindex(velocity, position):
    low = env.observation_space.low
    high = env.observation_space.high
    velocity_index = math.floor((velocity - low[1])/((high[1]-low[1]) / m))
    position_index = math.floor((position - low[0])/((high[0]-low[0]) / n))
    if(velocity_index == m):
        velocity_index -= 1
    if(position_index == n):
        position_index -= 1
    return (velocity_index,position_index)


# q_table shape (m,n,3) m = velocity_index , n = position_index , 3 is # of actions
q_table = np.full((m,n,3),0,dtype=float)
lr = 0.1
gamma = 0.99
rewards = []
first_success = False
first_success_round = -1
sucess_count = 0
for iterations in range(9000):
    step = 1
    acc_reward = 0
    observation,info = env.reset()
    while(True):
        # velocity += (action - 1) * force - cos(3 * position) * gravity
        current_velocity = observation[1]
        current_position = observation[0]
        index = getindex(current_velocity,current_position)
        action = np.argmax(q_table[index[0]][index[1]])

        observation,reward,terminated,truncation,_ = env.step(action)
        acc_reward += reward

        steped_velocity = observation[1]
        steped_position = observation[0]
        steped_index = getindex(steped_velocity,steped_position)

        # update q_table_now += lr*(reward+gamma*max(q_table_next)-q_table_now)
        if(terminated):
            q_table[index[0]][index[1]][action] += lr*(reward-q_table[index[0]][index[1]][action])
        else:
            q_table[index[0]][index[1]][action] += lr*(reward + gamma * np.max(q_table[steped_index[0]][steped_index[1]])-q_table[index[0]][index[1]][action])

        if(terminated):
            print('Sucess')
            if not first_success:
                first_success = True
                first_success_round = iterations
            sucess_count += 1
            break
        elif(truncation):
            print('Time out')
            break 
        step += 1
    print(f'Iteration {iterations+1}, Reward : {acc_reward}')
    rewards.append(acc_reward)
now = datetime.now()
np.save(file=now.strftime("./q_table/%Y-%m-%d %H:%M:%S"),arr=q_table)
print(f'First Sucess on round : {first_success_round} and total sucussed round is {sucess_count}')
env.close()
# # left min = -0.94452 max = -0.4113195
# # right min = -0.5519376
