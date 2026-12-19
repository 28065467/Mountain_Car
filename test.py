import gymnasium as gym
import math
import numpy as np
env = gym.make("MountainCar-v0", render_mode="human", goal_velocity=0.05)

observation,info = env.reset()

print(f'Start position = {observation[0]}')
round = 1
acc_reward = 0
m = 20
n = 20
q = np.empty([m,n])
print(q.shape)
while(True):
    # velocity += (action - 1) * force - cos(3 * position) * gravity
    velocity = observation[1]
    position = observation[0]
    if position >= -0.52:
        if velocity <=0:
            action = 0
        else:
            action = 2
    else:
        if velocity <= 0:
            action = 0
        else:
            action = 2
    # action = random.randint(0,2)
    observation,reward,terminated,truncation,_ = env.step(action)
    acc_reward += reward
    print(f'Round :{round}, velocity = {observation[1]} , position = {observation[0]}, reward = {acc_reward}')
    if(terminated):
        print('Sucess')
        break
    elif(truncation):
        print('Time out')
        break
    round += 1
env.close()
# left min = -0.94452 max = -0.4113195
# right min = -0.5519376
