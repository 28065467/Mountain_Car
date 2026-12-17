import gymnasium as gym
import random
env = gym.make("MountainCar-v0", render_mode="rgb_array", goal_velocity=0.05)

observation,info = env.reset()

print(f'Start position = {observation[0]}')
round = 1
force = 0.001
gravity = 0.0025
acc_reward = 0

while(True):

    velocity = observation[1]
    position = observation[0]

    action = random.randint(0,2)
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