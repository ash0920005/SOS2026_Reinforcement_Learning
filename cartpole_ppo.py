import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from torch.distributions import Categorical

# Initialize environment
env = gym.make("CartPole-v1")

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,2)
        )
    def forward(self,x):
        logits = self.net(x)
        return torch.softmax(logits, dim=1)

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,1)
        )
    def forward(self,x):
        return self.net(x)

actor = Actor()
critic = Critic()
optA = optim.Adam(actor.parameters(), lr = 3e-4)
optC = optim.Adam(critic.parameters(), lr =1e-3)
states = []
actions = []
rewards = []
dones = []
log_probs = []
values = []
num_episodes = 800
gamma = 0.99
rollout_size = 2048
total_steps = 0
state, _ = env.reset()
episode_reward = 0
def calculate_returns(rewards,dones):
    returns = []
    G = 0
    for r,d in zip(reversed(rewards), reversed(dones)):
        if d:
            G = 0
        G = G*gamma + r
        returns.insert(0,G)
    return returns

while total_steps < 100000:
    states.clear()
    actions.clear()
    rewards.clear()
    dones.clear()
    log_probs.clear()
    values.clear()
    while len(states) < rollout_size:
        total_steps += 1 
        state_t = torch.FloatTensor(state).unsqueeze(0)
        probs = actor(state_t)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        value = critic(state_t)
        next_state, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        episode_reward += reward
        states.append(state.copy())
        actions.append(action.item())
        rewards.append(reward)
        dones.append(done)
        log_probs.append(log_prob.item())
        values.append(value.item())
        state = next_state
        if done:
            print(episode_reward)
            episode_reward = 0
            state, _ = env.reset()
    returns = calculate_returns(rewards,dones)
    advantages = []
    for R,V in zip(returns,values):
        advantages.append(R - V)
    states_t = torch.FloatTensor(np.array(states))
    actions_t = torch.LongTensor(actions)
    old_log_probs = torch.FloatTensor(log_probs)
    returns = torch.FloatTensor(returns)
    advantages = torch.FloatTensor(advantages)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for epoch in range(10):
        new_probs = actor(states_t)
        dist = Categorical(new_probs)
        new_log_probs = dist.log_prob(actions_t)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio*advantages
        surr2 = torch.clamp(ratio, 0.8,1.2)*advantages
        actor_loss = -torch.min(surr1,surr2).mean()
        optA.zero_grad()
        actor_loss.backward()
        optA.step()
        predicted_values = critic(states_t).squeeze()
        critic_loss = nn.MSELoss()(predicted_values,returns)
        optC.zero_grad()
        critic_loss.backward()
        optC.step()



