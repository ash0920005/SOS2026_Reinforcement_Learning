import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from torch.distributions import Categorical

# Initialize environment
env = gym.make("CartPole-v1")

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4,128)
        self.actor = nn.Linear(128,2)
        self.critic = nn.Linear(128,1)
    def forward(self,x):
        x = torch.relu(self.fc(x))
        policy_logits = self.actor(x)
        value = self.critic(x)
        return policy_logits,value


num_episodes = 800
gamma = 0.99
model = ActorCritic()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for i in range(num_episodes):
    state, _ = env.reset()
    done = False
    episode_reward = 0
    I = 1
    while not done:
        state_t = torch.FloatTensor(state)
        logits,value = model(state_t)
        probs = torch.softmax(logits,dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        next_state, reward, terminated, truncated, info = env.step(action.item())
        episode_reward += reward
        done = terminated or truncated
        next_state_t = torch.FloatTensor(next_state)
        with torch.no_grad():
            _,next_value = model(next_state_t)
        delta = reward + gamma*next_value*(1-done) - value
        critic_loss = delta.pow(2)
        actor_loss = -I*delta.detach() * log_prob
        loss = critic_loss + actor_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        state = next_state
        I = gamma * I
    if i % 10 == 0:
        print(f"Episode {i}: Reward = {episode_reward:.1f}")
env.close()
        
