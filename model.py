"""PPO network from vietnh1009/Super-mario-bros-PPO-pytorch (MIT, (c) 2020 Viet Nguyen).

Same layer names and shapes as the original so its trained weights load unchanged.
"""
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 32
HIDDEN = 512


class PPO(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()
        self.conv1 = nn.Conv2d(num_inputs, CHANNELS, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(CHANNELS, CHANNELS, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(CHANNELS, CHANNELS, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(CHANNELS, CHANNELS, 3, stride=2, padding=1)
        self.linear = nn.Linear(CHANNELS * 6 * 6, HIDDEN)
        self.critic_linear = nn.Linear(HIDDEN, 1)
        self.actor_linear = nn.Linear(HIDDEN, num_actions)

    def forward(self, x):
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = F.relu(conv(x))
        x = self.linear(x.view(x.size(0), -1))
        return self.actor_linear(x), self.critic_linear(x)
