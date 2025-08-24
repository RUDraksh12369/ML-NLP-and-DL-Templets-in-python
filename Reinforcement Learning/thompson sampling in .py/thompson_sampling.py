# Importing the required libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
# Replace 'your_dataset.csv' with your actual dataset filename.
# Dataset format:
#   - Each row represents one round (trial).
#   - Each column represents one arm/option (e.g., ad).
#   - Each cell contains the reward (0 or 1) obtained if that arm was chosen.
dataset = pd.read_csv('your_dataset.csv')

# Implementing Thompson Sampling
import random
N = 10000  # Total number of rounds (simulations to run)
d = 10     # Total number of arms/options (e.g., number of ads)

ads_selected = []               # Stores the index of the ad selected at each round
numbers_of_rewards_1 = [0] * d  # Count of rewards=1 (successes) for each ad
numbers_of_rewards_0 = [0] * d  # Count of rewards=0 (failures) for each ad
total_reward = 0                # Cumulative reward across all rounds

# Core Thompson Sampling Loop
# For each round:
#   1. For every ad, sample a random value from its Beta distribution
#      (parameters are successes+1, failures+1).
#   2. Select the ad with the highest sampled value.
#   3. Observe the actual reward from the dataset.
#   4. Update the counts of successes/failures for the chosen ad.
#   5. Keep track of total reward and selections.
for n in range(0, N):
    ad = 0
    max_random = 0
    for i in range(0, d):
        # Draw a random sample from Beta distribution of ad i
        random_beta = random.betavariate(numbers_of_rewards_1[i] + 1,numbers_of_rewards_0[i] + 1)
        # Choose the ad with the maximum sampled value
        if random_beta > max_random:
            max_random = random_beta
            ad = i
    ads_selected.append(ad)
    # Get actual reward from dataset for selected ad at this round
    reward = dataset.values[n, ad]
    # Update success/failure counters based on reward
    if reward == 1:
        numbers_of_rewards_1[ad] += 1
    else:
        numbers_of_rewards_0[ad] += 1

    # Update total reward
    total_reward += reward

# Visualising the results
# Histogram of how many times each ad was selected.
plt.hist(ads_selected)
plt.title('Histogram of Ad Selections (Thompson Sampling)')
plt.xlabel('Ad Index')
plt.ylabel('Number of Times Each Ad Was Selected')
plt.show()
