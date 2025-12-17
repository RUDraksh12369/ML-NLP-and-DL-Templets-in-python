import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Replace 'your_dataset.csv' with your actual dataset.
# The dataset should have one row per round and one column per option/arm.
dataset = pd.read_csv('your_dataset.csv')

import math
N = 10000  # Number of rounds (iterations)
d = 10     # Number of options/arms (e.g., ads)
ads_selected = []               # Stores the index of selected ad per round
numbers_of_selections = [0] * d # Count of how many times each ad has been selected
sums_of_rewards = [0] * d       # Sum of rewards for each ad
total_reward = 0                # Cumulative reward

# 5. UCB Algorithm Simulation
for n in range(0, N):
    ad = 0
    max_upper_bound = 0
    for i in range(0, d):
        if numbers_of_selections[i] > 0:
            # Calculate average reward of the ad so far
            average_reward = sums_of_rewards[i] / numbers_of_selections[i]
            # Calculate the confidence interval term
            delta_i = math.sqrt(3/2 * math.log(n + 1) / numbers_of_selections[i])
            # Upper Confidence Bound
            upper_bound = average_reward + delta_i
        else:
            # Assign a very large number to ensure each ad is selected at least once
            upper_bound = 1e400        
        # Check if this ad has the highest UCB so far
        if upper_bound > max_upper_bound:
            max_upper_bound = upper_bound
            ad = i
    # Select the ad with the highest UCB
    ads_selected.append(ad)
    numbers_of_selections[ad] += 1
    
    # Get the reward from the dataset (0 or 1 in this example)
    reward = dataset.values[n, ad]
    sums_of_rewards[ad] += reward
    total_reward += reward


plt.hist(ads_selected)
plt.title('Histogram of ads selections')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.show()
