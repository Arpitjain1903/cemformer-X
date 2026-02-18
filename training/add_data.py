
import pandas as pd

print("Preparing trajectory data...")

# Train set
train = pd.read_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_train.csv')
train['target_c3s'] = train['Alite_C3S_pct']
train['target_co2'] = train['total_CO2_kg']
train['target_return'] = train['reward']
train.to_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_train.csv', index=False)
print("✓ Train set updated")

# Val set
val = pd.read_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_val.csv')
val['target_c3s'] = val['Alite_C3S_pct']
val['target_co2'] = val['total_CO2_kg']
val['target_return'] = val['reward']
val.to_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_val.csv', index=False)
print("✓ Val set updated")

# Test set
test = pd.read_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_test.csv')
test['target_c3s'] = test['Alite_C3S_pct']
test['target_co2'] = test['total_CO2_kg']
test['target_return'] = test['reward']
test.to_csv('D:/arpit/cemformer/data/trajectories/factory_trajectories_test.csv', index=False)
print("✓ Test set updated")

print("\n✅ All trajectory files prepared!")