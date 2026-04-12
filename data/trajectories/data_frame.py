import pandas as pd 
df=pd.read_csv("data/trajectories/factory_trajectories_test.csv")
print(df.head(10))
df2=pd.read_csv("data/trajectories/factory_trajectories_train.csv")
print(df2.head(10))
df3=pd.read_csv("data/trajectories/factory_trajectories_val.csv")
print(df3.head(10))
