import seaborn as sns
import pandas as pd

df = sns.load_dataset("iris")
df.to_csv("data/raw/iris.csv", index=False)
print("Saved iris.csv")
