
import pandas as pd

df = pd.read_csv("dataset/Resume.csv")

print("FIRST 5 RESUMES")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nRESUME CATEGORIES")
print(df["Category"].value_counts())

print("\nTOTAL CATEGORIES:", df["Category"].nunique())
