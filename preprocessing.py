
import pandas as pd
import re

# Load dataset
df = pd.read_csv("dataset/Resume.csv")

# Remove missing values
df = df.dropna(subset=["Resume_str", "Category"])

# Clean resume text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Apply cleaning
df["cleaned_resume"] = df["Resume_str"].apply(clean_text)

# Remove empty resumes
df = df[df["cleaned_resume"] != ""]

# Save cleaned dataset
df.to_csv("cleaned_resume.csv", index=False)

print("Data cleaning completed!")
print("Dataset shape:", df.shape)
print("Cleaned dataset saved successfully!")
