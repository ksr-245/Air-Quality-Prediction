import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set Seaborn style
sns.set(style="whitegrid")

# -------------------------------
# 1. Create folder to save plots
# -------------------------------
os.makedirs("reports/eda", exist_ok=True)  # Automatically creates folder inside project

# -------------------------------
# 2. Load Processed Data
# -------------------------------
data = pd.read_csv("data/processed/cleaned_air_quality.csv")  # Fixed path
features = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']

# Keep all rows (imputed values from preprocessing)
data = data[features]
print("Cleaned Shape:", data.shape)

# -------------------------------
# 3. Correlation Heatmap
# -------------------------------
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("reports/eda/correlation_heatmap.png")  # Saves inside project
plt.close()

# -------------------------------
# 4. PM2.5 Distribution
# -------------------------------
plt.figure(figsize=(8,5))
sns.histplot(data['PM2.5'], bins=50, kde=True, color='skyblue')
plt.title("PM2.5 Distribution")
plt.xlabel("PM2.5")
plt.ylabel("Frequency")
plt.savefig("reports/eda/pm25_distribution.png")
plt.close()

# -------------------------------
# 5. Scatter Plots of Features vs PM2.5
# -------------------------------
for feature in ['PM10', 'NO2', 'SO2', 'CO', 'O3']:
    plt.figure(figsize=(7,5))
    sns.scatterplot(x=data[feature], y=data['PM2.5'])
    plt.title(f"{feature} vs PM2.5")
    plt.xlabel(feature)
    plt.ylabel("PM2.5")
    plt.savefig(f"reports/eda/{feature}_vs_PM25.png")
    plt.close()

print("EDA completed! All plots saved in 'reports/eda/' folder.")