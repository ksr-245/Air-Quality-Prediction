import matplotlib.pyplot as plt
import pandas as pd

# Sample input-output data
data = {
    "PM10": [50, 100, 150, 200, 75],
    "NO2": [15, 30, 50, 70, 25],
    "SO2": [2, 5, 8, 12, 3],
    "CO": [0.4, 0.8, 1.2, 2.0, 0.6],
    "O3": [5, 10, 15, 20, 8],
    "Predicted PM2.5 (µg/m³)": ["12–16","28–32","40–45","55–60","20–25"],
    "AQI Category": ["Good","Moderate","Poor","Poor","Moderate"]
}

df = pd.DataFrame(data)

# Create figure
fig, ax = plt.subplots(figsize=(10, 2))
ax.axis('off')
tbl = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')

# Style table
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.auto_set_column_width(col=list(range(len(df.columns))))

# Save as image
plt.savefig("sample_predictions_table.png", bbox_inches='tight', dpi=300)
plt.show()