import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
# Load Excel file
df = pd.read_excel("Superstore.xlsx")

# Display first 5 rows
print(df.head())

# Display information about the dataset
print("\nDataset Information:")
print(df.info())

# Display column names
print("\nColumns:")
print(df.columns)

# ================================
# Customer Wise Summary
# ================================

customer_data = df.groupby(['Customer ID', 'Customer Name']).agg({
    'Sales': 'sum',
    'Profit': 'sum',
    'Quantity': 'sum'
}).reset_index()

print("\nCustomer Summary:")
print(customer_data.head())

print("\nTotal Customers:", len(customer_data))
# ======================================
# Feature Selection
# ======================================

features = customer_data[['Sales', 'Profit', 'Quantity']]

# Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

print("\nData Scaled Successfully!")

# ======================================
# K-Means Clustering
# ======================================

kmeans = KMeans(n_clusters=4, random_state=42)

customer_data['Cluster'] = kmeans.fit_predict(scaled_data)

print("\nCustomer Segments Created Successfully!")

print(customer_data.head())
# ======================================
# Customer Segmentation Visualization
# ======================================

plt.figure(figsize=(10,6))

plt.scatter(
    customer_data['Sales'],
    customer_data['Profit'],
    c=customer_data['Cluster'],
    cmap='viridis',
    s=60
)

plt.title("Customer Segmentation")
plt.xlabel("Sales")
plt.ylabel("Profit")

plt.colorbar(label="Cluster")

plt.grid 
plt.savefig("customer_segmentation.png", dpi=300, bbox_inches="tight")
plt.close()
# ======================================
# Save Customer Segments
# ======================================

customer_data.to_csv("customer_segments.csv", index=False)

print("\nCustomer segments saved successfully!")
