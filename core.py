import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import seaborn as sns
import squarify
import os

# --- CONFIGURATION ---
# Display settings for better console output
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

def load_data():
    """Loads the dataset from the data folder."""
    print("Step 1: Loading data...")
    path = "data/OnlineRetail.csv"
    try:
        df = pd.read_csv(path, encoding='ISO-8859-1')
        return df
    except FileNotFoundError:
        print(f"Error: The file was not found at {path}. Please check your folders.")
        return None

def preprocess_data(df):
    """Cleans the data: handles nulls, cancellations, and types."""
    print("Step 2: Cleaning data...")
    # Remove rows without Customer ID
    df.dropna(subset=['CustomerID'], inplace=True)
    
    # Remove cancelled orders (starting with 'C')
    df = df[~df['InvoiceNo'].str.contains('C', na=False)]
    
    # Keep only positive quantities and prices
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # Create Total Revenue column
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    
    # Format date
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df

def calculate_rfm(df):
    """Calculates Recency, Frequency, and Monetary metrics."""
    print("Step 3: Calculating RFM metrics...")
    # Reference date (one day after the last transaction)
    today_date = df['InvoiceDate'].max() + dt.timedelta(days=1)
    
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda date: (today_date - date.max()).days, # Recency
        'InvoiceNo': lambda num: num.nunique(),                     # Frequency
        'TotalAmount': lambda price: price.sum()                    # Monetary
    })
    
    rfm.columns = ['Recency', 'Frequency', 'Monetary']
    return rfm

def segment_customers(rfm):
    """Scores customers and assigns segments based on RFM rules."""
    print("Step 4: Segmenting customers...")
    # Scoring from 1 (lowest) to 5 (highest)
    rfm["recency_score"] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1])
    rfm["frequency_score"] = pd.qcut(rfm['Frequency'].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    rfm["monetary_score"] = pd.qcut(rfm['Monetary'], 5, labels=[1, 2, 3, 4, 5])
    
    # Create a combined RF Score (ignoring Monetary for segmentation is standard)
    rfm["RFM_SCORE"] = (rfm['recency_score'].astype(str) + rfm['frequency_score'].astype(str))
    
    # Professional Segmentation Map
    seg_map = {
        r'[1-2][1-2]': 'Hibernating',
        r'[1-2][3-4]': 'At Risk',
        r'[1-2]5': 'Can\'t Lose',
        r'3[1-2]': 'About to Sleep',
        r'33': 'Need Attention',
        r'[3-4][4-5]': 'Loyal Customers',
        r'41': 'Promising',
        r'51': 'New Customers',
        r'[4-5][2-3]': 'Potential Loyalists',
        r'5[4-5]': 'Champions'
    }
    
    rfm['segment'] = rfm['RFM_SCORE'].replace(seg_map, regex=True)
    return rfm

def visualize_and_save(rfm):
    """Generates a Treemap and saves results to the output folder."""
    print("Step 5: Visualizing and saving results...")
    
    # Ensure output directory exists
    if not os.path.exists('output'):
        os.makedirs('output')

    # Save CSV
    rfm.to_csv("output/rfm_results.csv")
    
    # Plotting
    df_segments = rfm['segment'].value_counts().reset_index()
    df_segments.columns = ['segment', 'count']
    
    plt.figure(figsize=(12, 8))
    squarify.plot(sizes=df_segments['count'], label=df_segments['segment'], alpha=0.8, 
                  color=sns.color_palette("Spectral", len(df_segments)))
    plt.title("Customer Segmentation Map (RFM Analysis)", fontsize=18)
    plt.axis('off')
    
    # Save Image
    plt.savefig("output/segmentation_chart.png")
    print("Visualization saved to output/segmentation_chart.png")
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    df_raw = load_data()
    if df_raw is not None:
        df_clean = preprocess_data(df_raw)
        rfm_metrics = calculate_rfm(df_clean)
        rfm_final = segment_customers(rfm_metrics)
        
        print("\n--- SAMPLE RESULTS ---")
        print(rfm_final[['Recency', 'Frequency', 'Monetary', 'segment']].head())
        
        visualize_and_save(rfm_final)
        print("\nSuccess! Project completed.")