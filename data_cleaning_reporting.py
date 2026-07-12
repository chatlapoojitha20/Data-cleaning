import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

def load_data(file_path):
    """Load data from CSV or Excel file"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.csv':
        return pd.read_csv(file_path)
    elif ext in ['.xlsx', '.xls']:
        return pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format. Use CSV or Excel.")

def clean_data(df):
    """Clean the dataset: handle missing values, duplicates, inconsistent data"""
    # Create a copy to avoid modifying original data
    cleaned_df = df.copy()
    
    print("=== Data Cleaning Report ===")
    print(f"Initial number of rows: {len(cleaned_df)}")
    
    # 1. Remove duplicates
    initial_duplicates = cleaned_df.duplicated().sum()
    cleaned_df = cleaned_df.drop_duplicates()
    print(f"Removed {initial_duplicates} duplicate rows")
    
    # 2. Handle missing values
    print("\nMissing values before cleaning:")
    print(cleaned_df.isnull().sum())
    
    # For numerical columns: fill with median
    numerical_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if cleaned_df[col].isnull().sum() > 0:
            median_val = cleaned_df[col].median()
            cleaned_df[col] = cleaned_df[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val}")
    
    # For categorical columns: fill with mode or "Unknown"
    categorical_cols = cleaned_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if cleaned_df[col].isnull().sum() > 0:
            mode_val = cleaned_df[col].mode()
            if not mode_val.empty:
                cleaned_df[col] = cleaned_df[col].fillna(mode_val[0])
                print(f"Filled missing values in '{col}' with mode: {mode_val[0]}")
            else:
                cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                print(f"Filled missing values in '{col}' with 'Unknown'")
    
    # 3. Standardize data formats (e.g., dates, strings)
    if 'join_date' in cleaned_df.columns:
        cleaned_df['join_date'] = pd.to_datetime(cleaned_df['join_date'], errors='coerce')
    
    print("\nMissing values after cleaning:")
    print(cleaned_df.isnull().sum())
    print(f"Final number of rows: {len(cleaned_df)}")
    
    return cleaned_df

def generate_summary_report(df, cleaned_df):
    """Generate a summary report with statistics"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"summary_report_{timestamp}.txt"
    
    with open(report_path, 'w') as f:
        f.write("=== Data Cleaning & Reporting Automation Summary ===\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("1. Original Data Statistics:\n")
        f.write(f"   Rows: {len(df)}\n")
        f.write(f"   Columns: {len(df.columns)}\n")
        f.write(f"   Column names: {list(df.columns)}\n\n")
        
        f.write("2. Cleaned Data Statistics:\n")
        f.write(f"   Rows: {len(cleaned_df)}\n")
        f.write(f"   Columns: {len(cleaned_df.columns)}\n\n")
        
        f.write("3. Cleaned Data Preview:\n")
        f.write(cleaned_df.head(10).to_string())
        f.write("\n\n")
        
        f.write("4. Numerical Column Statistics:\n")
        f.write(cleaned_df.describe().to_string())
        f.write("\n\n")
        
        f.write("5. Categorical Column Statistics:\n")
        for col in cleaned_df.select_dtypes(include=['object']).columns:
            f.write(f"\n   --- {col} ---\n")
            f.write(cleaned_df[col].value_counts().to_string())
    
    print(f"\nSummary report saved to: {report_path}")
    return report_path

def generate_visualizations(cleaned_df):
    """Generate visualizations from cleaned data"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    viz_dir = f"visualizations_{timestamp}"
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    
    # 1. Distribution of numerical columns
    numerical_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        plt.figure(figsize=(10, 6))
        sns.histplot(cleaned_df[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.savefig(f"{viz_dir}/distribution_{col}.png")
        plt.close()
    
    # 2. Count plots for categorical columns
    categorical_cols = cleaned_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        plt.figure(figsize=(12, 6))
        sns.countplot(data=cleaned_df, x=col)
        plt.title(f"Count of {col}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{viz_dir}/count_{col}.png")
        plt.close()
    
    # 3. Correlation heatmap (if there are at least 2 numerical columns)
    if len(numerical_cols) >= 2:
        plt.figure(figsize=(10, 8))
        correlation = cleaned_df[numerical_cols].corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(f"{viz_dir}/correlation_heatmap.png")
        plt.close()
    
    print(f"Visualizations saved to directory: {viz_dir}")
    return viz_dir

def save_cleaned_data(cleaned_df):
    """Save cleaned data to CSV and Excel files"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"cleaned_data_{timestamp}.csv"
    excel_path = f"cleaned_data_{timestamp}.xlsx"
    
    cleaned_df.to_csv(csv_path, index=False)
    cleaned_df.to_excel(excel_path, index=False)
    
    print(f"Cleaned data saved to:\n  - {csv_path}\n  - {excel_path}")
    return csv_path, excel_path

def main():
    """Main function to run the automation workflow"""
    print("=== Data Cleaning & Reporting Automation ===")
    
    # Load data
    input_file = "sample_data.csv"
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found!")
        return
    
    df = load_data(input_file)
    print(f"\nLoaded data from {input_file}")
    
    # Clean data
    cleaned_df = clean_data(df)
    
    # Save cleaned data
    save_cleaned_data(cleaned_df)
    
    # Generate summary report
    generate_summary_report(df, cleaned_df)
    
    # Generate visualizations
    generate_visualizations(cleaned_df)
    
    print("\n=== Automation Complete! ===")

if __name__ == "__main__":
    main()
