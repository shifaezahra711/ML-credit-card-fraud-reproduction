import pandas as pd
import zipfile

file_path = "creditcard.csv"

with zipfile.ZipFile(file_path, 'r') as zip_ref:

    # Show files inside ZIP archive
    print("Files inside archive:", zip_ref.namelist())

    # Find CSV file
    csv_file = zip_ref.namelist()[0]

    # Load CSV directly from ZIP
    with zip_ref.open(csv_file) as file:
        df = pd.read_csv(file)

print("\nDataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nFraud Distribution:")
print(df["Class"].value_counts())