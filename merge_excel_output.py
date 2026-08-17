import pandas as pd
import os
import glob
import re
from pathlib import Path

def merge_excel_files(folder_path, output_filename="merged_output.xlsx"):
    """
    Merges multiple Excel/CSV files from a folder into a single Excel file.
    Files are processed in sequential order based on batch numbers.
    
    Parameters:
    folder_path (str): Path to folder containing Excel/CSV files
    output_filename (str): Name of output Excel file
    
    Returns:
    str: Path to the merged file
    """
    
    # Get all Excel and CSV files from the folder
    excel_files = glob.glob(os.path.join(folder_path, "*.xlsx")) + \
                  glob.glob(os.path.join(folder_path, "*.xls")) + \
                  glob.glob(os.path.join(folder_path, "*.csv"))
    
    if not excel_files:
        raise ValueError(f"No Excel or CSV files found in {folder_path}")
    
    # Sort files by batch number (extract numbers from filename)
    def extract_batch_number(filename):
        # Extract numbers from filename for sorting
        numbers = re.findall(r'\d+', os.path.basename(filename))
        return int(numbers[0]) if numbers else 0
    
    excel_files.sort(key=extract_batch_number)
    
    print(f"Found {len(excel_files)} files to merge:")
    for file in excel_files:
        print(f"  - {os.path.basename(file)}")
    
    # List to store all dataframes
    all_dataframes = []
    
    # Process each file
    for file_path in excel_files:
        try:
            # Read file based on extension
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            
            # Remove the first column if it's an unnamed index column
            if 'Unnamed: 0' in df.columns:
                df = df.drop('Unnamed: 0', axis=1)
            
            # Add batch info column to track source file
            # batch_name = os.path.splitext(os.path.basename(file_path))[0]
            # df['batch_source'] = batch_name
            
            all_dataframes.append(df)
            print(f"Processed: {os.path.basename(file_path)} - {len(df)} rows")
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue
    
    if not all_dataframes:
        raise ValueError("No files were successfully processed")
    
    # Merge all dataframes maintaining the sequence
    merged_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Reset index to maintain sequence
    merged_df.reset_index(drop=True, inplace=True)
    
    # Save to Excel file
    output_path = os.path.join(folder_path, output_filename)
    merged_df.to_excel(output_path, index=False)
    
    print(f"\nMerge completed!")
    print(f"Total rows: {len(merged_df)}")
    print(f"Columns: {list(merged_df.columns)}")
    print(f"Output file: {output_path}")
    
    if 'filename' in merged_df.columns:
        merged_df['filename'] = merged_df['filename'].str.replace(r'Batch \d+/', '', regex=True)
    
    return output_path, merged_df

def main():
    """
    Main function to execute the merge operation
    """
    # Get folder path from user
    folder_path = input("Enter the folder path containing Excel/CSV files: ").strip()
    
    # Validate folder exists
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist!")
        return
    
    # Get output filename
    output_filename = input("Enter output filename (default: merged_number_plates.xlsx): ").strip()
    if not output_filename:
        output_filename = "merged_number_plates.xlsx"
    
    # Ensure .xlsx extension
    if not output_filename.endswith('.xlsx'):
        output_filename += '.xlsx'
    
    try:
        merged_file_path, merged_data = merge_excel_files(folder_path, output_filename)
        print(f"\nSuccessfully merged files into: {merged_file_path}")
        print(f"Final dataset shape: {merged_data.shape}")
        
        # Display first few rows
        print(f"\nFirst 5 rows of merged data:")
        print(merged_data.head())
        
        # Display summary
        print(f"\nSummary:")
        # print(f"- Total files processed: {len(merged_data['batch_source'].unique())}")
        print(f"- Total records: {len(merged_data)}")
        print(f"- Columns: {', '.join(merged_data.columns)}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()