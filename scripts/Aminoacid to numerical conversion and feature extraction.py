#This is the code used to convert the amino acid sequence from one letter series into numerical series 
import pandas as pd
import os
import shutil

# Define the reference array
reference_array = {
    'A': 2, 'V': 2, 'I': 2, 'L': 2, 'P': 2, 'F': 2, 'M': 2, 'G': 2, 'W': 2, 'D' : 3, 'E': 3, 'R': 4, 'K': 4, 'H': 5
}

def transform_string(data):
    # Convert to uppercase and transform based on reference array
    data = data.upper()
    transformed_data = [reference_array.get(char, 1) for char in data]
    
    # Ensure the first amino acid is type 4 and the last one is type 3
    if transformed_data:
        transformed_data[0] = 4
        transformed_data[-1] = 3
    
    # Process the transformed data
    output = []
    current_type = transformed_data[0]
    count = 1
    
    for i in range(1, len(transformed_data)):
        if transformed_data[i] == current_type:
            count += 1
        else:
            output.append(f"{count} {current_type}")
            current_type = transformed_data[i]
            count = 1
    
    # Append the final count
    output.append(f"{count} {current_type}")
    
    return "\n".join(output), transformed_data  # Return both transformed string and list

def get_summary(transformed_data):
    total_ones = transformed_data.count(1)
    total_twos = transformed_data.count(2)
    total_threes = transformed_data.count(3)
    total_fours = transformed_data.count(4)
    total_fives = transformed_data.count(5)
    total_length = len(transformed_data)
    return total_ones, total_twos, total_threes, total_fours, total_fives, total_length

def sanitize_filename(filename, max_length=100):
    # Replace spaces with underscores and remove invalid characters
    sanitized = filename.replace(" ", "_")
    sanitized = "".join(c for c in sanitized if c.isalnum() or c in ('_', '-', '.'))
    
    # Truncate if the filename is too long
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
    
    return sanitized

# Specify the path to the database excel file in onedrive
one_drive_directory = ""  # Update this path
excel_file = os.path.join(one_drive_directory, '')  # Update the filename

# Read the Excel file
df = pd.read_excel(excel_file)

# The sequence is in the last column so identify the last column and transform the sequence
def transform_last_filled_column(row):
    last_filled_col = row.dropna().iloc[-1]  # Identify the last filled column value
    transformed_value, transformed_data = transform_string(last_filled_col)
    return transformed_value, transformed_data

# Apply the transformation to each row and extract additional information
df['TransformedString'], df['TransformedData'] = zip(*df.apply(transform_last_filled_column, axis=1))

# Calculate summaries for Excel file
df['TotalOnes'], df['TotalTwos'], df['TotalThrees'], df['TotalFours'], df['TotalFives'], df['TotalLength'] = zip(*df['TransformedData'].map(get_summary))

# Save the new data with the transformed string column and keeping the other info as such to a new excel file in OneDrive (with identifiers)
output_file_with_identifiers = os.path.join(one_drive_directory, 'BelowpH6.5_Transformed_ID.xlsx')
df.to_excel(output_file_with_identifiers, index=False)

# Create a second excel only with serial number and transformed data (without identifiers)
transformed_only_df = pd.DataFrame({
    'SerialNumber': range(1, len(df) + 1),
    'TransformedString': df['TransformedString'],
    'TotalOnes': df['TotalOnes'],            # Hydrophilic
    'TotalTwos': df['TotalTwos'],            #Hydrophobic
    'TotalThrees': df['TotalThrees'],        #Charged
    'TotalFours': df['TotalFours'],          #Charged
    'TotalFives': df['TotalFives']           #Histidine 
    'TotalLength': df['TotalLength']         #Length of protein
})

# Directory to save individual text files
output_dir = os.path.join(one_drive_directory, 'Txt_files')

os.makedirs(output_dir, exist_ok=True)  # Create directory if it doesn't exist
