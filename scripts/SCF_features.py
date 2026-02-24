#This file as a whole is to be used for extracting the important features of the output files from the simulation so we can compare to our gold standards


# The logic is to access the files containing the right data of the distance file and then extract features from the file
#The features we are interested in are: 
# Total length
#Length of the total attached amino acids, Length of total free lengths
#Head and Tail length: This is the section that is not attached but it is protruding either at the beginning or at the end


base_path = "" # Path to where SCF run folders are stored
print(base_path)
folders = os.listdir(base_path)
processed = []
output_path = ""
output_file = os.path.join(output_path, "")  
#It is easy to calculate the total length of the protein

"""This section will access the files from each subfolder and get the totalmo.dist file and take the last row and assign the number of the first column as the total length of the protein"""
for folder in folders:
    distance_file = os.path.join(base_path, folder, "totalmo.dist")
    print(f"accessing file: {distance_file}")
    print(f"filepath is: {folder}")
    df = pd.read_csv(distance_file, delim_whitespace=True, header=None, skiprows=3)
    df = df.dropna()
    total_length = df.iloc[-1,0]
    print(total_length)
    processed.append([folder, total_length])
                     
df_features = pd.DataFrame(processed, columns =("Protein Name", "Total_length"))
df_features.to_excel(output_file, index = False)


base_path = ""    # Path to where SCF run folders are stored
print(base_path)
folders = os.listdir(base_path)
processed = []
output_path = ""
output_file = os.path.join(output_path, "")  
#Here I am defining the criteria for attachment which is supposed to be 1.2 monomer units. If it is more than 1.2 monomer units distance from surface then we do not consider it to be attached
attachment_distance = 1.2
for folder in folders:
    distance_file = os.path.join(base_path, folder, "totalmo.dist")
    df = pd.read_csv(distance_file, delim_whitespace=True, header=None, skiprows=3)
    df = df.dropna()
    free = False
    attachment = []
    total_attachment = 0
    total_free = 0
    total_length = 0
    for value in df.iloc[:,2]:
        if value >= attachment_distance:
            free = True
            total_free +=1
        else:
            total_attachment += 1
    total_length = total_free + total_attachment
    #attachment.append(total_attachment)
            
    #total_attachment = (df.iloc[:, 2]<attachment_distance).sum()
    print(f"attachment distance for {folder} is: {total_attachment} and free length is: {total_free} and total_length is: {total_length}")
    processed.append([folder, total_attachment, total_free, total_length])
    

df_features = pd.DataFrame(processed, columns =("Protein Name", "Total attached length", "Total Free length", "total length"))
df_features.to_excel(output_file, index = False)


"""This is the program to calculate the head sections that are not attached"""
base_path = ""
print(base_path)
folders = os.listdir(base_path)
data =[]
output_path = ""
output_file = os.path.join(output_path, "")  
#Here I defined the attachment length
attachment_distance = 1.2
for folder in folders:
    distance_file = os.path.join(base_path, folder, "totalmo.dist")
    #print(f"accessing file: {distance_file}")
    #print(f"filepath is: {folder}")
    df = pd.read_csv(distance_file, delim_whitespace=True, header=None, skiprows=3)
    df = df.dropna()
    headlengths = []
    head_length = 0
    last_head_value = None
  
    for value in df.iloc[:,2]:
        if value >= attachment_distance:
            head_length +=1
            last_head_value = value
            
        else:
            headlengths.append(head_length)
            break
    print(f"last head value of {folder} is : {last_head_value}")
    print(f"the head length of {folder} is {head_length}")
        
    data.append([folder] + headlengths)
overview_data_df = pd.DataFrame(data)
overview_data_df.to_excel(output_file, index = False)


"""This is the program to calculate the tail sections that are not attached"""

base_path = ""
print(base_path)
folders = os.listdir(base_path)
data =[]
output_path = ""
output_file = os.path.join(output_path, "")  
#Here I defined the attachment length
attachment_distance = 2.0
for folder in folders:
    distance_file = os.path.join(base_path, folder, "totalmo.dist")
    #print(f"accessing file: {distance_file}")
    #print(f"filepath is: {folder}")
    df = pd.read_csv(distance_file, delim_whitespace=True, header=None, skiprows=3)
    df = df.dropna()
    taillengths = []
    tail_length = 0
    last_tail_value = None
  
    for value in df.iloc[::-1,2]:
        if value >= attachment_distance:
            tail_length +=1
            last_tail_value = value
            
        else:
            taillengths.append(tail_length)
            break
    print(f"last tail value of {folder} is : {last_tail_value}")
    print(f"the tail length of {folder} is {tail_length}")
        
    data.append([folder] + taillengths)
overview_data_df = pd.DataFrame(data)
overview_data_df.to_excel(output_file, index = False)


""" We will calculate here simply the maximum height in a given protein"""

base_path = ""
print(base_path)
folders = os.listdir(base_path)
data =[]
output_path = ""
output_file = os.path.join(output_path, "max_height.xlsx")  
#Here I defined the attachment length
attachment_distance = 1.2
for folder in folders:
    distance_file = os.path.join(base_path, folder, "totalmo.dist")
    #print(f"accessing file: {distance_file}")
    #print(f"filepath is: {folder}")
    df = pd.read_csv(distance_file, delim_whitespace=True, header=None, skiprows=3)
    df = df.dropna()
    free = False
    max_height = df.iloc[:,2].max() 
    print(f"the max height in {folder} is: {max_height}")
    data.append([folder , max_height])

overview_data_df = pd.DataFrame(data, columns = ("protein name", "max height"))
overview_data_df.to_excel(output_file, index = False)
print("excel created successfully")




