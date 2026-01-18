import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

# Save the file Path to variable for easier access
file_path = "nyc_housing_base.csv"

# Read the dataset and store in dataframe titled nyc_housing_base
nyc_housing_base = pd.read_csv(file_path)

# Drop missing values
filtered_data = nyc_housing_base.dropna(axis = 0).copy()

# Encoding maps
borough_y_map = {'MN': 0, 'SI': 1, 'BK': 2, 'QN': 3}

# Encode Data
filtered_data['borough_y'] = filtered_data['borough_y'].map(borough_y_map)

# Features values
Features = ['borough_x', 'block', 'lot', 'zip_code', 'borough_y', 'yearbuilt', 'lotarea', 'bldgarea', 
'resarea', 'comarea', 'unitsres', 'unitstotal', 'numfloors', 'latitude', 'longitude', 'landuse', 'building_age']
X = filtered_data[Features]
# Target
y = filtered_data.sale_price

# Train Test Split
train_X, test_X, train_y, test_y = train_test_split(X, y, random_state = 42)

# Define Model
regression_model = RandomForestRegressor(random_state = 42)
# Fitting the model
regression_model.fit(train_X, train_y)

# Evalute the Model
model_evaluation = regression_model.predict(test_X)
print("Mean Absolute Error: ", mean_absolute_error(model_evaluation, test_y))

# User Input
xborough = int(input("Enter borough_x: "))
block = int(input("Enter Tax Block Number: "))
lot = int(input("Enter Lot: "))
zipcode = int(input("Enter zip code: "))
yborough = input("Enter borough code(MN, SI, BK, QN): ").upper()
yearbuilt = int(input("Enter Year Built: "))
lotarea = int(input("Enter lot area: "))
bldgarea = int(input("Enter Building Area(sq ft): "))
resarea = int(input("Enter Residential Area(sq ft): "))
comarea = int(input("Enter Commercial Area(sq ft): "))
unitsres = int(input("Enter Number of Residential Units: "))
unitstotal = int(input("Enter Number of total units: "))
numfloors = int(input("Enter Number of floors: "))
latitude = float(input("Enter latitude(e.g 40.7xxx): "))
longitude = float(input("Enter longitude(e.g -74.0xxx): "))
landuse = int(input("Enter Type of land use for the property(e.g 2): "))
building_age = int(input("Enter age of the building: "))
yborough_encoded = borough_y_map[yborough]

user_input = [[xborough, block, lot, zipcode, yborough_encoded, yearbuilt, lotarea, bldgarea, resarea, 
comarea, unitsres, unitstotal, numfloors, latitude, longitude, landuse, building_age]]

# Prediction
price_predictor = regression_model.predict(user_input)[0]

# Output
print("\n === RESULTS === ")
print("Predicted Price: ", price_predictor)


