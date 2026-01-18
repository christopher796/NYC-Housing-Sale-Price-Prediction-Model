NYC HOUSING SALE PRICE PREDICTION:
This project builds a machine learning model to predict New York City housing sale prices using property charecteristics, geographical information, and zoning-related features.
The goal is to explore real-world real estate data, apply proper preprocessing, and evaluate regression model performance using industry-standard metrics.

PROJECT OVERVIEW:
New York City housing prices vary widely based on location, building size, usage type and property structure. This project uses historical housing data to train a regression model that 
estimates the sale price of a property.

KEY OBJECTIVES:
1. Clean and preprocess a real-world housing dataset.
2. Engineer meaningful features for price prediction.
3. Train and evaluate a regression model.
4. Understand model limitations and performance trade-offs.

MODEL USED:
1. RandomForestRegressor(scikit-learn).
2. Train/Test Split for validation.
3. Performance evaluated using Mean Absolute Error(MAE).

   Random Forest was chosen because it:
   1. Handles non-linear relationships well.
   2. is robust to outliers
   3. Works effectively with mixed feature types.
  
DATA DESCRIPTION:
The dataset contains NYC Property sale records with features related to:

KEY FEATURES:
1. borough_x - Numerical borough identifier from the original dataset.
2. block - Tax block number identifying a city block within a borough.
3. lot - Tax lot number identifying a specific parcel within a block.
4. zip_code - Property ZIP code.
5. borough_y - Encoded borough label (Manhattan, Brooklyn, Queens, Staten Island).
6. yearbuilt - Year the building was constructed.
7. lotarea - Land area (sq ft)
8. bldgarea - Total building area (sq ft)
9. resarea - Residential Floor area (sq ft)
10. comarea - Commercial floor area (sq ft)
11. unitsres - Number of residential units.
12. unitstotal - Total number of units.
13. numfloors - Number of floors.
14. latitude, longitude - Geographical coordinates.
15. land_use - Property zoning.
16. building_age - Age of the building.

Target variable:
1. sale_price - Final sale price of the property.

DATA PREPROCESSING:
1. Removed missing values.
2. Fixed pandas SettingWithCopyWarning using .copy().
3. Encoded categorical variables (e.g., borough).
4. Removed invalid zero values in area-related columns.
5. Controlled extreme outliers to reduce skew.

MODEL PERFORMANCE:
1. MAE (Mean Absolute Error): 449,000 USD.
2. Target price range: 280,000 - 9.7 Million USD.

FUTURE IMPROVEMENTS:
1. Apply log transformation to sale prices.
2. Tune hyperparameters using GridSearchCV.
3. Try Gradient boosting / XGBoost models
4. Perform cross-validation.
5. Add neighborhood clustering using latitude & longitud.
6. Deploy as a simple web or CLI application.

AUTHOR: Christopher Wainaina Ndaru, Machine Learning & Data Science Enthusiast.
