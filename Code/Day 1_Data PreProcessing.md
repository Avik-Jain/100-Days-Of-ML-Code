# Data PreProcessing
<p align="center">
  <img src="https://github.com/Avik-Jain/100-Days-Of-ML-Code/blob/master/Info-graphs/Day%201.jpg">
</p>

As shown in the infograph we will break down data preprocessing in 6 essential steps.
Get the dataset from [here](https://github.com/Avik-Jain/100-Days-Of-ML-Code/tree/master/datasets) that is used in this example

## Step 1: Importing the libraries
```Python
import numpy as np
import pandas as pd
```
## Step 2: Importing dataset
```python
dataset = pd.read_csv('Data.csv')
X = dataset.iloc[ : , :-1].values
Y = dataset.iloc[ : , 3].values
```
## Step 3: Handling the missing data
```python
from sklearn.impute import SimpleImputer
# replacing the missing values with mean
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[ : , 1:3] = imputer.fit_transform(X[ : , 1:3])
```
## Step 4: Encoding categorical data
```python
# LabelEncoder for target variable
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['Purchased_en'] = le.fit_transform(Y) #creating a new column to store the encoded value
```
### Creating a dummy variable
```python
# OneHotEncoder for the fatures variable
    # - Encoding with Pandas
    # - Encoding with Scikit Learn

Country_en_pandas = pd.get_dummies(df['Country'])
Country_en_pandas_dataset = pd.concat([df,Country_en_pandas], axis=1)

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# ct = ColumnTransformer(transformers=[()] ,remainder='')
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [0])] ,remainder='passthrough')

ohe = OneHotEncoder()

# combining the encoded data with the dataset
df_transformed = ct.fit_transform(df)

df_transformed
# since scikit learn transforms the dataset into NumPy array so it excludes the header row, we need to add it manually
df_header = ct.get_feature_names_out()

# converting it to pandas dataframe
df_encoded = pd.DataFrame(df_transformed, columns=df_header)
```
## Step 5: Splitting the datasets into training sets and Test sets 
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
```

## Step 6: Feature Scaling
```python
from sklearn.preprocessing import StandardScaler
std_scl = StandardScaler()
X_train_std_scl = std_scl.fit_transform(X_train)
X_test_std_scl = std.transform(X_test)
```
### Done :smile:
