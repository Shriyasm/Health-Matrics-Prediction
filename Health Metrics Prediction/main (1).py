#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


#%%
df=pd.read_csv(r"C:\Users\smrut\OneDrive\Desktop\PREDICTIVE ANALYSIS\health metrics Dataset.csv")
df.head()
#%%
df["BMI Category"].unique()
#%%
df.columns
#%%
df.drop(columns=["Occupation","Quality of Sleep","Person ID","Sleep Disorder"],inplace=True)
#%%
df
#%%
df.describe()
#%%
df.info()
#%%
df.isna().sum()
#%%
df.shape
#%%
print("The Unique Value Of Gender:", df["Gender"].unique())
print("Unique Value Of Age:", df["Age"].unique())
print("Unique Value Of Sleep Duration:", df["Sleep Duration"].unique())
print("Unique Value Of Physical Activity Level:", df["Physical Activity Level"].unique())  # Added parentheses
print("Physical Stress Level:", df["Stress Level"].unique())
print("BMI Category:", df["BMI Category"].unique())
print("Blood Pressure:", df["Blood Pressure"].unique())
print("Heart Rate:", df["Heart Rate"].unique())
print("Daily Steps:", df["Daily Steps"].unique())

#%%
# Histograms for each feature
features = ['Age', 'Sleep Duration', 'Physical Activity Level', 'Stress Level', 'Heart Rate', 'Daily Steps']
plt.figure(figsize=(15, 10))
for i, feature in enumerate(features, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[feature], bins=30, kde=True)
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

#%% md
# Encode The CategoricalData 
#%%
df.columns
#%%
# Scatter plots to explore relationships
plt.figure(figsize=(12, 8))
sns.scatterplot(data=df, x='Stress Level', y='Heart Rate', hue='BMI Category', palette='viridis')
plt.title('Stress Level vs Heart Rate')
plt.xlabel('Stress Level')
plt.ylabel('Heart Rate')
plt.legend(title='BMI Category')
plt.show()

#%%
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df["Gender"]=le.fit_transform(df[["Gender"]])
#%%
from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df["BMI Category"]=le.fit_transform(df[["BMI Category"]])
#%% md
# The Value Of Daily Step Is Very Large So We Do Scaling
#%%
from sklearn.preprocessing import StandardScaler
ss=StandardScaler()
df["Daily Steps"]=ss.fit_transform(df[["Daily Steps"]])
#%% md
# Separate Systolic and Diastolic Values
#%%
# Assuming 'Blood Pressure' is a column in your DataFrame
df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True)

# Convert the new columns to numeric
df['Systolic'] = pd.to_numeric(df['Systolic'], errors='coerce')
df['Diastolic'] = pd.to_numeric(df['Diastolic'], errors='coerce')

#%%
df
#%%
# Selecting the columns of interest for histogram
hist_df = df[['Systolic', 'Diastolic', 'Stress Level', 'Heart Rate']]

# Plotting histograms for each feature
hist_df.hist(figsize=(16, 12), bins=20)
plt.suptitle("Histograms of Health Metrics", fontsize=16)
plt.show()

#%%
x = df[['Gender', 'Age', 'Sleep Duration', 'Physical Activity Level', 'Daily Steps', 'BMI Category']]
y = df[['Systolic', 'Diastolic', 'Stress Level', 'Heart Rate']]
#%%
print("Shape of X:", x.shape)
print("Shape of y:", y.shape)

#%%
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Select feature and target columns
X = df[['Gender', 'Age', 'Sleep Duration', 'Physical Activity Level', 'Daily Steps', 'BMI Category']]
y = df[['Systolic', 'Diastolic', 'Stress Level', 'Heart Rate']]

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Age', 'Sleep Duration', 'Physical Activity Level', 'Daily Steps']),
        ('cat', OneHotEncoder(), ['Gender', 'BMI Category'])
    ]
)

# Fit and transform the features
X_processed = preprocessor.fit_transform(X)

#%%
from sklearn.model_selection import train_test_split

#%%
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#%%

#%%
from sklearn.ensemble import RandomForestRegressor

from sklearn.multioutput import MultiOutputRegressor

#%%
model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))

model.fit(X_train, y_train)

#%%
y_pred = model.predict(X_test)

#%%
print(model.score(X_train,y_train)*100)
print(model.score(X_test,y_test)*100)
#%%
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

#%% md
# Decision Tree
#%%
from sklearn.tree import DecisionTreeRegressor, plot_tree

#%%
dt=DecisionTreeRegressor(max_depth=9)
dt.fit(X_train,y_train)
#%%
y_predi=dt.predict(X_test)
#%%
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error

mae = mean_absolute_error(y_test, y_predi)
r2 = r2_score(y_test, y_predi)
mse = mean_squared_error(y_test, y_predi)
print("Mean Squared Error:", mse)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

#%%
print(dt.score(X_train,y_train)*100)
print(dt.score(X_test,y_test)*100)
#%%
for i in range (1,10):
  dt=DecisionTreeRegressor(max_depth=i)
  dt.fit(X_train,y_train)
  print(dt.score(X_train,y_train),dt.score(X_test,y_test),i)




#%%
plt.figure(figsize=(30, 15))
plot_tree(dt, filled=True, feature_names=X_train.columns, fontsize=10)
plt.title('Decision Tree Visualization')
plt.show()

#%% md
# K-NN
#%%
from sklearn.neighbors import KNeighborsRegressor
#%%
kn=KNeighborsRegressor(n_neighbors=1)
kn.fit(X_train,y_train)
#%%
Y_pred=kn.predict(X_test)
#%%
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import mean_squared_error

mae = mean_absolute_error(y_test, Y_pred)
r2 = r2_score(y_test, Y_pred)
mse = mean_squared_error(y_test, Y_pred)
print("Mean Squared Error:", mse)

print("Mean Absolute Error:", mae)
print("R-squared:", r2)

#%%
print(kn.score(X_train,y_train)*100)
print(kn.score(X_test,y_test)*100)
#%%
for i in range(1,30):
  kn=KNeighborsRegressor(n_neighbors=i)
  kn.fit(X_train,y_train)
  print(i,kn.score(X_train,y_train)*100,kn.score(X_test,y_test)*100)

#%%
models = ['RandomForest', 'DecisionTree', 'KNN']

mse = [0.495194, 0.25, 5.41]

mae = [0.1768, 0.08444, 0.38333]

r_squared = [0.9835, 0.9857, 0.8143]

bar_width = 0.2

r1 = np.arange(len(models))
r2 = [x + bar_width for x in r1]
r3 = [x + bar_width for x in r2]

plt.figure(figsize=(10,6))

plt.bar(r1, mse, color='blue', width=bar_width, edgecolor='grey', label='Mean Squared Error')

plt.bar(r2, mae, color='green', width=bar_width, edgecolor='grey', label='Mean Absolute Error')

plt.bar(r3, r_squared, color='red', width=bar_width, edgecolor='grey', label='R-squared')

plt.xlabel('Models', fontweight='bold')
plt.xticks([r + bar_width for r in range(len(models))], models)
plt.ylabel('Metric Values')
plt.title('Model Performance Comparison')

plt.legend()

plt.tight_layout()
plt.show()

#%% md
# Model Selection and Prediction
#%%
prediction = dt.predict([[1, 43, 6.5, 45, -0.505551, 3]])
print(prediction)

#%%
new_input = pd.DataFrame([[1, 43, 6.5, 45, -0.505551, 3]], 
 columns=['Gender', 'Age', 'Sleep Duration', 'Physical Activity Level', 'Daily Steps', 'BMI Category'])

#USE DT
prediction = dt.predict(new_input)

print(f"Predicted Output (Systolic, Diastolic, Stress Level, Heart Rate): {prediction}")

#%% md
# Save The Model
#%%
from joblib import dump

dump(dt, 'decision_tree_model.joblib')

#%%
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Define your pipeline with steps
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

#%%
import pickle

# Save the pipeline to a .pkl file
pickle.dump(pipe, open('pipe.pkl', 'wb'))

#%%
