import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sea
from sklearn.preprocessing import LabelEncoder

df=pd.read_csv(r"C:\Users\acer\Downloads\housing_price_dataset (1).csv")
df.dtypes

x=df.drop('Price',axis=1)
y=df['Price']

x.isnull().sum()
#since there are no null values so there is no need of finding and removing them

for cols in x.columns:
  if x[cols].dtypes=='object':
    le = LabelEncoder()
    x[cols]=le.fit_transform(x[cols])

sea.boxplot(x)
plt.show()

print(np.std(x))

neighbour=x['Neighborhood']
x=x.drop('Neighborhood',axis=1)
#As Neighborhood is already encoded so i dont think so it should be scaled
#so i removed it for the sake of the time later i will add it in the dataset

scaler = StandardScaler()
x_columns = x.columns
x_scaled = scaler.fit_transform(x)
x = pd.DataFrame(x_scaled, columns=x_columns)

x=pd.concat([x,neighbour],axis=1)

sea.boxplot(x)
plt.show()

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

regressor=LinearRegression()
regressor.fit(x_train, y_train)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

y_pred_train = regressor.predict(x_train)
y_pred_test = regressor.predict(x_test)

# ===== R² SCORE =====
r2_train = regressor.score(x_train, y_train)
r2_test = regressor.score(x_test, y_test)

print(f"R² Score (Training): {r2_train:.4f}")
print(f"R² Score (Testing): {r2_test:.4f}")

r2_test_alt = r2_score(y_test, y_pred_test)
print(f"R² Score (Alternative): {r2_test_alt:.4f}")

import matplotlib.pyplot as plt
import seaborn as sns

# Visualize predictions vs actual values
plt.figure(figsize=(10, 6))
sns.regplot(x=y_test, y=y_pred_test, scatter_kws={'alpha':0.3})
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs. Predicted Housing Prices")
plt.grid(True)
plt.show()

ridge=Ridge(alpha=0.01)
ridge.fit(x_train, y_train)
ridge_train_r1=ridge.score(x_train, y_train)
ridge_test_r1=ridge.score(x_test, y_test)
print('Ridge model (alpha=0.01) train r^1..', ridge_train_r1)
print('Ridge model (alpha=0.01) test r^1..', ridge_test_r1)

ridge=Ridge(alpha=1000) #
ridge.fit(x_train, y_train)
ridge_train_r2=ridge.score(x_train, y_train)
ridge_test_r2=ridge.score(x_test, y_test)
print('Ridge model (alpha=100) train r^2..', ridge_train_r2)
print('Ridge model (alpha=100) test r^2..', ridge_test_r2)

ridge=Ridge(alpha=10000) #
ridge.fit(x_train, y_train)
ridge_train_r3=ridge.score(x_train, y_train)
ridge_test_r3=ridge.score(x_test, y_test)
print('Ridge model (alpha=10000) train r^3..', ridge_train_r3)
print('Ridge model (alpha=10000) test r^3..', ridge_test_r3)


print("\nModel Comparison (R2 Score)")
print("----------------------------------")
print("Linear Regression  Train R2:", r2_train)
print("Linear Regression  Test  R2:", r2_test)

print("\nRidge (alpha=0.01) Train R2:", ridge_train_r1)
print("Ridge (alpha=0.01) Test  R2:", ridge_test_r1)

print("\nRidge (alpha=1000) Train R2:", ridge_train_r2)
print("Ridge (alpha=1000) Test  R2:", ridge_test_r2)

print("\nRidge (alpha=10000) Train R2:", ridge_train_r3)
print("Ridge (alpha=10000) Test  R2:", ridge_test_r3)


from sklearn.linear_model import Lasso
lasso=Lasso(alpha=1)
lasso.fit(x_train,y_train)
lasso_train_r2 = lasso.score(x_train, y_train)
lasso_test_r2 = lasso.score(x_test, y_test)

print("Lasso Train R2:", lasso_train_r2)
print("Lasso Test R2:", lasso_test_r2)

alphas=[0.001,0.01,0.1,1,10,100]
for a in alphas:
  lasso=Lasso(alpha=a)
  lasso.fit(x_train,y_train)
  lasso_train_r2 = lasso.score(x_train, y_train)
  lasso_test_r2 = lasso.score(x_test, y_test)
  print("Lasso Train R2 for :",a, lasso_train_r2)
  print("Lasso Test R2:",a, lasso_test_r2)


results = pd.DataFrame({
    "Model":["Ridge Regression","Lasso Regression"],
    "Train R2":[ridge_train_r2,lasso_train_r2],
    "Test R2":[ridge_test_r2,lasso_test_r2],
})
results

y_pred_lr = regressor.predict(x_test)

plt.scatter(y_test, y_pred_lr)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()


# Ridge predictions
y_pred_ridge = ridge.predict(x_test)

plt.scatter(y_test, y_pred_ridge)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Ridge Regression: Actual vs Predicted")
plt.show()


# Lasso predictions
y_pred_lasso = lasso.predict(x_test)

plt.scatter(y_test, y_pred_lasso)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Lasso Regression: Actual vs Predicted")
plt.show()