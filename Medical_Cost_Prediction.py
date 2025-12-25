# -*- coding: utf-8 -*-
# Auto-converted from Jupyter Notebook (.ipynb)
# Source: Medical Cost Prediction.ipynb

# %% [markdown] (cell 1)
# # Medical Cost Prediction

# %% [markdown] (cell 2)
# The aim of this analysis is to predict the medical expense based on the patients'information. The dataset used for this analysis is Insurance dataset from [Kaggle](https://www.kaggle.com/mirichoi0218/insurance). The dataset contains 1338 observations and 7 variables. The variables are as follows:
# 
# 
# | Variable | Description |
# | --- | --- |
# | age | age of primary beneficiary |
# |bmi | body mass index |
# |children | number of children covered by health insurance |
# |smoker | smoking |
# |region | the beneficiary's residential area in the US |
# |charges | individual medical costs billed by health insurance |

# %% (cell 3)
#importing the libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %% (cell 4)
df = pd.read_csv('insurance.csv')
df.head()

# %% [markdown] (cell 5)
# ## Data Preprocessing

# %% (cell 6)
#number of rows and columns
df.shape

# %% (cell 7)
#checking for missing values
df.info()

# %% (cell 8)
#checking discriptive statistics
df.describe()

# %% (cell 9)
#value counts for categorical variables
print(df.sex.value_counts(),'\n',df.smoker.value_counts(),'\n',df.region.value_counts())

# %% [markdown] (cell 10)
# Replacing the categorical variables with numerical values.
# - sex : 1 - male, 0 - female
# - smoker : 1 - yes, 0 - no
# - region : 0 - northeast, 1 - northwest, 2 - southeast, 3 - southwest

# %% (cell 11)
#changing categorical variables to numerical
df['sex'] = df['sex'].map({'male':1,'female':0})
df['smoker'] = df['smoker'].map({'yes':1,'no':0})
df['region'] = df['region'].map({'southwest':0,'southeast':1,'northwest':2,'northeast':3})

# %% (cell 12)
df.head(10)

# %% [markdown] (cell 13)
# ## Exploratory Data Analysis

# %% [markdown] (cell 14)
# Visualization of the data is a good way to understand the data. In this section, I will plot the distribution of each variable to get an overview about their counts and distributions.

# %% (cell 15)
#age distribution
sns.histplot(df.age,bins=20, kde=False,color='red')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

# %% (cell 16)
#gender plot
sns.countplot(x = 'sex', data = df)
plt.title('Gender Distribution')

# %% [markdown] (cell 17)
# It is clear that number of males and females are almost equal in the dataset.

# %% (cell 18)
#bmi distribution
sns.histplot(df.bmi,bins=20, kde=True,color='red')
plt.title('BMI Distribution')
plt.xlabel('BMI')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 19)
# The majority of the patients have BMI between 25 and 40 which is considered as overweight and could be a major factor in increasing the medical cost.

# %% (cell 20)
#child count distribution
sns.countplot(x = 'children', data = df)
plt.title('Children Distribution')
plt.xlabel('Children')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 21)
# The graph clearly shows that most of the patients have no children and very few patients have more than 3 children.

# %% (cell 22)
#regionwise plot
sns.countplot(x = 'region', data = df)
plt.title('Region Distribution')
plt.xlabel('Region')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 23)
# The count of patient from northwest is slighltly higher than the other regions, but the number of patients from other regions are almost equal.

# %% (cell 24)
#count of smokers
sns.countplot(x = 'smoker', data = df)
plt.title('Smoker Count')
plt.xlabel('Smoker')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 25)
# smokers are very few in the dataset. Nearly 80% of the patients are non-smokers.

# %% [markdown] (cell 26)
# Smoker count with respect to the children count.

# %% (cell 27)
sns.countplot(x = df.smoker, hue = df.children)

# %% (cell 28)
#charges distribution
sns.histplot(df.charges,bins=20, kde=True,color='red')
plt.title('Charges Distribution')
plt.xlabel('Medical Expense')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 29)
# Most of the medical expenses are below 20000, with negligible number of patients having medical expenses above 50000.

# %% [markdown] (cell 30)
# From all the above plots, we have a clear understanding about the count of patients under each category of the variables. Now I will look into the coorelation between the variables.

# %% [markdown] (cell 31)
# ## Coorelation

# %% (cell 32)
#coorelation matrix
df.corr()

# %% (cell 33)
#plotting the coorelation heatmap
plt.figure(figsize=(10,10))
sns.heatmap(df.corr(),annot=True,cmap='coolwarm')
plt.show()

# %% [markdown] (cell 34)
# The variable smoker shows a significant coorelation with the medical expenses. Now I will explore more into patients' smoking habits and their relationa with other factors.

# %% [markdown] (cell 35)
# #### Plotting the smoker count with patient's gender

# %% (cell 36)
sns.catplot(x="smoker", kind="count",hue = 'sex', data=df)
plt.title('Smoker Count with gender')
plt.xlabel('Smoker')
plt.ylabel('Count')
plt.show()

# %% [markdown] (cell 37)
# We can notice more male smokers than female smokers. So, I will assume that medical treatment expense for males would be more than females, given the impact of smoking on the medical expenses.

# %% (cell 38)
sns.violinplot(x = 'sex', y = 'charges', data = df)

# %% (cell 39)
plt.figure(figsize=(12,5))
plt.title("Box plot for charges of women")
sns.boxplot(y="smoker", x="charges", data =  df[(df.sex == 0)] , orient="h")

# %% (cell 40)
plt.figure(figsize=(12,5))
plt.title("Box plot for charges of men")
sns.boxplot(y="smoker", x="charges", data =  df[(df.sex == 1)] , orient="h")

# %% [markdown] (cell 41)
# The assumption is true, that the medical expense of males is greater than that of females. In addituion to that medical expense of smokers is greater than that of non-smokers.

# %% [markdown] (cell 42)
# #### Smokers and age distribution

# %% (cell 43)
#smokers and age distribution
sns.catplot(x="smoker", y="age", kind="swarm", data=df)

# %% [markdown] (cell 44)
# From the graph, we can see that there significant number of smokers of age 19. Now I will study the medical expense of smokers of age 19.

# %% (cell 45)
#smokers of age 19
plt.figure(figsize=(12,5))
plt.title("Box plot for charges of smokers of age 19")
sns.boxplot(y="smoker", x="charges", data =  df[(df.age == 19)] , orient="h")
plt.xlabel('Medical Expense')
plt.ylabel('Smoker')
plt.show()

# %% [markdown] (cell 46)
# Surprisingly the medical expense of smokers of age 19 is very high in comparison to non smokers. In non smokers we can see some outliners, which may be due to illness or accidents.

# %% [markdown] (cell 47)
# It is clear that the medical expense of smokers is higher than that of non-smokers. Now I will plot the charges distribution with repect to patients age of smokers and non-smokers.

# %% (cell 48)
#non smokers charge distribution
plt.figure(figsize=(7,5))
plt.title("scatterplot for charges of non smokers")
sns.scatterplot(x="age", y="charges", data =  df[(df.smoker == 0)])
plt.xlabel('Age')
plt.ylabel('Medical Expense')
plt.show()

# %% [markdown] (cell 49)
# Majority of the points shows that medical expense increases with age which may be due to the fact that older people are more prone to illness. But there are some outliners which shows that there are other illness or accidents which may increase the medical expense.

# %% (cell 50)
#smokers charge distribution
plt.figure(figsize=(7,5))
plt.title("scatterplot for charges of smokers")
sns.scatterplot(x="age", y="charges", data =  df[(df.smoker == 1)])
plt.xlabel('Age')
plt.ylabel('Medical Expense')
plt.show()

# %% [markdown] (cell 51)
# Here we see pecularity in the graph. In the graph there are two segments, one with high medical expense which may be due to smoking related illness and the other with low medical expense which may be due age related illness.

# %% [markdown] (cell 52)
# Now, in order to get a more clear picture, I will combine these two graphs.

# %% (cell 53)
#age charges distribution

sns.lmplot(x="age", y="charges", data =  df, hue = 'smoker')
plt.xlabel('Age')
plt.ylabel('Medical Expense')
plt.show()

# %% [markdown] (cell 54)
# Now, we clearly understand the variation in charges with respect to age and smoking habits. The medical expense of smokers is higher than that of non-smokers.
# In non-smokers, the cost of treatment increases with age which is obvious. But in smokers, the cost of treatment is high even for younger patients, which means the smoking patients are spending upon their smoking related illness as well as age related illness.

# %% [markdown] (cell 55)
# #### Charges distribution for patients with BMI greater than 30 i.e. obese patients

# %% (cell 56)
#bmi charges distribution for obese people
plt.figure(figsize=(7,5))
sns.distplot(df[(df.bmi >= 30)]['charges'])
plt.title('Charges Distribution for Obese People')
plt.xlabel('Medical Expense')
plt.show()

# %% [markdown] (cell 57)
# #### Charges distribution for patients with BMI less than 30 i.e. healthy patients

# %% (cell 58)
plt.figure(figsize=(7,5))
sns.distplot(df[(df.bmi < 30)]['charges'])
plt.title('Charges Distribution for Non Obese People')
plt.xlabel('Medical Expense')
plt.show()

# %% [markdown] (cell 59)
# Therefore, patients with BMI less than 30 are spending less on medical treatment than those with BMI greater than 30.

# %% [markdown] (cell 60)
# ##### Through the EDA, we have a clear understanding about the data and the coorelation between the variables. Now, I will build a model to predict the medical expense of patients.

# %% [markdown] (cell 61)
# ## Train Test Split

# %% (cell 62)
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(df.drop('charges',axis=1), df['charges'], test_size=0.2, random_state=0)

# %% [markdown] (cell 63)
# ## Model Building

# %% [markdown] (cell 64)
# ### Linear Regression

# %% (cell 65)
#Linear Regression
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr

# %% (cell 66)
#model training
lr.fit(x_train,y_train)
#model accuracy
lr.score(x_train,y_train)

# %% (cell 67)
#model prediction
y_pred = lr.predict(x_test)

# %% [markdown] (cell 68)
# ### Polynomial Regression

# %% (cell 69)
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree=2) 
poly_reg

# %% (cell 70)
#transforming the features to higher degree
x_train_poly = poly_reg.fit_transform(x_train)
#splitting the data
x_train, x_test, y_train, y_test = train_test_split(x_train_poly, y_train, test_size=0.2, random_state=0)

# %% (cell 71)
plr = LinearRegression()
#model training
plr.fit(x_train,y_train)
#model accuracy
plr.score(x_train,y_train)

# %% (cell 72)
#model prediction
y_pred = plr.predict(x_test)

# %% [markdown] (cell 73)
# ### Decision Tree Regressor

# %% (cell 74)
#decision tree regressor
from sklearn.tree import DecisionTreeRegressor
dtree = DecisionTreeRegressor()
dtree

# %% (cell 75)
#model training
dtree.fit(x_train,y_train)
#model accuracy
dtree.score(x_train,y_train)

# %% (cell 76)
#model prediction
dtree_pred = dtree.predict(x_test)

# %% [markdown] (cell 77)
# ### Random Forest Regressor

# %% (cell 78)
#random forest regressor
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100)
rf

# %% (cell 79)
#model training
rf.fit(x_train,y_train)
#model accuracy
rf.score(x_train,y_train)

# %% (cell 80)
#model prediction
rf_pred = rf.predict(x_test)

# %% [markdown] (cell 81)
# ## Model Evaluation

# %% (cell 82)
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

# %% [markdown] (cell 83)
# ### Linear Regression

# %% (cell 84)
#distribution of actual and predicted values
plt.figure(figsize=(7,5))
ax1 = sns.distplot(y_test,hist=False,color='r',label='Actual Value')
sns.distplot(y_pred,hist=False,color='b',label='Predicted Value',ax=ax1)
plt.title('Actual vs Predicted Values for Linear Regression')
plt.xlabel('Medical Expense')
plt.show()

# %% (cell 85)
print('MAE:', mean_absolute_error(y_test, y_pred))
print('MSE:', mean_squared_error(y_test, y_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R2 Score:', r2_score(y_test, y_pred))

# %% [markdown] (cell 86)
# ### Polynomial Regression

# %% (cell 87)
#acutal vs predicted values for polynomial regression
plt.figure(figsize=(7,5))
ax1 = sns.distplot(y_test,hist=False,color='r',label='Actual Value')
sns.distplot(y_pred,hist=False,color='b',label='Predicted Value',ax=ax1)
plt.title('Actual vs Predicted Values for Polynomial Regression')
plt.xlabel('Medical Expense')
plt.show()

# %% (cell 88)
print('MAE:', mean_absolute_error(y_test, y_pred))
print('MSE:', mean_squared_error(y_test, y_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R2 Score:', r2_score(y_test, y_pred))

# %% [markdown] (cell 89)
# ### Decision Tree Regressor

# %% (cell 90)
#distribution plot of actual and predicted values
plt.figure(figsize=(7,5))
ax = sns.distplot(y_test, hist=False, color="r", label="Actual Value")
sns.distplot(dtree_pred, hist=False, color="b", label="Fitted Values" , ax=ax)
plt.title('Actual vs Fitted Values for Decision Tree Regression')
plt.xlabel('Medical Expense')
plt.ylabel('Distribution')
plt.show()

# %% (cell 91)
print('MAE:', mean_absolute_error(y_test, dtree_pred))
print('MSE:', mean_squared_error(y_test, dtree_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, dtree_pred)))
print('Accuracy:', dtree.score(x_test,y_test))

# %% [markdown] (cell 92)
# ### Random Forest Regressor

# %% (cell 93)
#distribution plot of actual and predicted values
plt.figure(figsize=(7,5))
ax = sns.distplot(y_test, hist=False, color="r", label="Actual Value")
sns.distplot(rf_pred, hist=False, color="b", label="Fitted Values" , ax=ax)
plt.title('Actual vs Fitted Values for Random Forest Regressor')
plt.xlabel('Medical Expense')
plt.ylabel('Distribution')
plt.show()

# %% (cell 94)
print('MAE:', mean_absolute_error(y_test, rf_pred))
print('MSE:', mean_squared_error(y_test, rf_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, rf_pred)))
print('Accuracy:', rf.score(x_test,y_test))

# %% [markdown] (cell 95)
# ## Conclusion
# From the above models, we can see that Decision Tree Regressor and Random Forest Regressor are giving the best results. But, Random Forest Regressor is giving the best results with the least RMSE value. Therefore, I will use Random Forest Regressor to predict the medical expense of patients.
# 
# 
# Moreover, the medical expense of smokers is higher than that of non-smokers. The medical expense of patients with BMI greater than 30 is higher than that of patients with BMI less than 30. The medical expense of older patients is higher than that of younger patients.
# 
# Thus, from the overall analysis, we can conclude that the medical expense of patients depends on their age, BMI, smoking habits.
