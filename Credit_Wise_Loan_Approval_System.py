import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score




df = pd.read_csv("2 loan_approval_data.csv")
df.head()

#  Handle missing values 
categorical_col = df.select_dtypes(include=["str"]).columns
numerical_col = df.select_dtypes(include=["number"]).columns

num_imput = SimpleImputer(strategy="mean")
df[numerical_col] = num_imput.fit_transform(df[numerical_col])

df.head()

cat_imput = SimpleImputer(strategy="most_frequent")
df[categorical_col] = cat_imput.fit_transform(df[categorical_col])

df.isnull().sum()

#         EDA ----->   Exploratory Data Analysis

#              How balanced our classes are 

classes_count = df["Loan_Approved"].value_counts()
plt.pie(classes_count,labels =["NO","YES"],autopct="%1.1f%%")
plt.title("Is Loan Approved or Not")
plt.show()


gender_count = df["Gender"].value_counts()

ax = sns.barplot(gender_count)
ax.bar_label(ax.containers[0])


education_count = df["Education_Level"].value_counts()

ex = sns.barplot(education_count)
ex.bar_label(ex.containers[0])


employee_cat = df["Employer_Category"].value_counts()

ex = sns.barplot(employee_cat)
ex.bar_label(ex.containers[0])

dependant_count = df["Dependents"].value_counts()

ax = sns.barplot(dependant_count)
ax.bar_label(ax.containers[0])

#          --->        Analyze the Income 

sns.histplot(
    data = df,
    x = "Applicant_Income",
    bins = 20
)

sns.histplot(
    data = df,
    x = "Coapplicant_Income",
    bins = 20
)

#    --->      Outliers 

sns.boxplot(
    data = df,
    x = "Loan_Approved",
    y = "Applicant_Income"
)

fig,axes = plt.subplots(2,2)

sns.boxplot(ax=axes[0,0],data = df,x = "Loan_Approved",y = "Applicant_Income")
sns.boxplot(ax=axes[0,1],data = df,x = "Loan_Approved",y = "Credit_Score")
sns.boxplot(ax=axes[1,0],data = df,x = "Loan_Approved",y = "DTI_Ratio")
sns.boxplot(ax=axes[1,1],data = df,x = "Loan_Approved",y = "Savings")

plt.tight_layout()

#    Removing ApplicNT iD

df = df.drop("Applicant_ID",axis=1)

#  --->  Feature Engineering
LE = LabelEncoder()
df["Education_Level"] = LE.fit_transform(df["Education_Level"])
df["Loan_Approved"] = LE.fit_transform(df["Loan_Approved"])


col = ["Employment_Status","Marital_Status","Loan_Purpose","Property_Area","Gender","Employer_Category"]

one_hot = OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore")

encoded = one_hot.fit_transform(df[col])

encoded_df = pd.DataFrame(encoded,columns=one_hot.get_feature_names_out(col),index=df.index)
df = pd.concat([df.drop(columns=col),encoded_df],axis=1)

df.head()

#    ---->  Correlation Heatmap
num_col = df.select_dtypes(include="number")
corr_matrix = num_col.corr()

plt.figure(figsize=(20,8))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt =".2f",
    cmap="coolwarm"
)

num_col.corr()["Loan_Approved"].sort_values(ascending=True)

#    ---->    Train-Test-Split   and Scaling data

x = df.drop("Loan_Approved",axis=1)
y = df["Loan_Approved"]

#               ------>   Train-Test-Split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

x_test_scaled

#         ---->      Train & Evaluate Model

Logistic_model = LogisticRegression()

Logistic_model.fit(x_train_scaled,y_train)
y_pred = Logistic_model.predict(x_test_scaled)

#              Evaluation
print("........... The Precission of Model is .........")
print("Precission : ",precision_score(y_test,y_pred))

print("........... The recall_score of Model is .........")
print("recall_score : ",recall_score(y_test,y_pred))

print("........... The f1_score of Model is .........")
print("f1_score : ",f1_score(y_test,y_pred))
print("........... The accuracy_score of Model is .........")
print("accuracy_score : ",accuracy_score(y_test,y_pred))

print("........... The Confusion matrix of Model is .........")
print("Confusion matrix : ",confusion_matrix(y_test,y_pred))