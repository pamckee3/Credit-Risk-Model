import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Column names (from UCI description)
cols = [
    'Status', 'Duration', 'CreditHistory', 'Purpose', 'CreditAmount',
    'Savings', 'EmploymentSince', 'InstallmentRate', 'PersonalStatusSex',
    'OtherDebtors', 'ResidenceSince', 'Property', 'Age', 'OtherInstallmentPlans',
    'Housing', 'ExistingCredits', 'Job', 'NumLiable', 'Telephone', 'ForeignWorker',
    'Creditability'
]

# Load dataset
df = pd.read_csv('german.data', sep=' ', header=None, names=cols)

# Add the Risk column manually (1 = Good, 2 = Bad)
df['Risk'] = df['Creditability'].map({1: 'Good', 2: 'Bad'})

"""

#see first few rows
print(df.head())

#check datasets shape and info
print(df.shape)
print(df.info()) 

"""

print(df['Risk'].value_counts())

#convert codes into numerical for modeling
df_encoded = pd.get_dummies(df, drop_first=True)
#print(df_encoded.head())

#split features x and target y, removes answers from the model before we test it!
X = df_encoded.drop(["Risk_Good", "Creditability"], axis=1)
y = df_encoded["Risk_Good"]

#train test and split variables
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#logistic regression as standard credit scoring model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

#evaluate the model results
y_pred = model.predict(X_test)

print("Accuracy", accuracy_score(y_test, y_pred))
print("\nClassification Report: \n", classification_report(y_test, y_pred))
print("\nConfusion Matrix: \n", confusion_matrix(y_test,y_pred))

#makes count of good vs bad and then plots results
df["Risk"].value_counts().plot(kind='bar', color=['green', 'red'])

plt.title('Credit Risk Distribution')
plt.xlabel('Risk')
plt.ylabel('Count')
plt.show()