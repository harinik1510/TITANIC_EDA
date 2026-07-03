import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv(r"D:\CLLG STUFF\PYTHON INTERNSHIP\DATASCIENCE\titanic.csv")

print("="*50)
print("First 5 Rows")
print("="*50)
print(df.head())


print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nData Types")
print(df.dtypes)

plt.figure(figsize=(6,4))

sns.barplot(x="Sex", y="Survived", data=df,color='red')

plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate")
plt.show()


plt.figure(figsize=(6,4))

sns.barplot(x="Pclass", y="Survived", data=df,color='yellow')

plt.title("Survival Rate by Passenger Class")
plt.ylabel("Survival Rate")
plt.show()

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0,12,19,35,60,100],
    labels=["Child","Teen","Young Adult","Adult","Senior"]
)

plt.figure(figsize=(8,5))

sns.barplot(x="Age_Group", y="Survived", data=df,color='green')

plt.title("Survival Rate by Age Group")
plt.ylabel("Survival Rate")
plt.show()

plt.figure(figsize=(6,5))

sns.boxplot(x="Survived", y="Age", data=df)

plt.title("Age Distribution by Survival")
plt.show()

plt.figure(figsize=(6,5))

sns.violinplot(x="Survived", y="Age", data=df,color='orange')

plt.title("Violin Plot of Age vs Survival")
plt.show()


print("\n")
print("="*50)
print("INSIGHT REPORT")
print("="*50)

print("• Female passengers had a much higher survival rate than males.")
print("• First-class passengers survived more frequently than second and third class.")
print("• Children had a better chance of survival compared to older passengers.")
print("• Many missing values were found in the Age and Cabin columns.")
print("• Passenger class and gender were the strongest factors influencing survival.")