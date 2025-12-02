import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

dataset = pd.read_csv(r"C:\Users\Biju\Desktop\Jetlearn\ML and AI\Datasets\fits_features_aggregated.csv")
print(dataset.info())

print(dataset.isnull().sum())
dataset.dropna(inplace = True)
print(dataset.isnull().sum())
print(dataset.info())

# correlations = dataset.corr()
# sns.heatmap(correlations)
# plt.show()
# print(correlations.iloc[-2])

y = dataset["y_max"]
X = dataset.drop(columns=["weight_mean", "bls_duration_max", "bls_duration_min", "bls_duration_std"])
trainx, testx, trainy, testy = train_test_split(X, y, test_size= 0.3, random_state=42)

model = RandomForestClassifier()
model.fit(trainx, trainy)
prediction = model.predict(testx)
print(prediction)
