# Predictive-Modeling-for-Agriculture
Dived into agriculture using supervised machine learning and feature selection to aid farmers in crop cultivation and solve real-world problems.

## Crop Recommendation: Finding the Most Predictive Soil Measure on a Budget with Logistic Regression | Python, scikit-learn

Tested which single soil measure (nitrogen, phosphorus, potassium or pH) best predicts the optimal crop, to help a budget-limited farmer choose one test to run. Potassium came out on top with a weighted F1 of 0.23.

# CONTEXT
A farmer could afford to measure only one of four soil properties. Each record in the dataset gives the soil measurements for a field and the best crop for it, so this became a multi-class classification and feature selection problem.

# MY ROLE
I handled the exploration, the model comparison and the answer.

# WHAT I DID
• Checked the data for missing values and listed the crop classes [add: number of crops and rows]
• Split the data 70/30 with a fixed random seed
• Trained a separate multinomial logistic regression on each feature alone
• Scored each on the held-out set with weighted F1, which suits multi-class problems
• Ranked the four features and stored the winner and its score in a dictionary

# RESULTS
• Weighted F1 by feature: K 0.235, P 0.124, N 0.096, pH 0.068
• Potassium is the strongest single predictor, roughly twice as informative as the next best feature
• Even the best single measure leaves most crops misclassified, so one measurement is a weak guide on its own

# TECH STACK
Python, pandas, scikit-learn (LogisticRegression, train_test_split, F1 score)
