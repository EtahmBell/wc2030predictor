import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

fifa_df = pd.read_csv('archive/fifa_ranking.csv')
matches_df = pd.read_csv('archive/WorldCupMatches.csv')

# need to create the result column
# this dataset goes way too far back, so we will cut the date
matches_df = matches_df[matches_df['Year'] >= 1994]

# get all the team names now
# rename to just team
home_teams = matches_df[['Year', 'Home Team Name']].rename(columns={'Home Team Name': 'team'})
away_teams = matches_df[['Year', 'Away Team Name']].rename(columns={'Away Team Name': 'team'})

# now scrape the qualified teams
qualified_teams = pd.concat([home_teams, away_teams]).drop_duplicates()
qualified_teams['Qualified'] = 1

fifa_df = fifa_df.rename(columns={'country_full': 'team'})

fifa_df['rank_date'] = pd.to_datetime(fifa_df['rank_date'])
fifa_df['Year'] = fifa_df['rank_date'].dt.year

# merge year into rank
fifa_df = pd.merge(fifa_df, qualified_teams, on=['Year', 'team'], how='left')

fifa_df['Qualified'] = fifa_df['Qualified'].fillna(0)

numerical_features = [
    'rank',
    'total_points',
    'previous_points',
    'rank_change',
    'cur_year_avg',
    'last_year_avg',
    'two_year_ago_avg',
    'three_year_ago_avg'
]

# Deal w confederation
categorical_features = [
    'confederation'
]
# Binary column for conf

# now to make target column as qualification
fifa_df = fifa_df.dropna(subset=['Qualified'])

# median fill for now
fifa_df[numerical_features] = fifa_df[numerical_features].fillna(fifa_df[numerical_features].median())

# one hot encode conf
fifa_df = pd.get_dummies(fifa_df, columns=categorical_features, drop_first=True)

feature_col = numerical_features + [col for col in fifa_df.columns if col.startswith('confederation_')]

X = fifa_df[feature_col]
y = fifa_df['Qualified']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=8, stratify=y)

# scale numerics
# otherwise will have insanely unweighted values
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

# fit the scaler on the training data, transform train and test after
# to avoid data leakage
X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])

model = LogisticRegression(class_weight='balanced', random_state=8, max_iter=1000)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)
print("Fifa Classification Report:\n", classification_report(y_test, predictions))

# lets check the impact of the features
coefficients = pd.DataFrame(model.coef_[0], feature_col, columns=['Coefficient'])
print("\nFeature Weights:\n", coefficients.sort_values(by='Coefficient', ascending=False))


# now lets try to predict
current_df = pd.read_csv('archive/fifa_ranking.csv')
teams = current_df['country_full']

current_df[numerical_features] = current_df[numerical_features].fillna(current_df[numerical_features].median())
current_df = pd.get_dummies(current_df, columns=categorical_features, drop_first=True)

# align columns
current_df = current_df.reindex(columns=feature_col, fill_value=0)

current_scaled = current_df.copy()
current_scaled[numerical_features] = scaler.transform(current_df[numerical_features])

# predict
probabilities = model.predict_proba(current_scaled)[:, 1]

results_df = pd.DataFrame({
    'Team': teams,
    'Probability': probabilities
})

results_df = results_df.sort_values(by='Probability', ascending=False).reset_index(drop=True)

results_df = results_df.drop_duplicates(subset=['Team'], keep='first').reset_index(drop=True)

predicted_qualifiers = results_df.head(48)

print("Predicted 2030 World Cup Teams:\n")
print(predicted_qualifiers)