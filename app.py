import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle

st.title("Passenger Survival chance in the Titanic Journey!")
pclass = st.slider("Enter the Passenger class for the user", 1,3)
sex = st.selectbox("Select the Gender of the passenger", ['male', 'female'])
sibsp = st.slider("Enter the number of siblings/spouses aboard the Titanic", 0, 8)
parch = st.slider("Enter the number of parents/children aboard the Titanic", 0, 6)
fare = st.number_input("Enter the fare paid by the passenger")    
embarked = st.selectbox("Select the port of embarkation", ['Cherbourg', 'Queenstown', 'Southampton'])

### Creating a dataframe:
data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex],
    'SibSp': [sibsp],
    'Parch': [parch],
    'Fare': [fare],
    'Embarked': [embarked]
})

#if st.button("Data Summary"):
#    st.write(data)

### Loading the model
model = load_model('titanic_model.h5')


### Loading all the pickle files:
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('one_hot_encoder.pkl', 'rb') as f:
    one_hot_encoder = pickle.load(f)

with open('standard_scaler.pkl', 'rb') as f:
    standard_scaler = pickle.load(f)

### Preprocessing the user input data
data['Sex'] = label_encoder.transform(data['Sex'])
embarked_encoded = one_hot_encoder.transform(data[['Embarked']])
embarked_df =  pd.DataFrame(embarked_encoded.toarray(), columns=one_hot_encoder.get_feature_names_out(['Embarked']))
data = pd.concat([data.drop('Embarked', axis=1), embarked_df], axis=1)

cols = ['Pclass', 'SibSp', 'Parch', 'Fare']
data[cols] = standard_scaler.transform(data[cols])

y = model.predict(data)
y = y[0][0]

if st.button("Predict Survival Chance"):
    if y >= 0.5:
        st.success(f"The passenger has a {y*100:.2f}% chance of survival.")
    else:
        st.error(f"The passenger has a {y*100:.2f}% chance of not surviving.")  

