import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib


df=pd.read_csv('feedsplp.csv')
label_encoder=LabelEncoder()
df['action']=label_encoder.fit_transform(df['action'])
#storing the x and y as input and output data columns
x=df[['field1','field2']]
y=df['action']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)

joblib.dump(model,'ac_model.pkl')
print("Model trained and downloaded successfully") 