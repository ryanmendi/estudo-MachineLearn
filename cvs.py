import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers 

# carregar os dados
df = pd.read_csv("titanic.csv", sep="\t")

#limpar os dados
df.columns = df.columns.str.strip()

# title
df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.", expand=False) 

#famile size 
df["FamilySize"] = df["SibSp"] + df["Parch"]

df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col',  'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')

#sex e embarked 
df['Sex_Enbarked'] = df['Sex'] + "_" + df['Embarked']

# valores nulos 
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# converter variáveis categóricas em numéricas
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Title", "Sex_Enbarked"]) 

# remover colunas irrelevantes
df = df.drop(columns=["Name", "Ticket", "Cabin"])

# definir X e y
X = df.drop(columns=["Survived"])
y = df["Survived"]


# X e Y 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# normalizar os dados
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# construir o modelo
model = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
    layers.Dropout(0.3)
])



model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# treinar o modelo  
model.fit(X_train, y_train, 
          epochs=50, 
          batch_size=32, 
          validation_split=0.4 
          #callbacks=[early_stop]        
)

# avaliar o modelo
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test accuracy: {accuracy:.4f}")

# contar o número de sobreviventes e não sobreviventes
print(df['Survived'].value_counts())