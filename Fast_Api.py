# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# %%
sizes = np.random.randint(500, 3500, 100)
sizes
# %%
bedrooms = np.random.randint(1, 6, 100)
bedrooms
# %%
prices = (sizes * 0.3) + (bedrooms * 50) + np.random.randint(-200, 200, 100)
prices
# %%
data = pd.DataFrame({
    "size_sqft": sizes,
    "bedrooms": bedrooms,
    "price": prices
})

# %%
data.head()
# %%
X = data[["size_sqft", "bedrooms"]]
# %%
y = data["price"]
# %%
model = LinearRegression()
# %%
model.fit(X, y)
sample_X = np.array([[2000, 3], [1500, 2]])
# %%
model.predict(sample_X)
# %%
with open("house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)
# %%
