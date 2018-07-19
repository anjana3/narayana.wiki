import sys
import pandas as pd
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve
import random
import argparse
from datetime import datetime

from sklearn.preprocessing import MinMaxScaler

import implicit
raw_data = pd.read_csv('customer_product_count.csv',index_col=False)
raw_data.head()
raw_data.info()

data = raw_data.dropna()
data = data.copy()

data['cat_customer_id'] = data['shopify_customer_id'].astype("category").cat.codes
data['cat_product_id'] = data['shopify_product_id'].astype("category").cat.codes

data.info()

data.head()

default_start_time = datetime.now()
start_time = datetime.now()
sparse_item_user = sparse.csr_matrix((data['purchase_count'].astype(float), (data['cat_product_id'], data['cat_customer_id'])))
#sparse_user_item = sparse.csr_matrix((data['purchase_count'].astype(float), (data['cat_customer_id'], data['cat_product_id'])))
print(
            "Time taken for sparse_matrix: %s" % str(
                    datetime.now() - start_time
                )[:-3]
            )

sparse_item_user

default_start_time = datetime.now()
start_time = datetime.now()
model = implicit.als.AlternatingLeastSquares(factors=70, regularization=0.15, iterations=10)
print(
            "Time taken for model: %s" % str(
                    datetime.now() - start_time
                )[:-3]
            )

default_start_time = datetime.now()
start_time = datetime.now()
alpha_val = 35
data_conf = (sparse_item_user * alpha_val).astype('double')
print(
            "Time taken to convert to pivot table: %s" % str(
                    datetime.now() - start_time
                )[:-3]
            )


data_conf

default_start_time = datetime.now()
start_time = datetime.now()

model.fit(data_conf)

print(
            "Time taken to fit the model: %s" % str(
                    datetime.now() - start_time
                )[:-3]
            )


shopify_product_id = 1842235395
user_df = data[data['shopify_product_id'] == shopify_product_id]

items = user_df['cat_product_id'].tolist()[0]
#print(user_id_new)
#n_similar = 2000
similar = model.similar_items(items)
for item in similar:
    idx, score = item
    
    print(data.shopify_product_id.loc[data.cat_customer_id == idx].iloc[0],score)
    #print(score)
    


#######################################################33
2)recommendation engine creation by using the python

import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds

customer_recipes_purchase = pd.read_csv('customer_recipes_purchase_count_new.csv', usecols=['user_id_new','recipe_name','counts'])
customer_recipes_purchase.head()


def train_data(purchase_df):
    customer_recipes_pivot = purchase_df.pivot(index='user_id_new', columns='recipe_name', values='counts').fillna(0)
    c_p = customer_recipes_pivot.as_matrix()
    user_purchase_mean = np.mean(c_p, axis = 1)
    c_p_demeaned = c_p - user_purchase_mean.reshape(-1, 1)
    U, sigma, Vt = svds(c_p_demeaned, k = 50)
    sigma = np.diag(sigma)
    all_user_predicted_purchase = np.dot(np.dot(U, sigma), Vt) + user_purchase_mean.reshape(-1, 1)
    preds_df = pd.DataFrame(all_user_predicted_purchase, columns = customer_recipes_pivot.columns)
    return preds_df


preds_df = train_data(customer_recipes_purchase)

def recommend_recipes(userID, predictions_recipe, customer_recipes_purchase, num_recommendations=5):
    
    
    user_row_number = userID - 1
    customer_recipes = pd.DataFrame(customer_recipes_purchase['recipe_name'])
    sorted_user_predictions = predictions_recipe.iloc[user_row_number].sort_values(ascending=False)
    
    user_data = customer_recipes_purchase[customer_recipes_purchase.user_id_new == (userID)]
    user_full = (user_data.merge(customer_recipes, how = 'left', left_on = 'recipe_name', right_on = 'recipe_name')
                 )

    
    recommendations = (customer_recipes[~customer_recipes['recipe_name'].isin(user_full['recipe_name'])].
         merge(pd.DataFrame(sorted_user_predictions).reset_index(), how = 'left',
               left_on = 'recipe_name',
               right_on = 'recipe_name').
         rename(columns = {user_row_number: 'Predictions'}).
         sort_values('Predictions', ascending = False))
    recommendations = recommendations.drop_duplicates()
    return recommendations.iloc[:num_recommendations, :-1]


predictions = recommend_recipes(10, preds_df, customer_recipes_purchase, num_recommendations=1)

predictions