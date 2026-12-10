Run initial.py to train the model using the initial 10k labelled dataset (80:20 training/testing split).
The trained model and its learned parameters are saved in sentiment_model.pkl.
Run incremental.py to predict sentiments for new, unlabeled comments in new_comments.csv.
Comments with at least 95% confidence are automatically labelled and used for incremental training.
Comments below 95% confidence are left unlabeled for manual or LLM labelling.
The updated model is saved back into sentiment_model.pkl.
Repeat from line 3