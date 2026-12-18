# Modeling Polymarket Outcomes

Predict how a Polymarket market resolves, x days before it closes, better than the market price itself.

It downloads resolved binary Yes/No markets and their daily price histories from Polymarket's public APIs. 

For each market it builds features as of the cutoff date, such as the current price, recent price changes and volatility, so that nothing from the future leaks in. The data is split by time, training on earlier markets and testing on later ones. 

Models are scored against two baselines, the base rate and the market price, using accuracy, AUC, log loss and Brier score. So far the market price is a strong baseline that is hard to beat. 

Models
- Logistic regression
- Random forests vs. gradient boosting

Check how well calibrated each one is. A Streamlit dashboard shows live markets next to the model's probability and logs fake bets, so the model can be tested on future markets without risking money. 


To run: pip install `requirements.txt`. The trained model is saved to `artifacts/models/`. 
