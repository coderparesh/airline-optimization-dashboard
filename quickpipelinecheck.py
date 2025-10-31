import pickle
p = pickle.load(open("models/revenue_forecast_model.pkl","rb"))
print(p)                      # shows Pipeline(...)
# feature names:
fn = pickle.load(open("models/feature_names_forecast.pkl","rb"))
print(len(fn), fn[:40])
# If pipeline has get_feature_names_out:
try:
    print(p.named_steps["preprocessor"].get_feature_names_out()[:20])
except Exception as e:
    print("No get_feature_names_out:", e)
