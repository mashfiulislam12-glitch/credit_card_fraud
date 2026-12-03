from src.utils import read_sql_data
import sys
import os
from src.exception import CustomException

try:
    query= 'SELECT * FROM credit_card_transactions'
    df=read_sql_data(query)
    df.to_csv('notebooks/data.csv')

except Exception as e:
    raise CustomException(e,sys)


 '''   def evaluate_models(self,
                        models:dict,
                        X_train:np.ndarray,
                        y_train:np.ndarray)->pd.DataFrame:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        report = []
        for name, model in models.items():
            scores = cross_val_score(
                model, X_train, y_train, scoring="f1", cv=cv, n_jobs=-1
            )
            report.append({
                "model": name,
                "f1": scores.mean(),
            })
            logging.info("%s: mean CV F1=%.4f", name, scores.mean())

        return pd.DataFrame(report).sort_values("f1", ascending=False).reset_index(drop=True).head(3)
    '''