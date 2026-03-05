import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

class FeatureEngineeringPipeline:
    def __init__(self):
        # columnas que generan leakage
        self.leakage_cols = [
            'disbursement_date', 'fulfillment_date', 'due_date', 
            'status', 'days_to_fulfill', 'days_after_due',
            'days_after_last_fulfilled'
        ]
        
        # diccionarios para encodings
        self.freq_maps = {} 
        self.agg_maps = {}
        self.target_maps = {}
        self.cols_to_drop_selection = []
        self.iso_forest = None
        
    def basic_preprocessing(self, df_raw, df_pay_raw=None):
        df = df_raw.copy()
        
        # conversion de fechas
        date_cols = ['application_date', 'disbursement_date', 'due_date', 'fulfillment_date']
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        if 'application_date' in df.columns:
            df = df.sort_values('application_date').reset_index(drop=True)
        
        cols_to_drop = [c for c in self.leakage_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
        # extraccion de dominio de email
        if 'email' in df.columns:
            df['email_domain'] = df['email'].apply(lambda x: x.split('@')[1] if isinstance(x, str) and '@' in x else 'unknown')
        # procesamiento de pagos
        if df_pay_raw is not None:
            df = self._process_payments_history(df, df_pay_raw)

        # features de velocidad y comportamiento
        df = self._generate_velocity_features(df)
        df = self._generate_uid_features(df)
        df = self._generate_static_ratios(df)
        df = self._generate_manual_interactions(df)
        return df

    def _process_payments_history(self, df, df_pay):
        payments = df_pay.copy()
        payments['created_at'] = pd.to_datetime(payments['created_at'])
        payments['created_loan'] = pd.to_datetime(payments['created_loan'])
        
        mask_ok = payments['status'] == 'approved'
        payments.loc[mask_ok, 'days_to_pay'] = (
            payments.loc[mask_ok, 'created_at'] - payments.loc[mask_ok, 'created_loan']
        ).dt.days
        
        merged = df[['loan_request_id', 'client_id', 'application_date']].merge(
            payments.loc[mask_ok, ['user_id', 'days_to_pay', 'amount', 'created_at']], 
            left_on='client_id', right_on='user_id', how='left'
        )
        
        # filtro de pagos futuros para evitar leakage
        history = merged[merged['created_at'] < merged['application_date']]
        
        
        
        pay_features = history.groupby('loan_request_id').agg({
            'days_to_pay': ['mean', 'min', 'max'],
            'amount': ['count', 'mean', 'sum', 'std']
        })
        pay_features.columns = [
            'payments_aggregated_avg_paid_in_days', 'pay_min_days', 'pay_max_days',
            'history_count', 'history_mean_amount', 'history_total_amount', 'history_std_amount'
        ]
        
        df = df.merge(pay_features, on='loan_request_id', how='left')
        cols_fill = pay_features.columns
        df[cols_fill] = df[cols_fill].fillna(-1)
        
        return df

    def _generate_velocity_features(self, df):
        df['device_repeat_count'] = df.groupby('device_id').cumcount() + 1
        df['ip_repeat_count'] = df.groupby('ip_address').cumcount() + 1
        
        for col in ['device_id', 'ip_address', 'client_id']:
            df[f'prev_date_{col}'] = df.groupby(col)['application_date'].shift(1)
            df[f'hours_since_last_req_{col}'] = (
                df['application_date'] - df[f'prev_date_{col}']
            ).dt.total_seconds() / 3600
            df = df.drop(columns=[f'prev_date_{col}'])
            
        cols_vel = [c for c in df.columns if 'hours_since' in c]
        df[cols_vel] = df[cols_vel].fillna(-1)
        return df

    def _generate_uid_features(self, df):
        df['uid_digital'] = df['device_id'].astype(str) + '_' + df['ip_address'].astype(str)
        return df
    
    def _generate_static_ratios(self, df):
        inc = df['user_snapshot_gt_personal_monthly_household_income']
        exp = df['user_snapshot_gt_personal_monthly_household_expenses']
        df['ratio_income_expenses'] = inc / (exp + 1)
        cols_snap = [c for c in df.columns if 'user_snapshot' in c]
        df['snapshot_null_count'] = df[cols_snap].isnull().sum(axis=1)
        return df

    def _generate_manual_interactions(self, df):
        # ratio monto historico vs ingreso
        if 'history_mean_amount' in df.columns and 'user_snapshot_gt_personal_monthly_household_income' in df.columns:
            hist_amt = df['history_mean_amount'].replace(-1, np.nan)
            inc = df['user_snapshot_gt_personal_monthly_household_income']
            df['ratio_hist_amount_income'] = hist_amt / (inc + 1)
            df['ratio_hist_amount_income'] = df['ratio_hist_amount_income'].fillna(-1)

        # combinacion ciudad y dominio
        if 'city' in df.columns and 'email_domain' in df.columns:
            df['city_domain_comb'] = df['city'].astype(str) + '_' + df['email_domain'].astype(str)

        return df

    def fit_transform_frequency(self, df, cols):
        df = df.copy()
        for col in cols:
            freq_map = df[col].value_counts(normalize=True).to_dict()
            self.freq_maps[col] = freq_map
            df[f'{col}_freq'] = df[col].map(freq_map).fillna(0)
        return df
    
    def transform_frequency(self, df, cols):
        df = df.copy()
        for col in cols:
            if col in self.freq_maps:
                df[f'{col}_freq'] = df[col].map(self.freq_maps[col]).fillna(0)
            else:
                df[f'{col}_freq'] = 0
        return df


    def fit_transform_aggregations(self, df, group_cols, target_cols, aggs=['mean', 'std']):
        df = df.copy()
        for group_col in group_cols:
            for target_col in target_cols:
                for agg in aggs:
                    name = f"{target_col}_{agg}_by_{group_col}"
                    grp = df.groupby(group_col)[target_col].agg(agg)
                    agg_map = grp.to_dict()
                    self.agg_maps[name] = (group_col, agg_map)
                    df[name] = df[group_col].map(agg_map)
        return df
    
    def transform_aggregations(self, df):
        df = df.copy()
        for name, (group_col, agg_map) in self.agg_maps.items():
            if group_col in df.columns:
                df[name] = df[group_col].map(agg_map).fillna(-1)
        return df

    def combine_features(self, df, pairs):
        df = df.copy()
        for col1, col2 in pairs:
            new_col = f"{col1}_{col2}_comb"
            df[new_col] = df[col1].astype(str) + "_" + df[col2].astype(str)
        return df
    
    def fit_transform_anomaly_score(self, df, cols_to_use):
        X_iso = df[cols_to_use].fillna(df[cols_to_use].median())
        self.iso_forest = IsolationForest(
            n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1
        )
        self.iso_forest.fit(X_iso)
        df['anomaly_score'] = -1 * self.iso_forest.decision_function(X_iso)
        return df

    def transform_anomaly_score(self, df, cols_to_use):
        if self.iso_forest is None: raise ValueError("IF not fitted")
        X_iso = df[cols_to_use].fillna(df[cols_to_use].median())
        df['anomaly_score'] = -1 * self.iso_forest.decision_function(X_iso)
        return df
    
    def fit_transform_target_encoding(self, df, cols, target_col, smooth=50):
        df = df.copy()
        global_mean = df[target_col].mean()
        for col in cols:
            agg = df.groupby(col)[target_col].agg(['count', 'mean'])
            counts = agg['count']
            means = agg['mean']
            smooth_mean = (counts * means + smooth * global_mean) / (counts + smooth)
            target_map = smooth_mean.to_dict()
            self.target_maps[col] = (target_map, global_mean)
            df[f'{col}_target_enc'] = df[col].map(target_map).fillna(global_mean)
        return df

    def transform_target_encoding(self, df, cols):
        df = df.copy()
        for col in cols:
            if col in self.target_maps:
                tmap, gmean = self.target_maps[col]
                df[f'{col}_target_enc'] = df[col].map(tmap).fillna(gmean)
        return df