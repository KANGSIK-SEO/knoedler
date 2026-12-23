"""Knoedler 화랑 판매 장부 분석 파이프라인.

과제 요건: DataAnalyzer Class, load_data / handle_missing_values /
detect_outliers(IQR 직접 구현) / calculate_rfm 메서드 포함.
이미지 피처는 NumPy 배열 연산으로만 계산한다 (OpenCV/Pillow 금지).
"""
import numpy as np
import pandas as pd


class DataAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.data_path, low_memory=False, encoding="utf-8-sig")
        return self.df

    def sold_only(self):
        """판매 완료(Sold) 거래만 남긴다."""
        return self.df[self.df["Transaction"] == "Sold"].copy()

    def handle_missing_values(self, df, column, group_col, strategy="group_median"):
        """그룹별 중앙값으로 결측치를 대치한다. 그룹 중앙값이 없으면 전체 중앙값."""
        df = df.copy()
        if strategy == "group_median":
            group_median = df.groupby(group_col)[column].transform("median")
            df[column] = df[column].fillna(group_median).fillna(df[column].median())
        elif strategy == "median":
            df[column] = df[column].fillna(df[column].median())
        else:
            raise ValueError(f"unknown strategy: {strategy}")
        return df

    def detect_outliers(self, df, column, threshold=1.5):
        """IQR 방식 이상치 탐지 (직접 구현)."""
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (df[column] < lower) | (df[column] > upper)
        return df[mask], lower, upper

    def add_text_features(self, df, text_col="Title"):
        df = df.copy()
        titles = df[text_col].fillna("").astype(str)
        df["title_word_count"] = titles.str.split().str.len()
        df["title_length"] = titles.str.len()
        return df

    @staticmethod
    def image_features(images):
        """이미지 배열 묶음 (N, H, W, C) -> 평균/표준편차 피처. 반복문 없이 벡터 연산."""
        arr = np.asarray(images, dtype=np.float64)
        flat_axes = tuple(range(1, arr.ndim))
        return pd.DataFrame({
            "image_mean": arr.mean(axis=flat_axes),
            "image_std": arr.std(axis=flat_axes),
        })

    def calculate_rfm(self, df, customer_col, date_col, amount_col, reference_date=None):
        """고객별 Recency(일), Frequency(횟수), Monetary(총액) 계산."""
        work = df.dropna(subset=[customer_col, date_col, amount_col]).copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.dropna(subset=[date_col])
        if reference_date is None:
            reference_date = work[date_col].max()
        rfm = work.groupby(customer_col).agg(
            last_purchase=(date_col, "max"),
            frequency=(date_col, "count"),
            monetary=(amount_col, "sum"),
        )
        rfm["recency_days"] = (reference_date - rfm["last_purchase"]).dt.days
        return rfm.reset_index()

    @staticmethod
    def segment_customers(rfm):
        """규칙 기반 4개 세그먼트: VIP / Loyal / New / Churned.

        F=1 고객이 많은 데이터에서도 아무도 버리지 않기 위해
        1회 구매자는 Recency로, 반복 구매자는 R/F/M으로 나눈다.
        """
        rfm = rfm.copy()
        recent_cut = rfm["recency_days"].quantile(0.5)
        money_cut = rfm["monetary"].quantile(0.75)

        def label(row):
            if row["frequency"] >= 2:
                if row["recency_days"] <= recent_cut and row["monetary"] >= money_cut:
                    return "VIP"
                return "Loyal"
            return "New" if row["recency_days"] <= recent_cut else "Churned"

        rfm["segment"] = rfm.apply(label, axis=1)
        return rfm
