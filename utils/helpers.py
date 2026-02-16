# utils/helpers.py


import streamlit as st
import pandas as pd
import numpy as np
import os
import logging
import traceback
from typing import Optional, List

# Setup logger
logger = logging.getLogger(__name__)


# ===== CONFIGURATION =====
class AppConfig:
    """Application configuration"""
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    ALLOWED_EXTENSIONS = ["csv", "xlsx"]
    MODEL_PATH = "model/model_mlp.h5"
    SCALER_MEAN_PATH = "model/scaler_mean.npy"
    SCALER_SCALE_PATH = "model/scaler_scale.npy"
    FEATURE_COLUMNS = ['jumlah', 'harga_satuan', 'total_barang', 'total_transaksi']
    LOG_LEVEL = "INFO"


# Singleton instance
config = AppConfig()


# ===== FILE VALIDATOR =====
class FileValidator:
    """Validate uploaded files"""

    @staticmethod
    def validate_file_size(file) -> bool:
        """Check if file size is within limits"""
        try:
            if hasattr(file, 'size') and file.size > config.MAX_FILE_SIZE:
                st.error(f"⚠️ File terlalu besar! Maksimal {config.MAX_FILE_SIZE // (1024 * 1024)}MB")
                return False
            return True
        except Exception as e:
            logger.warning(f"Could not check file size: {e}")
            return True

    @staticmethod
    def validate_file_extension(file, allowed_extensions: List[str]) -> bool:
        """Check if file extension is allowed"""
        try:
            file_ext = file.name.split('.')[-1].lower()
            if file_ext not in allowed_extensions:
                st.error(f"⚠️ Format file tidak didukung! Gunakan: {', '.join(allowed_extensions)}")
                return False
            return True
        except Exception as e:
            logger.error(f"Extension validation error: {e}")
            return False


# ===== DATA PROCESSOR =====
class DataProcessor:
    """Handle data processing operations"""

    @staticmethod
    @st.cache_data
    def load_csv_file(file) -> Optional[pd.DataFrame]:
        """Load CSV file with error handling"""
        try:
            return pd.read_csv(file)
        except Exception as e:
            logger.error(f"Error loading CSV: {str(e)}")
            st.error(f"❌ Gagal membaca file CSV: {str(e)}")
            return None

    @staticmethod
    @st.cache_data
    def load_excel_file(file) -> Optional[pd.DataFrame]:
        """Load Excel file with error handling"""
        try:
            return pd.read_excel(file)
        except Exception as e:
            logger.error(f"Error loading Excel: {str(e)}")
            st.error(f"❌ Gagal membaca file Excel: {str(e)}")
            return None


# ===== MODEL MANAGER =====
class ModelManager:
    """Handle model operations"""

    @staticmethod
    def check_model_exists() -> bool:
        """Check if trained model exists"""
        return (os.path.exists(config.MODEL_PATH) and
                os.path.exists(config.SCALER_MEAN_PATH) and
                os.path.exists(config.SCALER_SCALE_PATH))

    @staticmethod
    def train_model_from_data(df: pd.DataFrame, features: List[str], use_smote: bool = True) -> bool:
        """Train a new model from data with improved techniques"""
        try:
            from utils.train import train_improved_model
            from utils.parser import add_advanced_features

            st.info("🔧 Menambahkan fitur tambahan...")
            df_enhanced = add_advanced_features(df)

            additional_features = [
                'rasio_total_barang', 'rasio_harga_satuan',
                'log_total_transaksi', 'log_total_barang',
                'deviation_amount', 'deviation_pct', 'unit_price_diff'
            ]

            enhanced_features = features.copy()
            for feat in additional_features:
                if feat in df_enhanced.columns:
                    enhanced_features.append(feat)

            if 'waktu_kategori' in df_enhanced.columns:
                enhanced_features.append('waktu_kategori')
            if 'is_weekend' in df_enhanced.columns:
                enhanced_features.append('is_weekend')

            for col in ['total_transaksi', 'total_barang', 'harga_satuan']:
                zscore_col = f'{col}_zscore'
                if zscore_col in df_enhanced.columns:
                    enhanced_features.append(zscore_col)

            st.info(f"📊 Total fitur: {len(enhanced_features)}")
            with st.expander("🔍 Lihat Daftar Fitur"):
                st.write(enhanced_features)

            unique, counts = np.unique(df_enhanced['label_anomali'].values, return_counts=True)
            class_dist = dict(zip(unique, counts))

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Data", len(df_enhanced))
            with col2:
                st.metric("Normal", class_dist.get(0, 0))
            with col3:
                st.metric("Anomali", class_dist.get(1, 0))

            if class_dist.get(1, 0) < class_dist.get(0, 0) * 0.1:
                st.warning("⚠️ Data sangat tidak seimbang. SMOTE akan diaktifkan.")
                use_smote = True

            with st.spinner("🏋️ Melatih model dengan teknik advanced..."):
                model, scaler, metrics = train_improved_model(
                    df_enhanced,
                    enhanced_features,
                    use_smote=use_smote
                )

            st.success("✅ Model berhasil dilatih!")

            st.markdown("### 📊 Evaluasi Model")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Confusion Matrix")
                conf_matrix = metrics['confusion_matrix']
                conf_df = pd.DataFrame(
                    conf_matrix,
                    index=['Actual Normal', 'Actual Anomali'],
                    columns=['Pred Normal', 'Pred Anomali']
                )
                st.dataframe(conf_df)

            with col2:
                st.markdown("#### Classification Report")
                report_df = pd.DataFrame(metrics['report']).transpose().round(3)
                st.dataframe(report_df)

            st.markdown("#### 📈 Ringkasan Performa")
            report = metrics['report']

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Accuracy", f"{report['accuracy']:.3f}")
            with col2:
                st.metric("Precision (Anomali)", f"{report['1']['precision']:.3f}")
            with col3:
                st.metric("Recall (Anomali)", f"{report['1']['recall']:.3f}")
            with col4:
                st.metric("F1-Score (Anomali)", f"{report['1']['f1-score']:.3f}")

            st.info(f"🎯 Threshold optimal yang ditemukan: {metrics['best_threshold']:.2f}")

            os.makedirs("model", exist_ok=True)
            model.save(config.MODEL_PATH)
            np.save(config.SCALER_MEAN_PATH, scaler.mean_)
            np.save(config.SCALER_SCALE_PATH, scaler.scale_)
            np.save("model/optimal_threshold.npy", metrics['best_threshold'])
            np.save("model/feature_names.npy", np.array(enhanced_features))

            logger.info("Model, scaler, threshold, and features saved successfully")
            return True

        except Exception as e:
            logger.error(f"Model training error: {str(e)}")
            st.error(f"❌ Error saat melatih model: {str(e)}")
            with st.expander("🐛 Detail Error"):
                st.code(traceback.format_exc())
            return False


# ===== HELPER FUNCTIONS =====
def render_statistics(df: pd.DataFrame):
    """Render data statistics - Helper function untuk page handlers"""
    st.subheader("📊 Statistik Data")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Transaksi", len(df))
    with col2:
        if 'total_transaksi' in df.columns:
            st.metric("Rata-rata Transaksi", f"Rp {df['total_transaksi'].mean():,.0f}")
    with col3:
        if 'selisih_harga' in df.columns:
            st.metric("Total Selisih", f"Rp {df['selisih_harga'].sum():,.0f}")
    with col4:
        if 'jumlah' in df.columns:
            st.metric("Total Item", f"{df['jumlah'].sum():,}")

    if len(df) > 0:
        col1, col2 = st.columns(2)

        with col1:
            if 'persentase_selisih' in df.columns:
                st.markdown("#### 📈 Distribusi Persentase Selisih")
                st.bar_chart(df['persentase_selisih'].value_counts().sort_index().head(20))

        with col2:
            if 'jam_transaksi' in df.columns:
                st.markdown("#### 🕐 Pola Jam Transaksi")
                jam_counts = df['jam_transaksi'].value_counts().sort_index()
                st.line_chart(jam_counts)


def render_performance_analysis():
    """Render performance analysis from history - Helper function"""
    try:
        from utils.db import get_labeled_history
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        labeled_data = get_labeled_history()

        if not labeled_data:
            st.info("📊 Belum ada data berlabel untuk analisis")
            return

        st.subheader("📈 Analisis Performa Model")

        metrics_data = []
        for id_, df_hist in labeled_data:
            if 'label_anomali' in df_hist.columns and 'prediksi_anomali' in df_hist.columns:
                y_true = df_hist['label_anomali']
                y_pred = df_hist['prediksi_anomali']

                accuracy = accuracy_score(y_true, y_pred)
                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)

                metrics_data.append({
                    "ID": id_,
                    "Accuracy": accuracy,
                    "Precision": precision,
                    "Recall": recall,
                    "F1-Score": f1,
                    "Data_Count": len(df_hist)
                })

        if metrics_data:
            df_metrics = pd.DataFrame(metrics_data)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Rata-rata Accuracy", f"{df_metrics['Accuracy'].mean():.3f}")
            with col2:
                st.metric("Rata-rata Precision", f"{df_metrics['Precision'].mean():.3f}")
            with col3:
                st.metric("Rata-rata Recall", f"{df_metrics['Recall'].mean():.3f}")
            with col4:
                st.metric("Rata-rata F1-Score", f"{df_metrics['F1-Score'].mean():.3f}")

            st.dataframe(df_metrics.round(3), use_container_width=True)

            if len(df_metrics) > 1:
                st.markdown("#### 📊 Tren Performa")
                st.line_chart(df_metrics.set_index('ID')['F1-Score'])

    except Exception as e:
        logger.error(f"Performance analysis error: {str(e)}")
        st.error(f"❌ Gagal melakukan analisis: {str(e)}")


# ===== EXPORT ALL =====
__all__ = [
    'AppConfig',
    'config',
    'FileValidator',
    'DataProcessor',
    'ModelManager',
    'render_statistics',
    'render_performance_analysis'
]