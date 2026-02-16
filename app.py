# app.py - Updated Version with helpers.py
import streamlit as st
import pandas as pd
import numpy as np
import logging
import os
import traceback
import warnings

warnings.filterwarnings('ignore')
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

# ===== IMPORT DARI HELPERS
# .PY =====
from utils.helpers import (
    AppConfig,
    config,
    FileValidator,
    DataProcessor,
    ModelManager,
    render_statistics,
    render_performance_analysis
)

# Import custom modules
from utils.parser import proses_transaksi_dengan_harga
from utils.predict import load_model_and_predict
from utils.db import (
    init_db, simpan_history, get_history,
    get_history_data_by_id, csv_string_to_df,
    get_all_data_for_retrain, get_labeled_history
)
from utils.column_mapper import ColumnMapper, quick_map_columns
from sklearn.metrics import classification_report

logging.getLogger('utils.transaction_parser').setLevel(logging.DEBUG)

# Create console handler with DEBUG level
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

# Add formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)

# Add handler to logger
logging.getLogger('utils.transaction_parser').addHandler(console_handler)

# ===== LOGGING SETUP =====
def setup_logging():
    """Setup logging configuration"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'app.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


# ===== UI COMPONENTS =====
def render_header():
    """Render application header"""
    st.markdown("""
        <style>
        .main-title {
            font-size: 36px;
            font-weight: 700;
            color: #4F8BF9;
            margin-bottom: 5px;
            padding-top: 1rem;
        }
        .sub-text {
            font-size: 18px;
            color: #444;
            margin-top: -10px;
        }
        .small-caption {
            font-size: 13px;
            color: #888;
        }
        .block-container {
            padding-top: 2rem !important;
        }

        .hero-section {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 3rem 2rem;
            border-radius: 15px;
            color: white;
            text-align: center;
            margin-bottom: 2rem;
        }
        .hero-title {
            font-size: 48px;
            font-weight: 800;
            margin-bottom: 1rem;
            color: white;
        }
        .hero-subtitle {
            font-size: 20px;
            opacity: 0.95;
            color: white;
        }
        .feature-card {
            background: #f8f9fa;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #4F8BF9;
            margin-bottom: 1rem;
            transition: transform 0.2s;
        }
        .feature-card:hover {
            transform: translateX(5px);
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .feature-card h4 {
            color: #333;
            margin-bottom: 0.5rem;
        }
        .feature-card p {
            color: #666;
            margin: 0;
        }
        .stat-box {
            background: white;
            padding: 1.5rem;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-align: center;
            border: 1px solid #e0e0e0;
        }
        .stat-box h2 {
            color: #4F8BF9;
            margin: 0;
        }
        .stat-box h4 {
            color: #333;
            margin: 0.5rem 0;
        }
        .stat-box p {
            color: #666;
            margin: 0;
        }
        .workflow-step {
            background: #f0f7ff;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 0.5rem;
            border-left: 3px solid #4F8BF9;
        }
        .workflow-step strong {
            color: #333;
        }
        </style>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render sidebar navigation"""
    with st.sidebar:
        st.image("https://img.icons8.com/ios-filled/100/inspection.png", width=80)
        st.title("🧭 Navigasi")

        menu = st.radio(
            "Pilih Halaman",
            ["🏠 Home", "🎲 Data Generator", "📄 Invoice & Transaction", "📦 Parser",
             "🔍 Deteksi", "📜 History", "🧠 Pelatihan", "ℹ️ Tentang"],
            help="Pilih halaman yang ingin Anda akses"
        )

        st.markdown("---")

        st.subheader("📊 Status Sistem")
        if ModelManager.check_model_exists():
            st.success("✅ Model siap")

            try:
                if os.path.exists("model/optimal_threshold.npy"):
                    threshold = float(np.load("model/optimal_threshold.npy"))
                    st.info(f"🎯 Threshold: {threshold:.3f}")
            except:
                pass
        else:
            st.warning("⚠️ Model belum dilatih")

        try:
            history_count = len(get_history())
            st.info(f"📁 {history_count} riwayat tersimpan")
        except Exception:
            st.error("❌ Database error")

        st.markdown("---")
        st.caption("💻 Dibuat dengan Streamlit")
        st.caption(f"📅 Versi: 3.0 (Full Featured) | {datetime.now().strftime('%Y-%m-%d')}")

        return menu


# ===== PAGE HANDLERS =====
def handle_home_page():
    """Handle home page"""

    st.markdown("""
        <div class="hero-section">
            <div class="hero-title">🔍 Anomaly Detection System</div>
            <div class="hero-subtitle">
                Deteksi Transaksi Mencurigakan dengan Machine Learning<br>
                <small style="font-size: 16px;">✨ Full Featured - Invoice Parser | Data Generator | ML Detection</small>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Status Sistem")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        model_status = "✅ Aktif" if ModelManager.check_model_exists() else "⏸️ Tidak Aktif"
        st.markdown(f"""
            <div class="stat-box">
                <h2>🤖</h2>
                <h4>Model AI</h4>
                <p>{model_status}</p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        try:
            history_count = len(get_history())
        except:
            history_count = 0
        st.markdown(f"""
            <div class="stat-box">
                <h2>📁</h2>
                <h4>Riwayat</h4>
                <p>{history_count} Data</p>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        try:
            parser_count = len(get_history("parser"))
        except:
            parser_count = 0
        st.markdown(f"""
            <div class="stat-box">
                <h2>📦</h2>
                <h4>Parsed</h4>
                <p>{parser_count} File</p>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        try:
            detection_count = len(get_history("deteksi"))
        except:
            detection_count = 0
        st.markdown(f"""
            <div class="stat-box">
                <h2>🔍</h2>
                <h4>Deteksi</h4>
                <p>{detection_count} Hasil</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### ✨ Fitur Baru v3.0")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4>🎲 Data Generator</h4>
            <p>Generate unlimited synthetic data untuk testing! 
            <br>• Realistic patterns
            <br>• Configurable anomaly rate
            <br>• Batch PDF generation</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4>📄 Invoice Parser</h4>
            <p>AI-powered OCR untuk extract data dari PDF/Image invoice.
            <br>• Batch processing
            <br>• Auto validation
            <br>• High accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h4>🔗 Auto-Match</h4>
            <p>Match invoice dengan REKAP transaksi otomatis.
            <br>• Cross-validation
            <br>• Detect mismatches
            <br>• Export ML-ready</p>
        </div>
        """, unsafe_allow_html=True)

    st.info("""
    💡 **Quick Start:**
    - 🎲 Baru? Mulai dari **Data Generator** untuk testing
    - 📄 Punya invoice? Gunakan **Invoice Parser** untuk batch processing
    - 📦 Manual? Tetap bisa gunakan **Parser** tradisional
    """)


# ===== IMPORT PAGE HANDLERS =====
# Import dari file terpisah untuk page handlers
try:
    from utils.page_handlers import (
        handle_data_generator_page,
        handle_invoice_transaction_workflow_page,
        handle_parser_page_flexible,
        handle_detection_page_flexible,
        handle_training_page_flexible,
        handle_history_page,
        handle_about_page
    )
except ImportError as e:
    logger.warning(f"Could not import page handlers: {e}")


    # Fallback: define stub functions
    def handle_data_generator_page():
        st.info("🚧 Data Generator page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_invoice_transaction_workflow_page():
        st.info("🚧 Invoice Parser page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_parser_page_flexible():
        st.info("🚧 Parser page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_detection_page_flexible():
        st.info("🚧 Detection page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_training_page_flexible():
        st.info("🚧 Training page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_history_page():
        st.info("🚧 History page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


    def handle_about_page():
        st.info("🚧 About page belum tersedia. Silakan implementasikan di utils/page_handlers.py")


# ===== MAIN APPLICATION =====
def main():
    """Main application function"""
    try:
        init_db()

        st.set_page_config(
            page_title="Anomaly Detection v3.0 (Full Featured)",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        render_header()

        if 'navigate_to' not in st.session_state:
            st.session_state.navigate_to = None

        menu = render_sidebar()

        if st.session_state.navigate_to:
            menu = st.session_state.navigate_to
            st.session_state.navigate_to = None

        # Route to pages
        if menu == "🏠 Home":
            handle_home_page()
        elif menu == "🎲 Data Generator":
            handle_data_generator_page()
        elif menu == "📄 Invoice & Transaction":
            handle_invoice_transaction_workflow_page()
        elif menu == "📦 Parser":
            handle_parser_page_flexible()
        elif menu == "🔍 Deteksi":
            handle_detection_page_flexible()
        elif menu == "📜 History":
            handle_history_page()
        elif menu == "🧠 Pelatihan":
            handle_training_page_flexible()
        elif menu == "ℹ️ Tentang":
            handle_about_page()

    except Exception as e:
        logger.error(f"Application error: {str(e)}")
        st.error("❌ Terjadi error pada aplikasi. Silakan periksa log untuk detail.")
        with st.expander("🐛 Detail Error"):
            st.code(traceback.format_exc())


if __name__ == "__main__":
    main()